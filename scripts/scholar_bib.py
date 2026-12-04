# /// script
# requires-python = ">=3.10"
# dependencies = ["playwright"]
# ///
"""Re-fetch every BibTeX entry of a .bib file from Google Scholar.

Opens a *visible* Chrome window (your installed Chrome, own profile dir).
For each entry it searches the title on Scholar, picks the best-matching
result, and downloads Scholar's "Cite -> BibTeX". The original citation key
is kept so \\cite{} calls keep working.

CAPTCHAs are NOT bypassed: when Scholar shows one, the script beeps and waits
until you solve it in the window and press Enter in the terminal.

Progress is cached in a JSON file after each entry, so you can Ctrl-C and
re-run to resume. Entries with no good match keep their original BibTeX and
are listed at the end.

Run (uv installs playwright into an isolated env from the header above):
    uv run scripts/scholar_bib.py ../NanoHAR/references.bib -o scholar.bib
    diff ../NanoHAR/references.bib scholar.bib

Tip: on first run, sign in to your Google account in the window that opens
(the profile is kept in ~/.cache/scholar-bib-profile); this makes CAPTCHAs rarer.
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sys
import time
import urllib.parse
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

SKIP_TYPES = {"misc"}  # web pages / docs: not on Scholar


# ---------------------------------------------------------------- bib parsing
def parse_entries(text: str) -> list[tuple[str, str, str]]:
    """Return (type, key, raw_entry) for each @type{key, ...}, by brace matching."""
    out = []
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        depth, i = 0, text.index("{", m.start())
        for j in range(i, len(text)):
            depth += text[j] == "{"
            depth -= text[j] == "}"
            if depth == 0:
                out.append((m.group(1).lower(), m.group(2), text[m.start() : j + 1]))
                break
    return out


def field(raw: str, name: str) -> str | None:
    m = re.search(rf"\b{name}\s*=\s*", raw, re.I)
    if not m:
        return None
    s = raw[m.end() :]
    if s[0] == "{":
        depth = 0
        for j, c in enumerate(s):
            depth += c == "{"
            depth -= c == "}"
            if depth == 0:
                return s[1:j]
    if s[0] == '"':
        return s[1 : s.index('"', 1)]
    return re.match(r"[^,}\s]+", s).group(0)


def norm(t: str) -> str:
    t = re.sub(r"\\[a-zA-Z]+|[{}]", "", t)
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def rekey(bib: str, key: str) -> str:
    return re.sub(r"^(@\w+\s*\{)[^,]*,", rf"\g<1>{key},", bib.strip(), count=1)


# -------------------------------------------------------------------- scholar
def is_blocked(page: Page) -> bool:
    if "/sorry/" in page.url:
        return True
    return page.locator("#gs_captcha_ccl, #recaptcha, form#captcha-form").count() > 0


def wait_for_human(page: Page) -> None:
    while is_blocked(page):
        print("\a\n*** CAPTCHA: solve it in the browser window, then press Enter here ***")
        input()


def goto(page: Page, url: str) -> None:
    page.goto(url, wait_until="domcontentloaded")
    wait_for_human(page)


def fetch_bibtex(page: Page, title: str) -> tuple[float, str, str] | None:
    """Return (similarity, bibtex, scholar_title) of the best hit, or None."""
    q = urllib.parse.quote_plus(re.sub(r"[{}\\]", "", title))
    goto(page, f"https://scholar.google.com/scholar?hl=en&q={q}")

    results = page.locator("div.gs_r.gs_or.gs_scl")
    best = None
    for i in range(min(results.count(), 5)):
        r = results.nth(i)
        h3 = r.locator("h3.gs_rt")
        if not h3.count():
            continue
        # drop "[PDF]", "[HTML]", "[CITATION]" tags in front of the title
        t = re.sub(r"^(\[[A-Z]+\]\s*)+", "", h3.inner_text()).strip()
        s = sim(title, t)
        if best is None or s > best[0]:
            best = (s, i, t)
    if best is None:
        return None

    s, i, t = best
    results.nth(i).locator("a.gs_or_cit").click()
    link = page.locator("#gs_cit a.gs_citi", has_text="BibTeX")
    link.wait_for(timeout=15000)
    href = link.get_attribute("href")
    goto(page, urllib.parse.urljoin("https://scholar.google.com", href))
    bib = page.locator("body").inner_text().strip()
    if not bib.startswith("@"):
        raise RuntimeError(f"unexpected BibTeX page: {bib[:80]!r}")
    return s, bib, t


# ----------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bib")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--cache", default=None, help="progress file (default: <out>.cache.json)")
    ap.add_argument("--min-sim", type=float, default=0.9, help="title similarity needed to accept a hit")
    ap.add_argument("--delay", type=float, nargs=2, default=(8, 15), metavar=("MIN", "MAX"),
                    help="random pause between searches, seconds")
    ap.add_argument("--profile", default=str(Path.home() / ".cache/scholar-bib-profile"))
    args = ap.parse_args()

    cache_path = Path(args.cache or args.out + ".cache.json")
    cache: dict = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    entries = parse_entries(Path(args.bib).read_text(encoding="utf-8"))

    with sync_playwright() as pw:
        ctx = pw.chromium.launch_persistent_context(args.profile, channel="chrome", headless=False)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        for n, (typ, key, raw) in enumerate(entries, 1):
            title = field(raw, "title")
            # re-runs retry entries that errored or found nothing (sim == 0)
            if cache.get(key, {}).get("sim", 0) > 0 or typ in SKIP_TYPES or not title:
                continue
            print(f"[{n}/{len(entries)}] {key}: {title[:70]}")
            try:
                r = fetch_bibtex(page, title)
            except Exception as e:
                print(f"   error: {e}", file=sys.stderr)
                r = None
            cache[key] = {"sim": r[0], "bib": r[1], "scholar_title": r[2]} if r else {"sim": 0.0}
            cache_path.write_text(json.dumps(cache, indent=1))
            if r:
                print(f"   sim={r[0]:.2f}  {r[2][:70]}")
            time.sleep(random.uniform(*args.delay))
        ctx.close()

    out, unmatched = [], []
    for typ, key, raw in entries:
        c = cache.get(key)
        if c and c["sim"] >= args.min_sim:
            out.append(rekey(c["bib"], key))
        else:
            out.append(raw)
            if typ not in SKIP_TYPES:
                hit = f"sim={c['sim']:.2f} '{c.get('scholar_title', '')}'" if c else "not searched"
                unmatched.append(f"  {key}: {hit}")
    Path(args.out).write_text("\n\n".join(out) + "\n", encoding="utf-8")

    print(f"\nwrote {args.out}: {len(entries) - len(unmatched)} from Scholar or skipped (@misc), "
          f"{len(unmatched)} kept as-is")
    if unmatched:
        print("check these by hand:\n" + "\n".join(unmatched))


if __name__ == "__main__":
    main()
