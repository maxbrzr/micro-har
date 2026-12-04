# Issues to fix upstream in whar-datasets

Problems found while running micro-har that belong in the whar-datasets library, not in this repository. Each entry
says where the bug is, how to reproduce it, the workaround micro-har uses until it is fixed, and a suggested fix.
Remove the workaround here once a fixed release is installed.

Version checked: whar-datasets 0.1.0 (`.venv/lib/python3.12/site-packages/whar_datasets`).

## Common cause: macOS sidecar files on exFAT and FAT volumes

On file systems without native extended attributes (exFAT, FAT32, e.g. external SSDs), macOS stores each file's
extended attributes in a separate file `._<name>` next to it (AppleDouble). Every file extracted from a downloaded
archive carries such attributes (for example `com.apple.quarantine`), so every file gets a `._` sidecar, and macOS
deletes a sidecar together with its file. Zips made on macOS also contain `__MACOSX/` folders with `._` entries.

The parsing step already ignores these (`_is_sidecar_entry` and `_ignore_sidecar_files` in
`processing/steps/parsing_step.py`), but the extraction utilities do not.

## 1. `find_archives` treats `._x.rar` as an archive

- **Where:** `processing/utils/extracting.py`, `find_archives`.
- **Problem:** it matches files by suffix (`.rar`, `.gz`) as well as by content, so the sidecar `._x.rar` is
  returned as a second archive, and `unrar` fails on it.
- **Workaround in micro-har:** `src/micro_har/data.py` wraps `extracting_step.find_archives` and drops names starting
  with `._`.
- **Suggested fix:** skip sidecar entries in `find_archives`, with the same rule as the parsing step:

  ```python
  for file_path in root_dir.rglob("*"):
      if not file_path.is_file() or any(_is_sidecar_entry(p) for p in file_path.parts):
          continue
  ```

## 2. Nested extraction crashes on sidecars of archives it just deleted

- **Where:** `processing/utils/extracting.py`, `extract`, step 4 ("Recursively extract nested archives").
- **Problem:** after extracting an archive, `extract` walks the target folder with `os.walk` and extracts every
  nested archive it finds, deleting each one afterwards. `os.walk` also lists the sidecars (`._A_DeviceMotion_data.zip`).
  Extracting and deleting `A_DeviceMotion_data.zip` makes macOS delete its sidecar, and when the loop reaches the
  sidecar, `tarfile.is_tarfile` opens a file that no longer exists:

  ```
  FileNotFoundError: [Errno 2] No such file or directory:
  '.../motion_sense/data/motion-sense-master/data/._A_DeviceMotion_data.zip'
  ```

  The crash leaves the dataset half-extracted. The next run then reports "No archives found to extract" and fails
  in parsing instead (`.../B_Accelerometer_data/B_Accelerometer_data/` not found), so the cache must be deleted by
  hand.
- **Reproduce:** MotionSense with `datasets_dir` on an exFAT volume, on macOS. Minimal version: a zip that contains
  three nested zips, copied to an exFAT volume, with an extended attribute set on every extracted file. Unpatched,
  `extract` fails after the first nested zip. Patched, it extracts all three (checked 2026-11-27, see
  `docs/notes/findings.md` §14.3).
- **Workaround in micro-har:** `src/micro_har/data.py` replaces the `os` module that `extracting.py` uses with a
  wrapper whose `walk` skips `._` files and `__MACOSX` folders (that `os.walk` is the module's only use of `os`).
- **Suggested fix:** filter the walk in `extract`, and tolerate files that vanish during it:

  ```python
  for root, dirs, files in os.walk(extract_dir):
      dirs[:] = [d for d in dirs if not _is_sidecar_entry(d)]
      for file in files:
          nested_path = Path(root) / file
          if _is_sidecar_entry(file) or not nested_path.exists():
              continue
          ...
  ```

  Better still, move `_is_sidecar_entry` to a shared utility, so the extraction and parsing steps use the same rule.
  Making extraction atomic (extract into a temporary folder, then rename it) would also stop a crash from leaving
  a half-extracted cache that later runs treat as complete.

## 3. Parallel processes on one dataset cache can trigger a re-download (not yet isolated)

- **Where:** the preprocessing pipeline's hash checks (`PreProcessingPipeline.run`, download step), when several
  processes open the same `datasets_dir` at once.
- **Problem:** `mcu/ptq/run.py --jobs 4` ran three seeds of DSADS in parallel. Two of them failed in the download
  step, which tried to fetch DSADS again through Playwright (not installed here): `BrowserType.launch: Executable
  doesn't exist at .../chrome-headless-shell`. The cache was complete, and the same seeds then ran serially without
  a download. Likely one process rewrote a step's hash or metadata while another was checking it, so the second saw
  the cache as out of date. Not reproduced in isolation.
- **Workaround in micro-har:** none in code; run one process per dataset (`--jobs` splits datasets x seeds, so give
  each dataset's seeds to one job, or rerun the failed seeds serially).
- **Suggested fix:** a lock file per dataset cache around the pipeline's check-and-rebuild steps, and write hashes
  and metadata atomically (temporary file, then rename), so readers never see a half-written state.

## 4. Download step crashes when its temporary file vanishes (seen once, not reproduced)

- **Where:** `processing/steps/downloading_step.py`, `receive_response`, the size check after writing
  `<file>.part` (`temporary_path.stat()`).
- **Problem:** on 2026-11-28, right after the exFAT SSD had recovered from an I/O hang (macOS FSKit), the SAD
  download raised `FileNotFoundError` on `sensors-activity-recognition-dataset-shoaib.rar.part` in this `stat()`,
  although the file had just been written. An immediate rerun found the download hash up to date and continued from
  the existing extracted files. Most likely a file-system problem rather than a library bug, but the step has no
  guard for it.
- **Workaround in micro-har:** none; rerun.
- **Suggested fix:** check `temporary_path.exists()` before the size check and raise a clear "download produced no
  file" error (or retry), so the failure names its cause instead of a bare `stat()` error.
