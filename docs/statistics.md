# Statistical comparison (removed from the paper, 2026-11-20)

The paper used to report, per dataset, a paired bootstrap over test subjects with a Holm-adjusted p-value for
MicroHAR against LITEWAY-Light. It was taken out of the paper to keep the evaluation simple. This note keeps the
method and the last numbers so it can be brought back (e.g. if a reviewer asks for significance).

The code is still in place: `micro_har.evaluate.paired_bootstrap`, `two_sided_p`, `holm`, and `micro-har-eval`.
`scripts/paper_results.py` still computes the comparisons and writes the `n/significant...`, `<dataset>/ci`, and
`<dataset>/p` keys to `variables.tex`; only the per-dataset table no longer prints the interval and p-value columns.

## Method (text as it was in the paper's appendix)

We compare each model with a baseline by a paired bootstrap over test subjects. In each of 10,000 draws, the test
subjects are resampled with replacement, the pooled macro-F1 of both models is computed from the confusion matrices of
the drawn subjects and averaged over seeds, and their difference is recorded. The same draws are used for every model,
so the comparison is paired. We report the mean difference with a 95 % percentile interval and a two-sided bootstrap
p-value, adjusted with the Holm procedure (Holm 1979, bib key `holm1979`) when several models are compared with the
same baseline. Because subjects, not windows, are resampled, the intervals reflect how much the result depends on which
people were recorded, and the seeds add training variance on top.

## Last results (16 datasets, 3 seeds, 2026-11-20)

After Holm adjustment, MicroHAR vs LITEWAY-Light: not significant on 15 datasets, significant on 1 in favor of
LITEWAY-Light (UCI-HAR, -1.2, p = 0.003), on 0 in favor of MicroHAR. Closest to significance for MicroHAR: HAPT
(+3.3, CI +0.9 to +5.5, p = 0.063) and WEAR (+1.5, CI +0.2 to +2.7, p = 0.274).

| Dataset | LITEWAY-Light | MicroHAR | Δ | 95 % CI | Holm p |
|---|---|---|---|---|---|
| WISDM | 77.8 | 78.4 | +0.7 | [-0.8, +2.0] | 1.000 |
| UniMiB-SHAR | 53.0 | 53.9 | +0.9 | [-0.2, +2.0] | 1.000 |
| HAPT | 78.6 | 81.9 | +3.3 | [+0.9, +5.5] | 0.063 |
| UTD-MHAD | 69.2 | 71.5 | +2.4 | [-0.5, +5.1] | 1.000 |
| USC-HAD | 75.6 | 76.3 | +0.7 | [-1.3, +3.3] | 1.000 |
| HHAR | 82.2 | 81.8 | -0.4 | [-1.9, +1.2] | 1.000 |
| w-HAR | 69.3 | 72.6 | +3.3 | [-0.5, +6.2] | 1.000 |
| UCI-HAR | 95.9 | 94.7 | -1.2 | [-1.8, -0.5] | 0.003 |
| WEAR | 85.4 | 86.9 | +1.5 | [+0.2, +2.7] | 0.274 |
| MotionSense | 91.3 | 92.0 | +0.7 | [-0.4, +1.6] | 1.000 |
| MHEALTH | 94.0 | 94.7 | +0.7 | [-0.7, +2.0] | 1.000 |
| UMAFall | 58.0 | 57.9 | -0.1 | [-2.0, +2.5] | 1.000 |
| UP-Fall | 60.4 | 59.6 | -0.9 | [-3.6, +2.0] | 1.000 |
| DSADS | 91.0 | 89.7 | -1.3 | [-3.9, +1.1] | 1.000 |
| PAMAP2 | 84.1 | 81.1 | -3.0 | [-5.9, 0.0] | 0.647 |
| SAD | 98.6 | 98.8 | +0.1 | [-0.9, +1.5] | 1.000 |
| Mean | 79.0 | 79.5 | +0.5 | 10 wins, 6 losses | |

## How to bring it back

1. In `scripts/paper_results.py`, `table()`: print the CI and Holm p columns again (see git history of this date).
2. Paper: the protocol sentence in Sec. 5.3, the "Statistical comparison" paragraph in the appendix, the Holm sentence
   in Sec. 6.1 (keys `n/nonsignificant`, `n/significant/losses`, `significant/losses/names`, `n/significant/wins`), and
   the significance marker in the ablation table caption.
