# Where NanoHAR loses to LITEWAY-Light (16 datasets, 3 seeds)

Follow-up experiments and their results are logged in [findings.md](findings.md).

Result: 9 wins, 7 losses, mean 73.3 vs 72.9. Significant losses on UCA-EHAR, UCI-HAR, HuGaDB.
Losses: UCA-EHAR -3.4, Daphnet -2.9, HuGaDB -2.9, UP-Fall -2.2, UCI-HAR -1.5, MHEALTH -1.1, DSADS -0.6.

## What predicts the difference (Spearman over 16 datasets)

| factor | rho | p |
|---|---|---|
| validation macro-F1 difference | +0.85 | <0.001 |
| T / C (time steps per channel) | +0.65 | 0.006 |
| training loss difference at best epoch | -0.61 | 0.012 |
| channels C | -0.53 | 0.034 |
| virtual sensors r | -0.50 | 0.050 |
| fused features per channel | +0.48 | 0.062 |
| change in val-to-test gap | -0.14 | 0.62 |
| classes, subjects, windows, imbalance, LITEWAY-Light's F1 | abs <= 0.33 | > 0.2 |

- Every loss already shows on validation (held-out sessions of training subjects), and the val-to-test gap does not
  change. So the losses are not about generalizing to new subjects.
- Every losing dataset uses 3 strides. All four datasets with 4 strides (long windows: USC-HAD, w-HAR, UMAFall,
  PAMAP2) are wins.
- On the losing datasets NanoHAR reaches the same or lower training loss but higher validation loss (val minus train
  loss: UCA-EHAR 0.23 vs 0.20, UCI-HAR 0.061 vs 0.040, Daphnet 0.097 vs 0.042, MHEALTH 0.17 vs 0.13). That is
  overfitting through inductive bias, not missing capacity. (NanoHAR has fewer parameters.)
- UTD-MHAD is the exception: NanoHAR hits the 150-epoch cap in 62 % of folds (LITEWAY-Light 4 %), so it is
  undertrained there and still wins.

## Classes

- HAPT vs UCI-HAR (same recordings): on HAPT NanoHAR loses all 6 steady classes (-0.2 to -1.8) and wins all 6
  transitions (+2.1 to +15.1). The HAPT win comes from transitions only. UCI-HAR has no transitions, so it is a loss.
- Over all datasets: transition classes +2.8 (13 classes), dynamic +0.6 (121), static postures -1.1 (44).
  Within a dataset the classes mostly move together, so the dataset effect is larger than the class-type effect.
- Biggest class losses: HuGaDB going down -21.9 and standing -15.2 (standing vs elevator), UCA-EHAR drinking -18.0 and
  sit-to-lie -11.6, UP-Fall standing -9.9, DSADS treadmill incline vs parking-lot walking -6.9 (both 13 % more confused),
  MHEALTH sitting and relaxing -5.7, jogging vs running +4.1 % confusion.
- HuGaDB bicycling and sitting in car come from subject 0 only, so both models score 0 on them (a data issue, not a
  model issue).

## Candidate causes, from the architecture difference

1. Global max pooling. LITEWAY-Light pools with attention (a weighted mean). Max favors brief events (transitions)
   and is a high-variance statistic on steady signals (postures, steady gait), where the level, not the peak, matters.
   Dropout before fusion makes it worse: during training the max over dropout-noised features is biased upward,
   and at eval time that noise is gone.
2. Time resolution on short windows: NanoHAR keeps T/8 (7.5-10 steps on WISDM, UP-Fall, UCA-EHAR, DSADS),
   LITEWAY-Light T/4.
3. Fusion on many channels: per-map fusion (c*r*C weights, no map mixing) vs LITEWAY-Light's dense 8C -> 16
   projection. The fused width per channel falls with C (5.3 on 3 channels, 1.5 on 52).
4. Mixed channel types (pressure, lux, EEG, infrared, ECG, EMG) share one temporal encoder. This applies to both
   models, so it is a less likely cause.

## Evidence for cause 1 (frozen NanoHAR checkpoints, HAPT seed 0, folds 0-2)

Training windows, dropout on vs off, shift of the pooled features in feature std units:
max pooling 0.41, mean pooling 0.002. The shift of max-pooled features depends on the class:

| class | shift | | class | shift |
|---|---|---|---|---|
| Sitting | +0.93 | | Walking | +0.20 |
| Standing | +0.88 | | Walking downstairs | -0.13 |
| Laying | +0.53 | | Transitions (6) | -0.10 to -0.54 |

On a flat sequence the clean max is the level, and the max over noisy copies lies above it. On a peaked sequence
dropout often removes what forms the peak, so the max falls. The classifier is therefore trained on static windows that
sit about one std higher, relative to transitions, than they do at test time. Adding the mean training shift back at
test time lowers macro-F1 (73.6 -> 72.2) because the shift differs per class, so it has to be fixed in the model.
LITEWAY-Light also uses dropout, but its attention pooling is a weighted mean, which this bias barely affects.
A linear probe on the frozen features (mean instead of max) helps sitting and standing only slightly (+1 to +2), but the
encoder was trained for max pooling, so only retraining can settle the pooling question.
Not yet measured on a losing dataset (their data was deleted).

## Ablation screen (seed 0, then 3 seeds for the winners)

| variant | tests | cost vs NanoHAR |
|---|---|---|
| `view_pool=mixed` (short view max, long view mean) | 1 | none |
| `view_pool=mean` | 1 | none |
| `dropout_site=pooled` | 1 (dropout bias) | none |
| `dropout=0.0` | control: bias vs lost regularization | none |
| `view_pool=mixed,dropout_site=pooled` | 1 | none |
| `n_strides=2` | 2 | fewer params, MACs 0.64-0.88x of LITEWAY-Light |
| `fusion_scale=2` | 3 (diagnostic only, exceeds LITEWAY-Light's params on 9 datasets) | 0.7-1.5x LITEWAY-Light params |

Datasets: the 7 losses plus HAPT, UniMiB-SHAR, and WISDM as guards (wins that must not break).
Commands are in TODO.md. Compare with `scripts/compare_variants.py`.
