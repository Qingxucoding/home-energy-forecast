# Supplementary appendices

[Report](REPORT.md) · [Project README](../README.md) · [Verification record](VERIFICATION.md)

These appendices accompany the frozen English report. The public edition summarizes household sensitivity in Table B2 and uses cohort-level figures and tables.

## Appendix A. Missing data and historical imputation

**Table A1. Candidate-origin exclusions and historical imputation.** The first three exclusion categories are mutually exclusive. The final column counts valid origins that used at least one permitted one-hour forward fill in the input history.

| Scoring group | History incomplete only | Missing target only | Both | Valid origins using an input-history fill |
|---|---:|---:|---:|---:|
| Development group | 32 | 23 | 7 | 128 (5.17%) |
| Initial H33 independent test | 7 | 7 | 0 | 42 (3.35%) |
| H34 independent cohort | 0 | 6 | 0 | 35 (2.76%) |
| H36 independent cohort | 29 | 5 | 3 | 7 (0.59%) |

The number of complete training days per household ranged from 317 to 485 in development, 391 to 483 in the initial H33 independent test, 425 to 483 in H34, and 245 to 482 in H36. A complete training day has all 24 source-clock hours beginning at 00:00 observed without imputation.

## Appendix B. Interval sensitivity and household composition

**Table B1. Sensitivity to paired calendar-block length.** Values are 95% intervals for the relative reduction in hourly MAE against the matched control. Leave-one-household-out point estimates describe sensitivity to cohort composition.

| Comparison | 3-day blocks | 7-day blocks | 14-day blocks |
|---|---:|---:|---:|
| H33 vs 218, initial independent test | 4.62% to 6.32% | 4.41% to 6.48% | 4.13% to 6.44% |
| H33 vs H31, initial independent test | 0.11% to 0.46% | 0.10% to 0.48% | 0.06% to 0.52% |
| H36 vs direct LSTM, development | 0.29% to 0.65% | 0.30% to 0.67% | 0.30% to 0.66% |
| H36 vs direct LSTM, independent | −0.77% to 0.19% | −0.77% to 0.20% | −0.82% to 0.22% |

**Table B2. Leave-one-household-out sensitivity in the initial H33 test.** The initial cohort has eight households and 1,252 valid forecast origins. The comparison uses the same 218-candidate baseline and equal weights for the households retained in each calculation.

| Calculation | Hourly MAE reduction |
| --- | ---: |
| All eight households | 5.53% |
| Omit the household with the largest reduction | 3.51% |
| Range when omitting each of the other seven households in turn | 5.56%–6.06% |

All eight households improved. Table B2 preserves the complete-cohort estimate, the most influential omission, and the range for the other omissions from the archived Figure B1. These values are point estimates. Household-level values and source identifiers remain in the frozen archive.

## Appendix C. Forecast horizon and day-type summaries

The following are descriptive slices of archived scores. Horizon-specific reductions are first calculated within each household and then averaged equally across households. Day-type summaries divide source-clock dates into weekdays and weekends and group forecast steps into six-hour intervals. Because forecasts are issued at 00:00, forecast horizon and time of day coincide; these results cannot separate their effects.

![H33 hourly MAE reductions by forecast horizon in two independent cohorts](figures/fig-c1-horizon-mae-en.svg)

**Figure C1. Hourly MAE reduction by forecast horizon.** The chart shows H23 and H33 relative to the matched 218 baseline in two independent cohorts. The zero line indicates parity with 218.

![H33 reductions by weekday, weekend, and six-hour forecast-horizon interval](figures/fig-c2-weekpart-horizon-en.svg)

**Figure C2. Hourly MAE reduction by day type and forecast-horizon interval.** Cells show equal-household reductions; parentheses give the number of valid forecast origins. Positive values indicate lower MAE.

## Appendix D. Model configuration and replay checks

**218-candidate baseline.** The 218 candidates comprise two seasonal rules and 216 ridge-regression configurations. The ridge grid varies three input/training-window variants, an annual-cycle feature switch, two target transformations, nine regularization coefficients, and a post-forecast nonnegative-clipping switch. Candidates are selected household by household using validation hourly MAE.

**H33.** The conditional load distribution uses 64 ExtraTrees with a minimum leaf size of five. Daily totals are predicted using histogram gradient boosting with an absolute-error objective, 60 iterations, a learning rate of 0.07, and at most seven leaves.

**LSTMs.** The direct and factorized models use a 48-dimensional single-layer LSTM, AdamW, batch size 512, learning rate 0.002, weight decay 0.0001, gradient-norm cap 1.0, and at most 24 epochs. Random seeds are 17, 29, and 43. The direct LSTM has 16,056 trainable parameters; the factorized LSTM has 16,133. The runtime used PyTorch 2.3.0, CUDA 12.1, and an NVIDIA H100, with deterministic algorithms enabled and TF32 disabled.

**Replay checks.** H33-v1.0 was replayed for 72 locked forecast sets with a maximum absolute difference of 0 kWh. The two LSTMs were replayed value by value for 144 forecast sets reconstructed from saved weights, and the development and independent results were recalculated. H36 development, independent preparation, and independent scoring jobs used 652 single-GPU allocation seconds in total. This includes supporting steps and is not the fit time for one model.
