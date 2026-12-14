# Daily Energy Totals and Hourly Profiles in Day-Ahead Household Electricity Forecasting: Paired Ablations and Independent Evaluation

**Ziliang Pang**

[Project README](../README.md) · [Supplementary appendices](APPENDICES.md) · [Verification record](VERIFICATION.md)

## Abstract

Using smart meter data from households on the standard tariff in the Low Carbon London trial, we forecast electricity use for each of the next 24 hours and the daily energy total from the previous 168 hours of electricity use and known calendar information. We evaluate hourly profile blending and the factorization of neural network outputs. H33 blends the H23 hourly forecast with a strong baseline profile scaled to the same daily energy total, using an 80:20 ratio. Across three disjoint test cohorts of eight households each, H33 reduced hourly mean absolute error (MAE) by 5.53%, 4.93%, and 3.45%, respectively, relative to the corresponding strong baselines. Each household's baseline was selected from 218 candidates, and the relative reductions were averaged with equal weight per household. Compared with H23 at the same daily energy total, H33 reduced hourly MAE by 0.30% to 0.94% across the three cohorts. With the same encoder architecture and hourly loss, the factorized long short-term memory (LSTM) model reduced hourly MAE by 0.46% relative to the direct LSTM in the 16-household development group. In the separate eight-household test cohort, the point estimate indicated a 0.28% increase in error, and the 95% interval from paired seven-day block resampling included zero.

**Keywords:** household electricity forecasting, daily energy total, hourly profile, temporal coherence, long short-term memory

## 1. Introduction

Day-ahead electricity forecasts can report a household's total energy use for the next day or its distribution across the 24 hours. An accurate daily total can still produce hourly error if an evening peak is shifted by an hour. Conversely, small overestimates across many hours can accumulate into a daily-total error. Using standard-tariff household records from the Low Carbon London trial [1], we study how to estimate both quantities from the previous 168 hours of electricity use and calendar information available when a forecast is issued.

Previous work has used LSTMs for single-household short-term electricity forecasting [4] and has reconciled forecasts across time scales to satisfy aggregation constraints [5, 6]. When both the daily total and its hourly allocation change, the source of an hourly-error change is difficult to identify. Summing 24 directly predicted hourly values also yields a daily total. Whether explicitly predicting a total and hourly shares reduces error therefore requires a matched comparison.

We conduct two paired comparisons. **First, we hold the daily total fixed to test the contribution of hourly-profile blending.** H33 blends the H23 hourly forecast with a strong baseline profile scaled to the same daily total. For the same households and forecast origins, H23 is the control for estimating the incremental contribution of profile blending; the strong baseline from the same cohort measures the performance of the full method. **Second, we hold the LSTM encoder and training objective fixed to compare two output parameterizations.** The direct LSTM predicts 24 hourly energy values. The factorized LSTM predicts a daily total and 24 hourly shares, then multiplies them to obtain hourly energy. Both models use the same inputs, training windows, and scoring protocol within each cohort. We compare them first in a development group, then in the held-out periods of a separate eight-household group.

We report hourly MAE, hourly root mean squared error (RMSE), and daily-total MAE, distinguishing the initial H33 test from later independent cohorts. Fixed-total profile blending yields a modest improvement in all three cohorts, while the full method's gains vary across cohorts. The development advantage of the factorized LSTM does not recur in the independent cohort. Each model is fitted using the household's history available before scoring; conclusions are limited to quality-screened households and their held-out periods in this data source.

## 2. Related work

**Single-household electricity forecasting.** Daily and weekly seasonal rules reuse a household's historical consumption at matching times, while ridge regression learns weights from multiple lags. ExtraTrees constructs an ensemble by randomizing tree splits [2]. Hochreiter and Schmidhuber introduced long short-term memory networks [3]. Kong et al. applied LSTMs to short-term electricity forecasting from household smart-meter data [4]. Here, we select a strong baseline for each household from seasonal-rule and ridge-regression candidates. Neural-network comparisons hold the encoder, inputs, and loss fixed while changing only the output parameterization.

**Temporal coherence.** Athanasopoulos et al. forecast at several time scales and reconcile the forecasts to satisfy temporal aggregation constraints [5]. Rangapuram et al. incorporate aggregation constraints into trainable probabilistic forecasting models [6]. This study uses point forecasts to examine hourly-profile blending given a daily total and an explicit decomposition of daily totals and hourly shares in a neural network.

**Out-of-sample evaluation.** Out-of-sample forecasting results depend on the train-test split, forecast origins, and model-update rules [7, 8]. We use household-specific temporal splits for training and validation, then issue forecasts daily during each held-out period. Each forecast uses the history available at that origin; model selection and fitting do not use future observed targets. Candidates and controls within a cohort share valid origins, and results for later cohorts are reported separately.

## 3. Data and evaluation protocol

### 3.1 Forecast task and data cleaning

The data come from the UK Power Networks Low Carbon London smart-meter trial [1]. We use standard-tariff records and issue forecasts at 00:00 on the meter data source clock. Each forecast uses the previous 168 hours of electricity use and calendar information known at issue time to predict the next 24 hourly energy values. Both the hourly outputs and the daily total are measured in kWh.

Under the study protocol, each half-hour label is interpreted as the interval-ending time. The two half-hour readings within an hour are summed only when both are valid. Missing values in the input history are forward-filled for one hour only when the immediately preceding hour has an observed reading; the imputed value is not propagated further. Targets always use observed values. A forecast origin is excluded if the permitted input fill still leaves a missing value in the 168-hour history or if any of the next 24 target hours is missing. All methods are compared using the same validity mask.

### 3.2 Households, temporal splits, and coverage

Each household is split chronologically into training, validation, and held-out test periods spanning approximately 60%, 20%, and 20% of its calendar record. Target windows must fall completely within the relevant period. The 16-household development group is divided into two eight-household panels and scored in the middle validation period. For each independent experiment, eight households not previously scored are selected in blinded quality-control order using tariff category, valid-data span, and forecast-origin coverage. Each model is fitted using the household history permitted at that stage; independent scoring uses held-out targets. The model and forecasts are locked before targets are inspected, and each independent cohort is formally scored once. Later analyses use archived forecasts and observations.

**Table 1. Scoring cohorts and training-period consumption.** Date ranges run from the earliest scoring start to the latest scoring cutoff in each cohort; the right endpoint is excluded. Individual household windows need not continuously cover the full span. Both training-period consumption columns are in kWh/day. For each household, the median and interquartile range (IQR) of daily use are first computed over complete observed days in the initial training period; the table reports the median of each household-level statistic.

| Scoring group | Households | Scoring date range | Valid / calendar candidate origins | Coverage | Median daily use | Daily-use IQR |
|---|---:|---|---:|---:|---:|---:|
| Development (two panels) | 16 | 2012-10-26 to 2013-09-19 | 2,475 / 2,537 | 97.56% | 9.81 | 3.79 |
| Initial H33 independent test | 8 | 2013-05-21 to 2014-02-28 | 1,252 / 1,266 | 98.89% | 9.80 | 3.77 |
| H34 independent cohort | 8 | 2013-07-04 to 2014-02-28 | 1,266 / 1,272 | 99.53% | 11.30 | 3.52 |
| H36 independent cohort | 8 | 2012-11-08 to 2014-02-28 | 1,180 / 1,217 | 96.96% | 10.32 | 2.98 |

In the H36 independent cohort, valid origins from November 2012 through January 2013 come from one household; the other seven households contribute origins from September 2013 through February 2014. Across cohorts, 0.59%–5.17% of valid origins use at least one permitted one-hour forward fill in the input history. [Appendix A](APPENDICES.md#appendix-a-missing-data-and-historical-imputation) gives the mutually exclusive missing-data exclusion categories for candidate origins.

### 3.3 Metrics and uncertainty

For household $i$ and valid forecast origin $t$, let the error at forecast hour $h$ be $e_{i,t,h}=\hat y_{i,t,h}-y_{i,t,h}$. Hourly MAE is the mean of $|e_{i,t,h}|$ over valid origins and all 24 forecast hours. Hourly RMSE is the root mean squared error over the same set. Daily-total MAE is the mean, over origins, of the absolute daily-total error, $|\sum_{h=1}^{24}e_{i,t,h}|$.

Stochastic models are evaluated with seeds 17, 29, and 43. Their metrics are first averaged across seeds within each household. For household $i$, the candidate's relative reduction in error against the matched control is

$$
R_i(\%)=100\left(1-\frac{M_{i,\mathrm{candidate}}}{M_{i,\mathrm{reference}}}\right).
$$

We report the equal-household mean of these household-level reductions. Absolute errors in the tables are also averaged with equal weight per household, directly from each household's absolute metric. The ratio of two equal-household mean absolute MAEs therefore does not recover the reported mean relative reduction.

Intervals use paired calendar-date block resampling, retaining each household's mask of valid dates, with 2,000 draws and the 2.5th and 97.5th percentiles [9]. Blocks are sampled synchronously within each cohort. For the H36 development group, sampling is synchronized separately within its two eight-household panels, and each draw combines the 16 household-level contrasts with equal household weights. Seven-day blocks are the primary protocol; three- and fourteen-day blocks are sensitivity analyses. These intervals describe date-to-date variation conditional on the scored households. Leave-one-household-out estimates describe sensitivity to cohort composition.

## 4. Methods

### 4.1 Household-specific strong baseline and daily-total constraint

**218-candidate baseline.** Candidates include daily and weekly seasonal rules and ridge-regression configurations that vary in features, training windows, target transformations, regularization strengths, and post-forecast nonnegative clipping. For each household, one candidate is selected by hourly MAE on the permitted validation window. Models with fitted parameters are then refitted using the history available before scoring. Let $\mathbf b$ denote a household's baseline hourly forecast.

**G3 and H23.** G3 uses 64 ExtraTrees to form a conditional load distribution from the 168-hour consumption history, calendar information available at issue time, and a historical hourly-median profile. For each forecast origin, each tree assigns equal weight to training samples whose features fall into the same leaf as the forecast's features. Let $w_j$ be the normalized weight for historical profile $\mathbf y^{(j)}$, and let $T$ be a nonnegative daily total. Given $T$, the hourly allocation minimizes conditional absolute error:

$$
\min_{\mathbf z\geq 0,\;\sum_{h=1}^{24}z_h=T}
\sum_j w_j\sum_{h=1}^{24}|z_h-y_h^{(j)}|.
$$

G3 sets $T=\max(\sum_h b_h,0)$. H23 first takes a 1:1 mixture of this baseline-derived total and the nonnegative median daily total estimated by gradient-boosted trees. It then moves the mixed total toward the sum of the 24 hourly marginal medians from the conditional distribution, with the adjustment capped at 3% of the mixed total. H23 solves the same constrained allocation problem using the adjusted total.

### 4.2 H33: blending hourly profiles at a common daily total

Let $\hat{\mathbf y}_{23}$ be the H23 hourly forecast and $T_{23}$ its daily total. To obtain baseline shares $\mathbf p_{218}$, negative hourly values in the 218-candidate forecast are clipped to zero and the remaining values are normalized to sum to one. If all clipped values are zero, each hour receives a share of $1/24$. H33 is

$$
\hat{\mathbf y}_{33}=0.8\,\hat{\mathbf y}_{23}+0.2\,T_{23}\mathbf p_{218}.
$$

Both profiles in the blend have total $T_{23}$, so $\sum_h\hat y_{33,h}=T_{23}$. H33 and H23 therefore differ in hourly allocation at the same daily total. H31 selects a household-specific profile-adjustment strategy from historical folds within the training period and can fall back to the full baseline forecast. The comparison with H31 tests whether the fixed H33 strategy improves on that existing adaptive strategy.

![H33 blends H23 with the 218-candidate baseline profile at a common daily total](figures/fig1a-h33-en.svg)

**Figure 1(a). H33 profile blending at a common daily total.** H23 sums the 24 hourly forecasts from the 218-candidate baseline and clips the sum to zero if it is negative. It blends that total in a 1:1 ratio with the nonnegative median daily total estimated by gradient-boosted trees. It then adjusts the blend toward the sum of the 24 hourly marginal medians from the ExtraTrees conditional load distribution, with the adjustment capped at 3% of the blended total. H23 minimizes conditional absolute error given the adjusted daily total $T$. H33 assigns 80% weight to the H23 hourly forecast and 20% to the baseline profile scaled to $T$. Negative baseline hourly values are clipped to zero and divided by their sum when it is positive. When all clipped values are zero, each hour receives a share of $1/24$. Multiplying the shares by $T$ gives the scaled profile and preserves the daily total $T$ in H33.

### 4.3 Direct and factorized LSTMs

The two networks are trained separately and use the same single-layer LSTM encoder architecture. The encoder reads seven 24-hour vectors in chronological order. Its final hidden state is concatenated with four calendar features at issue time and the seven-day hourly mean before being passed to the output layer. The direct LSTM predicts 24 nonnegative hourly energy values and sums them to obtain the daily total. The factorized LSTM (H36) uses one output head to predict a nonnegative daily total $\hat T$ and another to produce 24 hourly shares $p_h$ with a softmax, so that $\sum_h p_h=1$. Hourly energy is $\hat y_h=\hat T p_h$, and therefore $\sum_h\hat y_h=\hat T$.

Both networks use the same inputs, seeds, optimization settings, and epoch-selection procedure. They are trained on absolute error for scaled hourly energy. For each household, the number of epochs is selected using the final 56 days of the permitted fitting period; each seed is then refitted on the full permitted period. H36 has no separate loss on its daily-total head; it receives supervision only through the hourly prediction loss.

**Hyperparameters and implementation.** Both networks use the same 48-dimensional, single-layer LSTM encoder and seven 24-hour input vectors. AdamW uses a batch size of 512, learning rate 0.002, weight decay 0.0001, gradient-norm cap 1.0, and at most 24 epochs. Inputs are standardized using the observed mean and standard deviation in the training period; targets are scaled by the training-period mean. The direct LSTM has 16,056 trainable parameters and the factorized LSTM has 16,133. Models use PyTorch 2.3.0 and CUDA 12.1 on an NVIDIA H100, with deterministic algorithms enabled and TF32 disabled.

![Direct and factorized LSTMs use the same encoder architecture and differ in their output heads](figures/fig1b-lstm-en.svg)

**Figure 1(b). Direct and factorized LSTMs.** Both arms use the same inputs and single-layer LSTM encoder and are trained separately. The direct LSTM first predicts 24 nonnegative hourly energy values, then sums them to obtain a daily total. The factorized LSTM (H36) predicts a nonnegative daily total and uses softmax to normalize 24 hourly shares before multiplying each share by the total. Both arms are trained using hourly absolute error; H36 has no separate loss on its daily-total head.

## 5. Results and ablations

### 5.1 Initial H33 test and later independent cohorts

In the initial H33 independent test, H33 reduced equal-household hourly MAE by 5.53% relative to the 218-candidate baseline across eight households and 1,252 forecast origins. The 95% paired seven-day block-bootstrap interval was 4.41%–6.48%. Against H31 in the same cohort, H33 reduced hourly MAE by 0.288% (95% interval, 0.098%–0.478%).

**Table 2. Matched comparisons in the initial H33 independent test.** The first three columns report absolute errors averaged with equal household weights, in kWh. For the final three columns, each household's 218 hourly MAE over the same dates is the denominator for the relative reduction; positive values indicate lower error. Hourly MAE reduction and last-third reduction are averaged equally across households. Worst-household reduction is the minimum household-level reduction. The last third is the final third of each household's scoring-date interval.

| Method | Hourly MAE | Hourly RMSE | Daily-total MAE | Hourly MAE reduction | Worst-household reduction | Last-third reduction |
|---|---:|---:|---:|---:|---:|---:|
| 218-candidate baseline | 0.2116 | 0.3334 | 2.3568 | — | — | — |
| G3: baseline total | 0.2041 | 0.3269 | 2.3568 | 4.38% | −0.76% | 2.74% |
| H23: adjusted total | 0.2025 | 0.3261 | 2.3199 | 5.24% | 1.36% | 3.21% |
| H31: household-selected strategy | 0.2025 | 0.3256 | 2.3199 | 5.25% | 1.36% | 3.57% |
| H33: fixed 20% profile blend | **0.2019** | **0.3243** | 2.3199 | **5.53%** | **1.80%** | **3.82%** |

All eight households had lower hourly MAE under H33; the largest household-level reduction was 19.67%. In the leave-one-household-out analysis, excluding that household left an equal-household reduction of 3.51%, compared with 5.53% for the full cohort ([Appendix B](APPENDICES.md#appendix-b-interval-sensitivity-and-household-composition)). Relative to 218, H33 reduced equal-household hourly RMSE and daily-total MAE by 3.41% and 1.06%, respectively, although daily-total MAE increased by 10.22% for one household.

In the later H34 and H36 independent cohorts, H33 served as the matched control. Relative to the 218-candidate baseline in the same cohort, H33 reduced hourly MAE by 4.93% (4.14%–5.68%) and 3.45% (2.15%–4.92%), respectively. Eight households in the H34 cohort and seven in the H36 cohort improved (Figure 2a). H33's daily-total MAE was 3.76% and 0.75% higher than 218 in these cohorts.

![H33 hourly MAE reductions and paired intervals across three independent cohorts](figures/fig2-h33-en.svg)

**Figure 2. Overall and incremental hourly MAE reductions with H33.** The initial H33 test, H34 cohort, and H36 cohort each contain eight households, with 1,252, 1,266, and 1,180 valid forecast origins, respectively. (a) H33 versus the 218-candidate baseline selected for each cohort. (b) H33 versus H23 in the same cohort, with the same daily total at each origin. The panels use separate horizontal scales, both in percent. Points show relative reductions in hourly MAE after seed-level metrics are averaged within each household and the household-level reductions are averaged equally. Lines show 95% paired block-bootstrap intervals. Seven-day calendar blocks are sampled synchronously within each cohort, retaining each household's valid-date mask. Bounds are the 2.5th and 97.5th percentiles of 2,000 draws and describe date variation conditional on the households in that cohort.

### 5.2 Fixed-total profile ablation and daily-total calibration

At the same daily total, the fixed 20% blend reduced H33 hourly MAE relative to H23 by 0.296% (0.080%–0.520%), 0.941% (0.773%–1.115%), and 0.935% (0.685%–1.177%) across the three cohorts (Figure 2b). Within each cohort, the per-origin daily totals of the two forecasts agree within numerical tolerance. In the H36 independent cohort, the H23 control is the forecast locked before scoring. H33's overall reduction relative to 218 also reflects changes in daily-total estimation and constrained allocation; 218 hourly MAE is the denominator for that comparison.

Neither daily-total calibration yielded consistent improvement. H34 selects a household-specific total-blending weight using two historical training windows. In the independent cohort, H34 hourly MAE was 0.50% higher than H33 (reduction interval, −0.71% to −0.31%), and its daily-total MAE was 6.54% higher than 218. H35 halves the deviation of the weight from its default and requires improvement in both hourly and daily-total metrics on a third historical window. Relative to H33, H35 hourly MAE increased by 0.067% in one development panel and decreased by 0.202% in the other. H35 was not evaluated in an independent cohort.

### 5.3 Effect of explicit daily totals and hourly shares in LSTMs

**Table 3. Matched comparison of the two LSTMs.** The four methods in each group use the same households, origins, and validity masks. Absolute metrics are averaged equally across households. Hourly MAE reductions are first computed against each household's matched 218 baseline and then averaged equally across households.

| Scoring group | Method | Hourly MAE (kWh) | Hourly RMSE (kWh) | Daily-total MAE (kWh) | Hourly MAE reduction |
|---|---|---:|---:|---:|---:|
| Development: 16 households, 2,475 origins | 218 | 0.1493 | 0.2477 | 1.6882 | — |
| Development | H33 | 0.1390 | **0.2382** | **1.5532** | 7.73% |
| Development | Direct LSTM | 0.1342 | 0.2510 | 1.6461 | 11.47% |
| Development | Factorized LSTM (H36) | **0.1337** | 0.2505 | 1.6288 | **11.87%** |
| Independent: 8 households, 1,180 origins | 218 | 0.2573 | 0.4116 | **2.8455** | — |
| Independent | H33 | **0.2466** | **0.4081** | 2.8512 | **3.45%** |
| Independent | Direct LSTM | 0.2541 | 0.4343 | 3.3661 | 2.26% |
| Independent | Factorized LSTM (H36) | 0.2544 | 0.4354 | 3.3739 | 2.04% |

In the development group, H36 reduced hourly MAE by 0.46% (0.30%–0.67%) relative to the direct LSTM and by 4.37% relative to H33. Its hourly-MAE reductions against H33 were 2.68% and 6.06% in the two development panels. H36 daily-total MAE was 7.09% higher than H33.

In the independent group, the point estimate for H36 relative to the direct LSTM was a 0.28% increase in hourly MAE (reduction, −0.28%; 95% interval, −0.77% to 0.20%). Relative to H33, hourly MAE increased by 1.54% (reduction, −1.54%; 95% interval, −3.20% to 0.16%). Neither development advantage over these controls recurred. Relative to 218, H36 reduced hourly MAE by 2.04% (−0.08% to 4.22%); hourly RMSE and daily-total MAE were 5.42% and 18.01% higher, respectively. Worst-household hourly MAE was 6.69% higher, while last-third hourly MAE was 2.21% lower. The intervals against 218 and H33 shown in Figure 3(a) include zero. The interval for the comparison against the direct LSTM also includes zero (−0.77% to 0.20%).

## 6. Discussion

### 6.1 Interpretation

The first comparison tests whether blending hourly profiles reduces hourly error when the daily total is fixed. Across the three independent cohorts, H33 reduced hourly MAE relative to H23 by 0.296%, 0.941%, and 0.935%. All three paired intervals were above zero, so the incremental gain was small but directionally consistent. Relative to 218, the full method's reductions ranged from 3.45% to 5.53%; these comparisons also include changes in daily-total estimation and constrained allocation. After excluding the household with the largest reduction in the initial test, the estimate was 3.51%. H34 and H35 did not yield consistent gains from further daily-total calibration.

The second comparison tests whether explicitly predicting daily totals and hourly shares reduces LSTM hourly error. In development, H36 reduced hourly MAE relative to the direct LSTM by 0.46% (0.30%–0.67%). This result did not recur in the independent cohort: the point estimate was a 0.28% increase, with an interval that included zero. In that cohort, daily-total MAE was 3.3661 kWh for the direct LSTM and 3.3739 kWh for H36, both above H33's 2.8512 kWh. Neither network had a separate daily-total loss. This study did not test whether that training choice explains the larger daily-total errors in the independent group.

To locate the independent-group deterioration, hourly MAE at each forecast origin is decomposed into a daily-total component and a remainder. For forecast errors $e_h$, the decomposition is

$$
\mathrm{MAE}_{\mathrm{hour}}=\frac{1}{24}\sum_{h=1}^{24}|e_h|
=\underbrace{\frac{|\sum_{h=1}^{24}e_h|}{24}}_{\text{daily-total component}}
+\underbrace{\left(\frac{1}{24}\sum_{h=1}^{24}|e_h|-\frac{|\sum_{h=1}^{24}e_h|}{24}\right)}_{\text{remainder}}.
$$

The daily-total component distributes the absolute daily-total error across the 24 hours. The remainder is nonnegative by the triangle inequality. For each household, differences between H36 and H33 components are normalized by that household's H33 hourly MAE, then averaged equally across households. Relative to H33, the development group's H36 daily-total component increased by 2.78 percentage points, the remainder decreased by 7.15 points, and hourly MAE decreased by 4.37%. In the independent group, the daily-total component increased by 8.04 points, exceeding the 6.51-point decrease in the remainder; hourly MAE therefore increased by about 1.54% (Figure 3b). Component and net values are rounded separately.

The remainder captures hourly positive and negative errors that cancel when summed over the day; it is not a direct measure of hourly-profile accuracy. The paired H23–H33 comparison at a common daily total provides more direct evidence about profile shape. We also retrospectively swapped forecast components in the locked independent predictions. Keeping H33's daily total and using H36 hourly shares increased hourly MAE by 3.87% relative to H33. Keeping H33 hourly shares and using H36's daily total reduced hourly MAE by 0.46%, although daily-total MAE remained 18.01% above 218. This post hoc diagnostic describes the combined forecast components; it is not an independent experiment or causal evidence.

![H36 hourly MAE reductions, paired intervals, and error decomposition relative to H33](figures/fig3-h36-en.svg)

**Figure 3. Development and independent results for H36.** The development group contains 16 households and 2,475 valid origins; the independent group contains eight households and 1,180 valid origins. (a) H36 compared separately with the matched 218 baseline and H33. Points show equal-household relative reductions in hourly MAE; positive values indicate improvement. Lines show 95% paired seven-day block-bootstrap intervals. The two development panels are resampled synchronously within each eight-household panel, and each draw combines all 16 households with equal weight. The independent cohort is resampled synchronously across its eight households. Household valid-date masks are retained; each interval uses 2,000 draws and the 2.5th and 97.5th percentiles. The independent intervals for both plotted comparisons include zero. Intervals describe date variation conditional on the scored households. (b) Change in H36 hourly error relative to H33, decomposed into the daily-total component and the remainder. At each origin, the daily-total component is the absolute daily-total error divided by 24; the remainder is hourly MAE minus this component. Differences are normalized by each household's H33 hourly MAE and averaged equally across households. Values are in percentage points; positive values indicate increased error. Unrounded components sum to the unrounded net change. Independent-group values +8.04, −6.51, and +1.54 are rounded separately to two decimal places.

### 6.2 Limitations

Each of the three independent cohorts contains eight households on the same standard-tariff data source. Initial training loads and scoring dates differ across cohorts, and the 24 households have no common valid scoring dates. The effects of season and household composition on between-cohort differences therefore cannot be separated. The two LSTMs were compared in only one eight-household independent cohort.

In the initial H33 test and the H34 independent cohort, H33 reduced peak-magnitude MAE relative to 218 from 0.611 to 0.586 kWh and from 0.734 to 0.695 kWh, respectively. Peak-timing MAE over source-clock hours 16:00 to 21:00 (excluding the right endpoint) increased from 1.17 to 1.23 hours and from 1.12 to 1.30 hours. By forecast horizon, H33's point estimates improved at all 24 steps in the initial cohort. In the H34 cohort, steps 18, 19, and 21 deteriorated by 6.44%, 6.84%, and 0.23%, respectively. Grouped by weekday/weekend and six-hour horizon intervals, the reduction for H34 on weekdays at steps 19–24 was 0.14%. These slices are descriptive. Because forecasts are always issued at 00:00, horizon and time of day coincide, so their effects cannot be separated. Figures C1 and C2 in [Appendix C](APPENDICES.md#appendix-c-forecast-horizon-and-day-type-summaries) show the horizon- and day-type summaries.

### 6.3 Ethical considerations

The sample includes only standard-tariff households from the Low Carbon London trial that passed quality screening for tariff category, valid-data span, and forecast-origin coverage. Households with more missing data were excluded, so results may favor homes with more complete records. Each model uses that household's own history. The findings do not establish performance in other cities, for new households without historical records, or any real-world energy savings. All evaluations were offline on archived data; no model was run in a live system.

Hourly smart-meter profiles may reveal household routines and periods of occupancy. Models use consumption history and calendar information, while this public edition presents results at the cohort level and summarizes household sensitivity without source identifiers. Using household-level forecasts to infer occupancy, set prices, or evaluate residents without their knowledge would exceed the data-collection purpose and would require informed consent.

## 7. Conclusion

Across three independent eight-household cohorts from the same data source, H33's fixed profile blend reduced hourly MAE by about 0.30%–0.94% relative to H23 at the same daily total. Relative to each cohort's 218-candidate baseline, the full method reduced hourly MAE by 3.45%–5.53%. The factorized LSTM had slightly lower hourly MAE than the direct LSTM in development, but this advantage did not recur in the independent cohort; H36 also had higher daily-total MAE than matched H33. A next experiment could hold the LSTM architecture and inputs fixed while comparing hourly-only training with a training objective that also includes daily-total loss. That comparison would test whether explicit total supervision reduces daily-total error while preserving hourly accuracy.

## AI tool-use statement

AI tools assisted with locating and organizing project materials and literature leads, aligning Chinese and English terminology, translation, flowchart preparation, and editorial and formatting tasks. AI-generated or revised material was checked and edited by the author. The author determined the research questions, data definitions, analysis methods, interpretation of results, conclusions, and reference verification, and takes responsibility for the full report. AI tools are not listed as authors. Agent tools also assisted with writing and debugging data-processing and model-training code, submitting and tracking HPC jobs, and organizing run records and recalculation results.

## References

1. UK Power Networks. *SmartMeter Energy Consumption Data in London Households*. London Datastore. [Dataset page](https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d).
2. Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63(1), 3–42. DOI: 10.1007/s10994-006-6226-1.
3. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780. DOI: 10.1162/neco.1997.9.8.1735.
4. Kong, W., Dong, Z. Y., Jia, Y., Hill, D. J., Xu, Y., & Zhang, Y. (2019). Short-term residential load forecasting based on LSTM recurrent neural network. *IEEE Transactions on Smart Grid*, 10(1), 841–851. DOI: 10.1109/TSG.2017.2753802.
5. Athanasopoulos, G., Hyndman, R. J., Kourentzes, N., & Petropoulos, F. (2017). Forecasting with temporal hierarchies. *European Journal of Operational Research*, 262(1), 60–74. DOI: 10.1016/j.ejor.2017.02.046.
6. Rangapuram, S. S., Werner, L. D., Benidis, K., Mercado, P., Gasthaus, J., & Januschowski, T. (2021). End-to-end learning of coherent probabilistic forecasts for hierarchical time series. *Proceedings of the 38th International Conference on Machine Learning*, PMLR 139, 8832–8843. [Proceedings paper](https://proceedings.mlr.press/v139/rangapuram21a.html).
7. Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting*, 16(4), 437–450. DOI: 10.1016/S0169-2070(00)00065-0.
8. Cerqueira, V., Torgo, L., & Mozetič, I. (2020). Evaluating time series forecasting models: An empirical study on performance estimation methods. *Machine Learning*, 109(11), 1997–2028. DOI: 10.1007/s10994-020-05910-7.
9. Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics*, 17(3), 1217–1241. DOI: 10.1214/aos/1176347265.
