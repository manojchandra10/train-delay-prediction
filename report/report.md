# Train Delay Prediction, Leeds to Nottingham

Report on an independent Python rebuild of a group challenge entry. All numbers are produced by `python run_all.py` and each can be traced to a CSV file in `results/raw/`, named in brackets where it helps.

## 1. The task and where this work stands

A train runs from Leeds to Nottingham through Sheffield. When it arrives at Sheffield we know its timings so far, the congestion at three stations in the previous hour and long-run averages of that congestion. The task is to predict the arrival delay at Nottingham in seconds. There are 1,859 training journeys and 465 test journeys with hidden outcomes. The score is the mean squared error on the test journeys.

The challenge belonged to the spring group project of MATH4069 Statistical Machine Learning. Three members of my group built the entry for it in R over four weekly submissions. I worked alone on the group's other challenge and took no part in the R code. This report describes a rebuild that I wrote afterwards in Python. It has three aims.

1. Re-create the group's final R model and check how it was validated.
2. Answer the marker's comments on the group report, which asked for more analysis of delay by hour and weekday and a clearer account of how the features are used.
3. Try to improve the model, and say plainly whether the attempt succeeded.

It did not succeed in any way that can be separated from noise. Section 6 gives the numbers. What the rebuild adds is described in sections 4, 5 and 8.

## 2. Data

The R file is read in Python with the `rdata` package and flattened into two tables, one row per journey (2,324 rows) and one row per leg (9,393 rows).

| Check | Result |
|---|---|
| Journeys | 1,859 training, 465 test |
| Legs per journey | 2 to 5. 91% of journeys follow the standard four-leg route, and 6% go through Normanton with five legs |
| Missing values in the timings | None |
| Services | 14 hourly departures from Leeds, 06:05 to 19:05 |
| Scheduled time from Sheffield to Nottingham | 58 minutes for every journey, so it carries no information |
| Congestion hour | Always the hour of the scheduled arrival at Sheffield |
| Identity check | Sheffield delay = departure delay at Leeds + running time lost + station time lost, exact for all 2,324 journeys |

The Sheffield delay is always taken from the last leg. A first version of my profiling read it from the fourth leg and was wrong for the 8% of journeys with a different number of legs. The identity in the last row is now a test.

**Delays.** Trains reach Sheffield 163 s late on average and Nottingham 77 s early. 76% arrive early at Nottingham and 3.3% arrive more than ten minutes late. The change between Sheffield and Nottingham has a mean of -240 s and a standard deviation of 181 s. Its distribution has a long right tail. The 1% of journeys with the largest changes account for 33% of its variance (`02_tail_of_increment.csv`).

![Distributions](../results/figures/fig02a_distributions.png)

## 3. Exploratory analysis

### 3.1 Nottingham delay against Sheffield delay

![Nottingham delay against Sheffield delay](../results/figures/fig02b_sheffield_to_nottingham.png)

The two delays have a correlation of 0.81, but the relation is not a straight line. Trains that reach Sheffield early arrive at Nottingham about four minutes early whatever their margin, because a train cannot leave Sheffield before its time. Trains that are 200 to 400 s late make up the most, about 310 s. Very late trains make up less again.

This shape decides the modelling. A tree model fitted to the Nottingham delay itself has to rebuild a slope of one out of steps, and it cannot extend that slope beyond the largest delays it has seen. A model of the *change* after Sheffield gets the slope for free. With the same features and settings the cross-validated MSE is 28,408 for the change and 32,142 for the delay itself.

### 3.2 Hour and weekday

![Delay by hour and weekday](../results/figures/fig02c_hour_and_weekday.png)

| Grouping | Share of variance of the change after Sheffield | p-value |
|---|---:|---:|
| Hour (14 levels) | 5.5% | below 0.001 |
| Weekday (7 levels) | 0.2% | 0.74 |

Hour matters. The first train of the day reaches Sheffield early and gains little afterwards (-128 s). The 17:00 arrival gains least among the later trains (-159 s) and the 14:00 arrival gains most (-301 s). Weekday does not matter for the change after Sheffield, although Saturday trains are later at Sheffield. The 94 weekday and hour cells that contain journeys explain 11.2% in sample. If only the hour mattered, the cells would still explain 9.6%, because 80 extra means fit noise. The excess of 1.6 points is unlikely to be chance (permutation test, p = 0.012), so some pattern by weekday and hour exists. It is too small to use with about 20 journeys in a cell. Target means by weekday and hour made the model worse when tested (section 6).

### 3.3 Delay along the route

![Delay along the route](../results/figures/fig02e_route_profile.png)

Journeys that end more than ten minutes late at Nottingham were already 6.5 minutes late leaving Leeds on average and lost time on every leg. Journeys that end early were close to time throughout. The course of the delay before Sheffield therefore says something about what follows, which section 5 confirms.

### 3.4 Congestion

The six congestion variables have correlations between -0.04 and +0.04 with the change after Sheffield. Their deviations from the historical level for the same weekday and hour reach 0.08 at most (`02_congestion_against_history.csv`). Section 5 shows that the models do not need them.

### 3.5 Order of the lists

The R code treated the order of the training list as a time order. I tested that.

| | Training list | Test list |
|---|---:|---:|
| Neighbouring rows on the same weekday | 15% | 65% |
| Of those, later train listed after the earlier one | 49% | 99.7% |
| Weekday changes that step forward by exactly one day | 17% | 88% |

The test list is in time order. The training list is shuffled, since every figure in its column is what chance gives. A feature built from "the previous row" therefore has no meaning in the training list.

## 4. The validation of the R model

The R code trained on the first 60, 70, 80 and 90% of the rows and validated on the next tenth each time. The group report gives a mean RMSE of 2.56 minutes for this scheme. The official score on the hidden test set was 28,078, which is 2.79 minutes.

I re-created the features and the XGBoost settings in Python and ran the same scheme.

| Measure | RMSE in minutes |
|---|---:|
| Four blocks in file order, group report | 2.56 |
| Four blocks in file order, Python re-run | 2.56 |
| Four blocks, mean over 100 random row orders | 2.76 (standard deviation 0.18) |
| Ten repeats of five-fold cross-validation | 2.789 |
| Official hidden test set (group's week 5 submission) | 2.793 |

![Dependence on row order](../results/figures/fig03b_split_dependence.png)

The Python re-run reproduces the reported figure. The figure itself was a favourable draw. Because the rows are shuffled, the four blocks are four random samples of 186 journeys, and a mean over four such samples varies by 0.18 minutes from one row order to another. 13% of random orders give a value below 2.56.

Repeated five-fold cross-validation averages over 50 validation sets of 372 journeys. Its estimate for the R model is within 0.004 minutes of the official test score. I use it for every comparison in this report, with the same 50 splits for every model.

## 5. Audit of the R feature set

Each line compares a variant with the re-created R model on the same folds. A positive difference means the variant is worse. Intervals are 95% intervals from the corrected resampled t-test (`03_paired_tests_against_r_model.csv`).

| Change to the R model | Difference in MSE | 95% interval |
|---|---:|---|
| Hour mean of the target computed from all rows before splitting, as in the R code | -80 | -226 to +66 |
| Four row-order features removed | -155 | -461 to +152 |
| Historical congestion matched on weekday and hour, with a real Nottingham term | +193 | -51 to +438 |
| Hour mean of the target removed | +283 | -24 to +589 |
| Group removed: journey summaries (mean, maximum, minimum and spread of delay) | +313 | +16 to +609 |
| Group removed: delay dynamics (trend, momentum, acceleration) | +520 | +202 to +837 |
| Group removed: congestion | -75 | -269 to +118 |
| Group removed: time (hour and its cosine) | +32 | -141 to +205 |
| Group removed: historical deviation | -79 | -359 to +201 |
| Only journey summaries, delay dynamics and the hour mean kept (12 of 27 features) | -46 | -608 to +516 |

Five points follow.

**The leak is real and harmless.** The R code computed the mean change for each hour from every training row and then validated on some of those rows. Moving the calculation inside the folds changes the MSE by 80, well inside the noise. With 14 hours and about 130 journeys per hour there is little to leak.

**The row-order features do nothing.** This agrees with section 3.5.

**Two coding slips do nothing either.** The R code matched the historical table on hour alone, which averages the seven weekdays, and it defined the Nottingham delay deviation as the negative historical value with no current value in it. Correcting both does not help. The corrected version scores 193 higher, which is inside the noise, and the whole group of historical deviations can be removed without loss.

**Delay dynamics is the group that matters.** It is the only group whose removal is significant after Holm adjustment over the 16 comparisons in this family (adjusted p = 0.019). The marker of the group report wrote that the use of trend, momentum and acceleration was unclear. The ablation gives a direct answer. How the delay has been changing over the last legs before Sheffield predicts whether the train will keep losing time.

**Twelve features do the work of 27.** A model that keeps only the journey summaries, the delay dynamics and the hour mean scores 28,040, against 28,086 for the full set. The 15 other features add nothing that can be measured. The interval is wide, so this shows no detectable loss and does not prove that the two models are equal.

## 6. Attempts to improve the model

I rebuilt the feature set from the leg table (30 features in six groups, none of them using the target) and tried other losses, other model families and blends. Every model was scored on the same 50 splits (`04_cv_summary.csv`).

| Model | MSE | RMSE (s) | MAE (s) | Difference in MSE from the R model, 95% interval |
|---|---:|---:|---:|---|
| R model, re-created | 28,086 | 167.6 | 109.8 | reference |
| R model without row-order features | 27,931 | 167.1 | 109.3 | -155 (-461 to +152) |
| Rebuilt features, XGBoost with the R settings | 28,408 | 168.5 | 110.2 | +322 (-309 to +952) |
| Rebuilt features, XGBoost with Huber loss | 27,942 | 167.2 | 107.0 | -143 (-869 to +583) |
| Rebuilt features, random forest | 28,338 | 168.3 | 110.9 | +252 (-444 to +948) |
| Rebuilt features, ridge regression | 30,607 | 174.9 | 115.4 | +2,521 (+1,073 to +3,970) |
| Rebuilt features, XGBoost on the Nottingham delay directly | 32,142 | 179.3 | 113.6 | +4,056 (+405 to +7,707) |
| Broken stick on Sheffield delay, then XGBoost on the remainder | 28,233 | 168.0 | 110.0 | +147 (-572 to +865) |
| Rebuilt features with target means by weekday and hour | 29,068 | 170.5 | 110.9 | +982 (+90 to +1,875) |
| XGBoost settings chosen inside each fold | 27,983 | 167.3 | 107.5 | -102 (-843 to +638) |
| Blend of the R model and the random forest | 27,810 | 166.8 | 109.2 | -276 (-634 to +82) |
| **Final blend of four models** | **27,700** | **166.4** | **108.1** | **-386 (-909 to +138)** |

![Differences from the R model](../results/figures/fig04a_model_differences.png)

**None of the tree models differs from the R model by more than the noise.** The rebuilt features are no better than the R features. The best single model uses the Huber loss, which the inner cross-validation chose in 40 of 50 folds.

**The final blend is 1.4% better on MSE, and the interval includes zero.** It averages four models with equal weights. On a fresh set of 50 splits that played no part in choosing it, the blend scores 27,724 against 28,248 for the R model, a difference of -524 with an interval of -1,156 to +109 (p = 0.10). It was better in 76% of those folds. The direction is consistent and the size is small.

**Mean absolute error improves by a margin that can be detected.** The blend lowers it by 1.6 s (interval 0.2 to 3.1 s) and the Huber model by 2.8 s (interval 0.9 to 4.6 s). The challenge is scored on squared error, so this is a side result.

**Two ideas made things worse.** Predicting the Nottingham delay directly, for the reason given in section 3.1, and target means by weekday and hour, which fit noise.

In the rebuilt feature set, too, only the group that describes the delay before Sheffield matters. Removing it raises the MSE by 812 (interval 164 to 1,461). Route, time, congestion and historical deviation can each be removed with no measurable effect (`04_ablation_of_rebuilt_features.csv`).

## 7. Sources of the error

![Error analysis](../results/figures/fig05a_error_analysis.png)

| Measure | R model | Final blend |
|---|---:|---:|
| RMSE | 167.6 s | 166.4 s |
| Mean absolute error | 109.8 s | 108.1 s |
| 90th percentile of absolute error | 214 s | 210 s |
| 99th percentile of absolute error | 631 s | 632 s |
| Mean absolute error, journeys up to ten minutes late | 100.7 s | 98.8 s |
| Mean absolute error, journeys more than ten minutes late (62) | 373 s | 380 s |

The predictions are well calibrated on average. The error is concentrated in a few journeys. The worst 1% (19 journeys) produce 39% of the squared error and the worst 5% produce 60%. Those 19 journeys lost 638 s on average between Sheffield and Nottingham, where the typical train gains 240 s. Something happened to them after the moment of prediction. Without them the MSE would be 17,187 in place of 27,699.

No model here predicts those events, and the blend is slightly worse than the R model on the severely delayed journeys. An honest reading is that about a seventh of the variance of the change after Sheffield can be predicted from the state at Sheffield. The R model explains 13.9% of it and the blend 15.1%, measured against the forecast that adds the mean change to the Sheffield delay.

The error also grows with the Sheffield delay, from an RMSE of 150 s for trains that are early at Sheffield to 244 s for trains more than ten minutes late. The 17:00 arrival is under-predicted by 45 s on average.

## 8. Information in the official scores about the hidden test set

The labels of the test journeys are not available, so the rebuild cannot be scored. The group's five submissions were scored, though, and those scores hold more information than they seem to.

Write e_k = y - p_k for the error of submission k. Two submissions satisfy e_j - e_k = p_k - p_j, which needs no labels. Therefore

mean(e_j e_k) = ( MSE_j + MSE_k - mean((p_j - p_k)²) ) / 2.

All products between the five error vectors follow from the five scores and the five files. A blend with weights w that sum to one has error Σ w_k e_k, so its score on the hidden test set is w'Gw, where G is the matrix of those products. The score is exact.

**A consistency check.** G must have no negative eigenvalue. With the files as saved it has one of -14,293. The week 4 file has a correlation of 0.08 with the others, although its sorted values match theirs. The file turned out to be stored in order of hour. Put back into the order of the test list, it has a correlation of 0.994 with the week 5 file and G becomes positive definite (`05_submission_consistency.csv`).

**Exact scores of blends.**

| Blend of the group's submissions | Hidden-test MSE | Against the best single submission |
|---|---:|---:|
| Week 5 alone (XGBoost) | 28,078 | |
| Week 4 (random forest) and week 5, equal weights | 27,917 | -0.6% |
| All five, equal weights | 27,897 | -0.6% |
| Best weights, found with the test scores themselves | 27,718 | -1.3% |

An equal blend of the group's random forest and its XGBoost would have scored 27,917, better than either. The last row is chosen with knowledge of the scores and is optimistic. The size of these gains, 0.6 to 1.3%, matches what cross-validation shows for blends in section 6.

**The rebuild itself.** Its test predictions have a correlation of 0.995 with the week 5 file and differ from it by 27 s on a root-mean-square basis. For a prediction outside the span of the scored files, the algebra gives only a range. The official score of the rebuild lies between 20,356 and 37,026. That is all that can be said without the labels, and it is too wide to rank the rebuild against the group's entry.

## 9. Limitations

- No official score exists for the rebuild.
- The improvement of the final blend over the R model is small and not statistically distinguishable from zero on MSE.
- I chose the members of the blend after exploratory runs on the same training data. The confirmation on fresh splits guards against a choice that fits one set of splits. It does not guard against a choice that fits this data set.
- The data have no dates. Knock-on effects from one train to the next cannot be used, and the test list being in time order cannot be exploited.
- The R model was re-created from the code in the group report. XGBoost versions and random seeds differ between R and Python. The refitted model differs from the saved week 5 file by 14 s on a root-mean-square basis.
- Official scores are quoted from the group report as rounded integers.

## 10. Reproducing the results

```bash
pip install -r requirements.txt
python run_all.py
python -m pytest validation -q
```

The run takes about 12 minutes on two cores. `data/README.md` says which files are needed. The group's five saved submissions are optional, and stage 5 skips section 8 without them.
