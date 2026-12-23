# Train Delay Prediction, Leeds to Nottingham

A train leaves Leeds, calls at Wakefield, Barnsley and Meadowhall, and reaches Sheffield. The task is to predict how late it will arrive at Nottingham, in seconds, from what is known at the moment it reaches Sheffield. There are 1,859 journeys with a known outcome and 465 test journeys whose outcome is hidden. Predictions are scored by mean squared error.

This was Challenge 4 of the spring group project in MATH4069 Statistical Machine Learning (MSc Data Science, University of Nottingham). The group's entry was written in R by my three team-mates while I worked alone on the group's other challenge. **This repository is my own rebuild in Python, done afterwards.** It re-creates the final R model, audits it, and tries to improve on it.

## Result in brief

The rebuild does not beat the R model by a margin that can be told apart from noise. Its contribution is a sound evaluation, a clear account of what the model needs and does not need, and an exact analysis of the hidden test scores.

| Model | Cross-validated MSE (s²) | RMSE | Difference from the R model, 95% interval |
|---|---:|---:|---|
| Mean of the training delays | 93,880 | 306 s | |
| Persistence (Nottingham delay = Sheffield delay) | 90,174 | 300 s | |
| Sheffield delay + mean change | 32,620 | 181 s | |
| Broken stick on Sheffield delay (4 parameters) | 29,895 | 173 s | |
| **R model of the group, re-created in Python** | **28,086** | **167.6 s** | reference |
| XGBoost with Huber loss on rebuilt features | 27,942 | 167.2 s | -143 (-869 to +583) |
| Final blend of four models | 27,700 | 166.4 s | -386 (-909 to +138) |

All figures come from ten repeats of five-fold cross-validation on the same 50 splits. The final blend is 1.4% better than the R model on MSE, and the interval includes zero. On fresh splits it is 1.9% better, again with an interval that includes zero. Its mean absolute error is lower by 1.6 s (interval 0.2 to 3.1 s).

## Findings

**1. The internal validation of the R model was optimistic, and repeated cross-validation was not.** The R code validated on four blocks of the row order and reported an RMSE of 2.56 minutes. Run in Python, the same scheme gives 2.56. Run on 100 random row orders it averages 2.76 with a standard deviation of 0.18, so 2.56 was a favourable draw. Repeated five-fold cross-validation gives 2.789 minutes. The official score on the hidden test set was 2.793.

![The four-block validation depends on the row order](results/figures/fig03b_split_dependence.png)

**2. The training list is shuffled.** The R code built four features from the previous row (a lag, a rolling mean and two ratios) and called its validation time-aware. In the training list only 15% of neighbouring rows share a weekday, which is what chance gives. Removing the four features changes the MSE by -155 (interval -461 to +152).

**3. Three suspected errors in the R features make no measurable difference.** A target mean computed before the split (-80, interval -226 to +66), historical congestion matched on hour without weekday, and a Nottingham term with no current value in it (+193 with both fixed, interval -51 to +438). They were worth fixing and they did not move the score.

**4. One feature group carries the model.** Removing the delay-dynamics group (trend, momentum and acceleration of the delay along the route) raises the MSE by 520 (interval 202 to 837). The marker of the group report asked what these features were for, and this is the answer. Congestion, time of day and historical deviation can each be removed with no measurable loss. A model with 12 of the 27 features (journey summaries, delay dynamics and the hour mean) scores 28,040 against 28,086 for the full set.

**5. Most of the error cannot be predicted from Sheffield.** The 19 worst journeys (1%) produce 39% of the squared error. They lost ten minutes on average after leaving Sheffield, for reasons that lie in the future at prediction time. Without them the MSE would be 17,187.

**6. Blending two of the group's own submissions would have beaten its best score, and this can be shown without the labels.** For submissions with known scores, the score of any blend with weights summing to one follows exactly from the scores and the files. An equal blend of the week 4 random forest and the week 5 XGBoost scores 27,917 on the hidden test set, against 28,078 for the best single submission. The same algebra showed that the saved week 4 file is stored in a different row order, and which order.

## Exploratory analysis

The marker also asked for more analysis by hour and weekday. Trains gain back four minutes on average between Sheffield and Nottingham. Hour of day explains 5.5% of the variance of that gain. Weekday explains 0.2%, which is not distinguishable from zero.

![Delay by hour and weekday](results/figures/fig02c_hour_and_weekday.png)

The Nottingham delay is flat for trains that reach Sheffield early and rises almost one for one for trains that are very late. This is why a model of the change after Sheffield works much better than a model of the Nottingham delay itself (28,408 against 32,142 with the same features).

![Nottingham delay against Sheffield delay](results/figures/fig02b_sheffield_to_nottingham.png)

## Repository layout

```
src/trains/          data loader, features, models, evaluation, blend identity, plotting
experiments/         five stage scripts, constants at the top, tables saved before figures
validation/          26 pytest tests
results/raw/         CSV tables behind every number
results/figures/     9 figures
results/predictions/ predictions for the 465 test journeys in the challenge format
results/summary_tables.txt
report/report.md     full report
data/README.md       what the data are and where to put them
run_all.py
```

## Running the project

```bash
pip install -r requirements.txt
# put trainsData.RData in data/raw/ (see data/README.md), then
python run_all.py                  # about 12 minutes on two cores
python -m pytest validation -q     # 26 tests
```

The R file is read directly in Python with the `rdata` package. Seeds are fixed at 42, with 2026 for the confirmation splits.

## Methods

- **Target.** The change in delay between Sheffield and Nottingham. The Sheffield delay is added back before scoring.
- **Evaluation.** Ten repeats of five-fold cross-validation. Every step that uses the target, such as the mean change for each hour, is fitted inside the training folds.
- **Comparison.** Paired differences on the same folds with the corrected resampled t-test of Nadeau and Bengio, which accounts for the overlap between training sets, and Holm adjustment across each family of comparisons.
- **Tuning.** XGBoost settings chosen by an inner three-fold cross-validation inside each outer fold, so the reported score includes the cost of choosing.
- **Final model.** Equal-weight average of four models chosen before the final comparison. They are the R feature set without row-order features, XGBoost with Huber loss on rebuilt features, a random forest, and a broken-stick regression followed by boosted trees.

## Limitations

- The labels of the 465 test journeys are hidden. No official score can be computed for the rebuild. The only rigorous statement is a range of 20,356 to 37,026, which is too wide to be useful.
- The gain of the final blend over the R model is not statistically distinguishable from zero.
- The members of the blend were picked after exploratory runs on the same data. The confirmation on fresh splits reduces this problem and does not remove it.
- There are no dates in the data, so effects that carry over from one train to the next on the same day cannot be modelled.
- The official scores of the group's submissions come from the group report. They are inputs to one analysis here and are not results of this rebuild.

## Data and credit

The challenge, the data and the scoring were set by the teaching team of MATH4069. The original R entry and its report are the work of the group. The data are not included in this repository. The Python code, tests, analysis and report here are my own work.
