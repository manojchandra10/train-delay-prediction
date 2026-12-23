# Data

The data come from Challenge 4 of the spring project in MATH4069 Statistical Machine Learning at the University of Nottingham. The file is teaching material and is **not included** in this repository.

## The challenge file

Place `trainsData.RData` in `data/raw/`. Stage 1 checks the journey counts and stops if they differ.

| Object in the file | Content |
|---|---|
| `trainingData` | List of 1,859 journeys from Leeds, each with timings up to Sheffield, a congestion snapshot and the arrival delay at Nottingham |
| `testData` | List of 465 journeys in the same layout, with the Nottingham arrival time and delay left blank |
| `historicalCongestion` | 126 rows, one per weekday and hour (06 to 23), with average train counts and average delays at Leeds, Sheffield and Nottingham over about five years |

SHA-256 of the file used here is `57242f226f06d5ae3037ce1dce22e3c0de92d2fdbbe64beeb2265c3b62ee5624`.

Each journey holds three small tables.

- **timings** One row per leg, with train code, weekday, departure station, actual and scheduled departure time, arrival station, actual and scheduled arrival time. Times are text in `HH:MM:SS`.
- **congestion** One row with weekday, hour, and for Leeds, Sheffield and Nottingham the number of trains and their average delay in the previous hour.
- **arrival** One row with the scheduled and actual arrival at Nottingham and `delay.secs`, the target.

The file is read in Python with the `rdata` package. No R installation is needed.

## The group's saved submissions (optional)

Stage 5 can use the five prediction files that the group submitted during the challenge. Place them in `data/raw/group_submissions/` under their original names.

| File | Official hidden-test MSE (from the group report) |
|---|---:|
| `trains_group_F_week2.csv` | 32,505 |
| `trains_group_F_week_3.csv` | 30,239 |
| `trains_group_F_week4.csv` | 28,947 |
| `trains_prediction_group_F_week5.csv` | 28,078 |
| `trians_group_F_final.csv` | 28,416 |

These files and scores belong to the original group entry. They are inputs to one analysis in this project and are never presented as results of the rebuild. If the folder is empty, stage 5 skips that analysis.

## Output folders

- `data/processed/` holds the flat tables and feature tables. It is rebuilt by `python run_all.py` and ignored by git.
- `results/raw/` holds the result tables behind every number in the report.
- `results/predictions/trains_predictions_rebuild.csv` holds the predictions for the 465 test journeys in the format the challenge asked for.
