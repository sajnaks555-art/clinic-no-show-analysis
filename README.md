# clinic-no-show-analysis
# Clinic Appointment No-Show Prediction

Predicting which medical appointments will be missed, so a clinic can target reminders where they matter most.

**Stack:** Python, pandas, NumPy, scikit-learn, matplotlib

## Problem

About 1 in 5 appointments in this dataset is a no-show. Each one wastes a slot that another patient could have used. Calling every patient is expensive, so the question is: **can we rank appointments by risk and contact only the highest-risk ones?**

## Dataset

[Medical Appointment No Shows (Kaggle)](https://www.kaggle.com/datasets/joniarroba/noshowappointments): 110,527 appointments from public clinics in Brazil.
Download `KaggleV2-May-2016.csv` and place it in a `data/` folder (the data is not included in this repo).

After removing invalid rows (negative age, appointments scheduled after the appointment date), **110,521 appointments** were used. The overall no-show rate is **20.19%**.

## Approach

1. **Cleaning:** removed invalid ages and impossible dates, built `WaitingDays` (appointment date minus booking date).
2. **Feature engineering:** patient history (previous appointments, previous no-shows, previous no-show rate, computed only from *earlier* appointments to avoid leakage), same-day flag, scheduled hour and weekday, chronic condition count.
3. **Leakage-safe splits:** all splits are grouped by patient, so the same patient never appears in both training and test data. A final test set was held out and evaluated once.
4. **Models:** baseline, logistic regression, random forest, gradient boosting (HistGradientBoosting), tuned with `RandomizedSearchCV` and grouped cross-validation.
5. **Evaluation:** ROC-AUC and average precision (more informative than accuracy for an imbalanced target), threshold analysis, calibration, subgroup checks.
6. **Business view:** cost analysis of calling the top-N% highest-risk patients.

## Results

### Model comparison (validation set)

| Model | ROC-AUC | Avg. precision | Precision @0.5 | Recall @0.5 |
|---|---|---|---|---|
| **HistGradientBoosting** | **0.746** | **0.403** | 0.325 | 0.770 |
| Random Forest | 0.743 | 0.394 | 0.302 | 0.898 |
| Logistic Regression | 0.734 | 0.376 | 0.313 | 0.831 |
| Baseline | 0.500 | 0.205 | 0.000 | 0.000 |

### Final held-out test (22,036 appointments, unseen patients)

- **ROC-AUC: 0.745**
- **Average precision: 0.395** (a model with no skill would score 0.201, so roughly 2x better)
- At a 0.5 threshold: no-show recall 0.80, precision 0.32

The model is a useful ranking tool, not a precise predictor: no-shows depend on many things not in this data.

![ROC, PR and confusion matrix](images/roc_pr_confusion.png)

### Business impact: whom to call

Ranking appointments by predicted risk and calling only the top group:

| Patients called (top %) | No-shows reached |
|---|---|
| 10% | 22.1% |
| 20% | 39.7% |
| 30% | 54.2% |
| 50% | 79.3% |

Calling the top 20% reaches almost **40% of all no-shows**, about twice what random calling would. Because a 0.5 threshold flags roughly half of all appointments, a **top-N% ranking** is a more practical way to use the model than a fixed cutoff.

*Cost assumptions (placeholders, replace with real clinic figures): missed slot = 50, reminder call = 2, a call prevents 30% of no-shows.*

## Key insights

**1. Waiting time is the strongest pattern.** Same-day appointments have a 4.6% no-show rate, versus about 37% when the wait is 15 days or more.

**2. SMS looks harmful but isn't.** Overall, SMS recipients appear to miss more appointments. This is a confounder: SMS is only sent for longer-wait bookings (average wait 19 days vs 6 days). Within each wait group, SMS recipients no-show *less*:

| Wait | No SMS | SMS |
|---|---|---|
| 8-14 days | 33.8% | 28.1% |
| 15-30 days | 36.9% | 29.8% |
| 31+ days | 37.5% | 30.2% |

This is an observed association, not proof of causation, because who receives an SMS was not randomized.

**3. Top predictive features:** TOP_FEATURES_PLACEHOLDER

![No-show rates](images/eda_rates.png)
![Feature importance](images/feature_importance.png)

## Fairness check

- **Gender:** performance is nearly identical for women and men (recall 0.80 vs 0.80).
- **Age:** the model catches no-shows much better in younger patients (recall about 0.89 for ages 0-34) than in older patients (0.59 for 50-64, 0.51 for 65+). Older patients no-show less often overall, but the model misses about half of those who do.

The risk scores should be used to **add support** (reminders, transport help, easier rebooking), never to deny or deprioritize care for any group.

## Limitations

- Data covers one region and a short period (a few weeks), so results may not transfer to other clinics.
- Moderate predictive power (ROC-AUC 0.745): there is no information on transport, weather, work schedules or reasons for missing.
- The SMS result is observational.
- Cost figures are illustrative assumptions.

## Future work

- Test whether reminders reduce no-shows using an A/B trial.
- Add external features (weather, distance to clinic).
- Build a Streamlit app that scores a new appointment.
- Build a Power BI dashboard of no-show rates by segment.

## Run it

```bash
pip install -r requirements.txt
# place KaggleV2-May-2016.csv in data/
python clinic_no_show_analysis.py
```
