# %% [markdown]
# # Clinic No-Show Prediction
# Goal: predict which appointments will be missed so the clinic can target
# reminders / selective overbooking.
#
# Sections: 1 Load & clean -> 2 EDA -> 3 Features -> 4 Splits -> 5 Models
# -> 6 Validation & threshold -> 7 Final test -> 8 Interpretation
# -> 9 Business cost analysis -> 10 Fairness
#
# Run in VS Code / Jupyter (the "# %%" markers split it into cells).

# %% 1. Imports and settings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score, roc_auc_score, classification_report,
    confusion_matrix, precision_score, recall_score,
    PrecisionRecallDisplay, RocCurveDisplay, ConfusionMatrixDisplay,
)

RANDOM_STATE = 42
DATA_PATH = r"C:\Users\hp\Downloads\archive (2)\KaggleV2-May-2016.csv"

# %% 2. Load and clean
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print("Missing values:", df.isna().sum().sum(), "| Duplicate rows:", df.duplicated().sum())

# Invalid ages (negative)
df = df[df["Age"] >= 0].copy()

# Dates
df["ScheduledDay"] = pd.to_datetime(df["ScheduledDay"], utc=True)
df["AppointmentDay"] = pd.to_datetime(df["AppointmentDay"], utc=True)

# Waiting days (date-level, because AppointmentDay has no time component)
df["WaitingDays"] = (
    df["AppointmentDay"].dt.normalize() - df["ScheduledDay"].dt.normalize()
).dt.days

# Appointment scheduled AFTER the appointment date is a data error
df = df[df["WaitingDays"] >= 0].copy()

# Target
df["NoShow"] = (df["No-show"] == "Yes").astype(int)
print("Rows for modeling:", len(df))
print("No-show rate: %.2f%%" % (df["NoShow"].mean() * 100))

# %% 3. EDA (charts for the README / portfolio)
df["AgeGroup"] = pd.cut(df["Age"], [-1, 17, 34, 49, 64, 200],
                        labels=["0-17", "18-34", "35-49", "50-64", "65+"])
df["WaitGroup"] = pd.cut(df["WaitingDays"], [-1, 0, 3, 7, 14, 30, 200],
                         labels=["Same day", "1-3", "4-7", "8-14", "15-30", "31+"])
df["AppointmentWeekday"] = df["AppointmentDay"].dt.day_name()

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, col in zip(axes, ["AgeGroup", "WaitGroup", "SMS_received"]):
    (df.groupby(col, observed=True)["NoShow"].mean() * 100).plot(kind="bar", ax=ax)
    ax.set_ylabel("No-show rate (%)")
    ax.set_title(f"No-show rate by {col}")
plt.tight_layout()
plt.savefig("name.png", dpi=150, bbox_inches="tight")
plt.show()

# SMS looks harmful at first glance. Check whether it is confounded with wait time.
print(df.groupby("SMS_received")["WaitingDays"].mean().round(1))
print((df.pivot_table(index="WaitGroup", columns="SMS_received", values="NoShow",
                      aggfunc="mean", observed=True) * 100).round(1))

# %% 4. Feature engineering
# Patient-history features use ONLY earlier appointments (no leakage).
df = df.sort_values(["PatientId", "AppointmentDay", "ScheduledDay"]).reset_index(drop=True)
g = df.groupby("PatientId")

df["PrevAppointments"] = g.cumcount()
df["PrevNoShows"] = g["NoShow"].cumsum() - df["NoShow"]
df["PrevNoShowRate"] = np.where(
    df["PrevAppointments"] > 0, df["PrevNoShows"] / df["PrevAppointments"].replace(0, np.nan), np.nan
)
df["HasHistory"] = (df["PrevAppointments"] > 0).astype(int)

df["ScheduledHour"] = df["ScheduledDay"].dt.hour
df["ScheduledWeekday"] = df["ScheduledDay"].dt.day_name()
df["SameDay"] = (df["WaitingDays"] == 0).astype(int)
df["ChronicCount"] = df[["Hipertension", "Diabetes", "Alcoholism"]].sum(axis=1)

categorical = ["Gender", "Neighbourhood", "AppointmentWeekday", "ScheduledWeekday"]
numeric = ["Age", "Scholarship", "Hipertension", "Diabetes", "Alcoholism", "Handcap",
           "SMS_received", "WaitingDays", "SameDay", "ScheduledHour", "ChronicCount",
           "PrevAppointments", "PrevNoShows", "PrevNoShowRate", "HasHistory"]

X = df[categorical + numeric]
y = df["NoShow"]
groups = df["PatientId"]

# %% 5. Splits (patients never appear in more than one set)
outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2026)
dev_idx, test_idx = next(outer.split(X, y, groups))
X_dev, y_dev, g_dev = X.iloc[dev_idx], y.iloc[dev_idx], groups.iloc[dev_idx]
X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
tr_idx, val_idx = next(inner.split(X_dev, y_dev, g_dev))
X_tr, y_tr = X_dev.iloc[tr_idx], y_dev.iloc[tr_idx]
X_val, y_val = X_dev.iloc[val_idx], y_dev.iloc[val_idx]

print("Train/Val/Test rows:", len(X_tr), len(X_val), len(X_test))
assert not set(groups.iloc[dev_idx]) & set(groups.iloc[test_idx]), "Patient leakage!"

# %% 6. Models
# Linear / tree-ensemble preprocessing
linear_prep = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", Pipeline([("imp", __import__("sklearn.impute", fromlist=["SimpleImputer"])
                       .SimpleImputer(strategy="constant", fill_value=0)),
                      ("sc", StandardScaler())]), numeric),
])

# HistGradientBoosting handles NaN and categoricals natively
hgb_prep = ColumnTransformer([
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), categorical),
    ("num", "passthrough", numeric),
])
n_cat = len(categorical)

models = {
    "Baseline": DummyClassifier(strategy="prior"),
    "Logistic Regression": Pipeline([
        ("prep", linear_prep),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
    "Random Forest": Pipeline([
        ("prep", linear_prep),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=30,
                                       class_weight="balanced_subsample",
                                       random_state=RANDOM_STATE, n_jobs=-1))]),
    "HistGradientBoosting": Pipeline([
        ("prep", hgb_prep),
        ("clf", HistGradientBoostingClassifier(
            categorical_features=list(range(n_cat)),
            max_depth=6, learning_rate=0.05, max_iter=300,
            class_weight="balanced", random_state=RANDOM_STATE))]),
}

rows = []
for name, model in models.items():
    model.fit(X_tr, y_tr)
    p = model.predict_proba(X_val)[:, 1]
    pred = (p >= 0.5).astype(int)
    rows.append({
        "model": name,
        "ROC-AUC": roc_auc_score(y_val, p),
        "Avg precision": average_precision_score(y_val, p),
        "Precision@0.5": precision_score(y_val, pred, zero_division=0),
        "Recall@0.5": recall_score(y_val, pred),
    })
results = pd.DataFrame(rows).round(3).sort_values("Avg precision", ascending=False)
print(results.to_string(index=False))

# %% 7. Hyperparameter tuning (grouped CV so patients stay separated)
param_dist = {
    "clf__max_depth": [3, 4, 6, 8, None],
    "clf__learning_rate": [0.02, 0.05, 0.1],
    "clf__max_iter": [150, 300, 500],
    "clf__min_samples_leaf": [20, 50, 100],
    "clf__l2_regularization": [0.0, 0.1, 1.0],
}
search = RandomizedSearchCV(
    models["HistGradientBoosting"], param_dist, n_iter=15,
    scoring="average_precision", cv=GroupKFold(n_splits=3),
    random_state=RANDOM_STATE, n_jobs=-1, verbose=1,
)
search.fit(X_dev, y_dev, groups=g_dev)   # dev set only; the test set is untouched
print("Best params:", search.best_params_)
print("CV average precision: %.3f" % search.best_score_)
best_model = search.best_estimator_

# %% 8. Threshold choice on validation data (NOT the test set)
best_model.fit(X_tr, y_tr)
val_p = best_model.predict_proba(X_val)[:, 1]
for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
    pred = (val_p >= t).astype(int)
    print(f"t={t:.1f} precision={precision_score(y_val, pred, zero_division=0):.3f} "
          f"recall={recall_score(y_val, pred):.3f} flagged={pred.sum()}")

CHOSEN_THRESHOLD = 0.5   # set from the validation table above, then do not change it

# %% 9. Final test evaluation (run ONCE)
final_model = search.best_estimator_
final_model.fit(X_dev, y_dev)
test_p = final_model.predict_proba(X_test)[:, 1]
test_pred = (test_p >= CHOSEN_THRESHOLD).astype(int)

print("Test ROC-AUC: %.3f" % roc_auc_score(y_test, test_p))
print("Test average precision: %.3f (no-skill = %.3f)" % (average_precision_score(y_test, test_p), y_test.mean()))
print(classification_report(y_test, test_pred, target_names=["Attended", "No-show"]))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
RocCurveDisplay.from_predictions(y_test, test_p, ax=axes[0])
PrecisionRecallDisplay.from_predictions(y_test, test_p, ax=axes[1])
ConfusionMatrixDisplay.from_predictions(y_test, test_pred, ax=axes[2], colorbar=False)
plt.tight_layout()
plt.savefig("name.png", dpi=150, bbox_inches="tight")
plt.show()

# %% 10. Probability calibration (clinics use probabilities, not just labels)
group_splits = list(GroupKFold(n_splits=3).split(X_dev, y_dev, g_dev))

calibrated = CalibratedClassifierCV(search.best_estimator_, method="isotonic",
                                    cv=group_splits)
calibrated.fit(X_dev, y_dev)
cal_p = calibrated.predict_proba(X_test)[:, 1]

fig, ax = plt.subplots(figsize=(5, 5))
for label, probs in [("Raw", test_p), ("Calibrated", cal_p)]:
    frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10)
    ax.plot(mean_pred, frac_pos, marker="o", label=label)
ax.plot([0, 1], [0, 1], "k--", label="Perfect")
ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed no-show rate")
ax.legend(); 
plt.savefig("name.png", dpi=150, bbox_inches="tight")
plt.show()

# %% 11. Interpretation: permutation importance
imp = permutation_importance(final_model, X_test, y_test, scoring="average_precision",
                             n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
imp_df = (pd.DataFrame({"feature": X_test.columns, "importance": imp.importances_mean,
                        "std": imp.importances_std})
          .sort_values("importance", ascending=True))
imp_df.plot(kind="barh", x="feature", y="importance", xerr=imp_df["std"], legend=False, figsize=(7, 6))
plt.title("Permutation importance (test set)"); plt.tight_layout(); 
plt.savefig("name.png", dpi=150, bbox_inches="tight")
plt.show()

# Optional SHAP (pip install shap). Run on a sample for speed.
# import shap
# prep = final_model.named_steps["prep"]
# Xs = pd.DataFrame(prep.transform(X_test.sample(2000, random_state=1)),
#                   columns=categorical + numeric)
# explainer = shap.TreeExplainer(final_model.named_steps["clf"])
# shap.summary_plot(explainer.shap_values(Xs), Xs)

# %% 12. Business cost analysis
# ASSUMPTIONS - replace with real clinic numbers.
COST_EMPTY_SLOT = 50.0     # revenue/time lost when a patient doesn't show
COST_REMINDER = 2.0        # cost of a phone call to one patient
REMINDER_SUCCESS = 0.30    # share of would-be no-shows a call converts into attendance

results_cost = []
n = len(y_test)
for top_pct in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]:
    k = int(n * top_pct)
    order = np.argsort(-test_p)[:k]
    caught = y_test.iloc[order].sum()
    recall_at_k = caught / y_test.sum()
    saved = caught * REMINDER_SUCCESS * COST_EMPTY_SLOT
    spent = k * COST_REMINDER
    results_cost.append({"Called (top %)": int(top_pct * 100),
                         "Patients called": k,
                         "No-shows reached (%)": round(recall_at_k * 100, 1),
                         "Net benefit": round(saved - spent, 0)})
print(pd.DataFrame(results_cost).to_string(index=False))
# Report as: "Calling the top 20% highest-risk patients reaches X% of no-shows."

# %% 13. Fairness check: performance by group (test set)
def group_report(col_values, name):
    out = []
    for grp in sorted(col_values.dropna().unique(), key=str):
        m = (col_values == grp).to_numpy()
        if m.sum() < 50 or y_test.iloc[m].sum() == 0:
            continue
        out.append({name: grp, "n": int(m.sum()),
                    "no-show rate": round(y_test.iloc[m].mean(), 3),
                    "flag rate": round(test_pred[m].mean(), 3),
                    "recall": round(recall_score(y_test.iloc[m], test_pred[m]), 3),
                    "precision": round(precision_score(y_test.iloc[m], test_pred[m], zero_division=0), 3)})
    return pd.DataFrame(out)

print(group_report(X_test["Gender"], "Gender").to_string(index=False))
print(group_report(pd.cut(X_test["Age"], [-1, 17, 34, 49, 64, 200],
                          labels=["0-17", "18-34", "35-49", "50-64", "65+"]), "AgeGroup").to_string(index=False))

# Caution for the write-up: use scores to ADD support (reminders, transport help),
# never to deny or deprioritize care for a group.