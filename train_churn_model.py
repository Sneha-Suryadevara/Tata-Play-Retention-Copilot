
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from sklearn.model_selection import (
    train_test_split, GridSearchCV, StratifiedKFold
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from features import build_features


# ============================================================
# 1. PATHS AND LOAD DATA
# ============================================================

BASE_DIR = Path(__file__).parent
CLEAN_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")

TARGET = "churned"
ID = "subscriber_id"

print("Subscribers loaded:", len(subscribers))
print("Recharge records loaded:", len(recharges))


# ============================================================
# 2. SPLIT DATA BEFORE FEATURE ENGINEERING
# ============================================================

train_val, test = train_test_split(
    subscribers,
    test_size=0.20,
    stratify=subscribers[TARGET],
    random_state=42
)

train, validation = train_test_split(
    train_val,
    test_size=0.25,
    stratify=train_val[TARGET],
    random_state=42
)

print("\n========== DATA SPLIT ==========")

for name, data in [
    ("Training", train),
    ("Validation", validation),
    ("Test", test)
]:
    churners = int(data[TARGET].sum())
    print(
        f"{name}: rows={len(data)}, "
        f"churners={churners}, "
        f"non-churners={len(data)-churners}, "
        f"churn rate={data[TARGET].mean():.2%}"
    )

# Check that subscribers do not overlap.
assert set(train[ID]).isdisjoint(set(validation[ID]))
assert set(train[ID]).isdisjoint(set(test[ID]))
assert set(validation[ID]).isdisjoint(set(test[ID]))

assert len(train) == 1440
assert len(validation) == 480
assert len(test) == 480

print("Split and overlap checks: PASSED")


# ============================================================
# 3. BUILD RECHARGE FEATURES
# ============================================================

train = build_features(train, recharges)
validation = build_features(validation, recharges)
test = build_features(test, recharges)

print("\n========== FEATURE ENGINEERING ==========")
print("Training shape:", train.shape)
print("Validation shape:", validation.shape)
print("Test shape:", test.shape)

print(
    "Missing recency values:",
    train["recency_days"].isna().sum()
    + validation["recency_days"].isna().sum()
    + test["recency_days"].isna().sum()
)

print(
    train[
        [ID, "n_success_6m", "n_failed_6m", "recency_days"]
    ].head().to_string(index=False)
)


# ============================================================
# 4. DEFINE FEATURES
# ============================================================

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

feature_columns = numeric_features + categorical_features

X_train = train[feature_columns]
X_val = validation[feature_columns]
X_test = test[feature_columns]

y_train = train[TARGET]
y_val = validation[TARGET]
y_test = test[TARGET]


# ============================================================
# 5. PREPROCESSING PIPELINE
# ============================================================

def make_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])


def make_model(classifier):
    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", classifier)
    ])


# Fit preprocessing only on training data.
preprocessor = make_preprocessor()

X_train_transformed = preprocessor.fit_transform(X_train)
X_val_transformed = preprocessor.transform(X_val)
X_test_transformed = preprocessor.transform(X_test)


def count_missing(matrix):
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return int(np.isnan(matrix).sum())


print("\n========== PREPROCESSING CHECKS ==========")
print("Training shape:", X_train_transformed.shape)
print("Validation shape:", X_val_transformed.shape)
print("Test shape:", X_test_transformed.shape)

print("Training missing values:", count_missing(X_train_transformed))
print("Validation missing values:", count_missing(X_val_transformed))
print("Test missing values:", count_missing(X_test_transformed))

# Show values learned from training data only.
numeric_imputer = (
    preprocessor.named_transformers_["num"].named_steps["imputer"]
)
numeric_scaler = (
    preprocessor.named_transformers_["num"].named_steps["scaler"]
)

age_position = numeric_features.index("age")
tenure_position = numeric_features.index("tenure_months")

print("Training-only median age:",
      numeric_imputer.statistics_[age_position])

print("Training-only mean tenure:",
      round(numeric_scaler.mean_[tenure_position], 2))

print("Full-data mean tenure for comparison:",
      round(subscribers["tenure_months"].mean(), 2))

print("Encoded feature count:",
      len(preprocessor.get_feature_names_out()))


# ============================================================
# 6. DATA LEAKAGE EXPERIMENT
# ============================================================

print("\n========== LEAKAGE EXPERIMENT ==========")

leaky_numeric = numeric_features + ["next_cycle_recharge_inr"]
leaky_categorical = categorical_features + ["closure_request_logged"]
leaky_columns = leaky_numeric + leaky_categorical

leaky_preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), leaky_numeric),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), leaky_categorical)
])

leaky_model = Pipeline([
    ("preprocessor", leaky_preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100, random_state=42
    ))
])

clean_model = make_model(
    RandomForestClassifier(n_estimators=100, random_state=42)
)

for name, model, columns in [
    ("With leakage", leaky_model, leaky_columns),
    ("Without leakage", clean_model, feature_columns)
]:
    model.fit(train[columns], y_train)
    predictions = model.predict(validation[columns])

    print(name)
    print("Accuracy:", round(accuracy_score(y_val, predictions), 4))
    print("F1:", round(f1_score(y_val, predictions), 4))


# ============================================================
# 7. BASELINE AND INITIAL MODEL EXPERIMENTS
# ============================================================

print("\n========== MODEL EXPERIMENTS ==========")

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train_transformed, y_train)

baseline_predictions = baseline.predict(X_val_transformed)

print("\nMajority Class Baseline")
print("Accuracy:", accuracy_score(y_val, baseline_predictions))
print("F1:", f1_score(y_val, baseline_predictions, zero_division=0))


initial_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

for name, classifier in initial_models.items():
    model = make_model(classifier)
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    print("\n", name)
    print("Training accuracy:",
          round(accuracy_score(y_train, train_predictions), 4))
    print("Validation accuracy:",
          round(accuracy_score(y_val, val_predictions), 4))
    print("Validation F1:",
          round(f1_score(y_val, val_predictions, zero_division=0), 4))


# Decision Tree depth experiment.
print("\nDecision Tree Depth Experiment")

depth_results = []

for depth in range(1, 11):
    model = make_model(
        DecisionTreeClassifier(max_depth=depth, random_state=42)
    )
    model.fit(X_train, y_train)

    depth_results.append({
        "max_depth": depth,
        "train_accuracy": accuracy_score(
            y_train, model.predict(X_train)
        ),
        "validation_f1": f1_score(
            y_val, model.predict(X_val), zero_division=0
        )
    })

print(pd.DataFrame(depth_results).round(4).to_string(index=False))


# ============================================================
# 8. HYPERPARAMETER TUNING
# ============================================================

print("\n========== GRID SEARCH CV ==========")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

lr_grid = GridSearchCV(
    make_model(LogisticRegression(max_iter=1000)),
    {"classifier__C": [0.01, 0.1, 1, 10, 100]},
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

rf_grid = GridSearchCV(
    make_model(RandomForestClassifier(random_state=42)),
    {
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [3, 4, 5, 6, 8],
        "classifier__max_features": [3, 4, 5]
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

lr_grid.fit(X_train, y_train)
rf_grid.fit(X_train, y_train)

for name, search in [
    ("Logistic Regression", lr_grid),
    ("Random Forest", rf_grid)
]:
    best_index = search.best_index_
    std = search.cv_results_["std_test_score"][best_index]

    print("\n", name)
    print("Best parameters:", search.best_params_)
    print("Mean CV F1:", round(search.best_score_, 4))
    print("CV standard deviation:", round(std, 4))

print("Random Forest combinations:", 45)
print("Expected Random Forest fits:", 225)


# ============================================================
# 9. BUSINESS COST AND THRESHOLD SELECTION
# ============================================================

# Missed churner costs INR 1,200.
# Unnecessary retention offer costs INR 300.

def find_best_threshold(model, X, y, name):
    probabilities = model.predict_proba(X)[:, 1]
    results = []

    for threshold in np.arange(0.10, 0.91, 0.05):
        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y, predictions, labels=[0, 1]
        ).ravel()

        cost = (1200 * fn) + (300 * fp)

        results.append({
            "threshold": round(float(threshold), 2),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "cost": cost,
            "precision": precision_score(
                y, predictions, zero_division=0
            ),
            "recall": recall_score(
                y, predictions, zero_division=0
            ),
            "F1": f1_score(y, predictions, zero_division=0)
        })

    results = pd.DataFrame(results)
    best = results.loc[results["cost"].idxmin()]

    print("\n", name, "Validation Threshold Results")
    print(results.to_string(index=False))
    print("Best threshold:", best["threshold"])
    print("Lowest validation cost: INR", f"{int(best['cost']):,}")

    return best


lr_best = find_best_threshold(
    lr_grid.best_estimator_, X_val, y_val, "Logistic Regression"
)

rf_best = find_best_threshold(
    rf_grid.best_estimator_, X_val, y_val, "Random Forest"
)

print("\n========== VALIDATION COST COMPARISON ==========")
print("Logistic Regression: INR", f"{int(lr_best['cost']):,}")
print("Random Forest: INR", f"{int(rf_best['cost']):,}")


# Select the model with the lowest validation business cost.
if rf_best["cost"] < lr_best["cost"]:
    selected_name = "Random Forest"
    selected_model = rf_grid.best_estimator_
    selected_threshold = float(rf_best["threshold"])
    selected_validation_cost = int(rf_best["cost"])
else:
    selected_name = "Logistic Regression"
    selected_model = lr_grid.best_estimator_
    selected_threshold = float(lr_best["threshold"])
    selected_validation_cost = int(lr_best["cost"])

print("\nSelected model:", selected_name)
print("Selected threshold:", selected_threshold)
print("Validation cost: INR", f"{selected_validation_cost:,}")


# ============================================================
# 10. FINAL TEST EVALUATION
# ============================================================

# The test data is used only after model and threshold selection.

print("\n========== FINAL TEST EVALUATION ==========")

test_probabilities = selected_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()

test_accuracy = accuracy_score(y_test, test_predictions)
test_precision = precision_score(
    y_test, test_predictions, zero_division=0
)
test_recall = recall_score(
    y_test, test_predictions, zero_division=0
)
test_f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

test_cost = (1200 * fn) + (300 * fp)

print("Selected model:", selected_name)
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)
print("Accuracy:", round(test_accuracy, 4))
print("Precision:", round(test_precision, 4))
print("Recall:", round(test_recall, 4))
print("F1:", round(test_f1, 4))
print("Business cost: INR", f"{test_cost:,}")


# Compare with simple business strategies.
actual_churners = int(y_test.sum())
actual_non_churners = len(y_test) - actual_churners

no_action_cost = actual_churners * 1200
offer_everyone_cost = actual_non_churners * 300

print("\n========== BUSINESS BASELINE COMPARISON ==========")
print("No action cost: INR", f"{no_action_cost:,}")
print("Offer everyone cost: INR", f"{offer_everyone_cost:,}")
print("Selected model cost: INR", f"{test_cost:,}")
print("Savings vs no action: INR",
      f"{no_action_cost - test_cost:,}")
print("Savings vs offer everyone: INR",
      f"{offer_everyone_cost - test_cost:,}")


# Assignment acceptance checks.
print("\n========== ACCEPTANCE CHECKS ==========")
print("Test cost <= INR 74,160:", test_cost <= 74160)
print("Test recall >= 0.55:", test_recall >= 0.55)
print("Test F1 >= 0.50:", test_f1 >= 0.50)


# ============================================================
# 11. SAVE MODEL AND TEST SCORES
# ============================================================

print("\n========== SAVING OUTPUTS ==========")

model_path = OUTPUT_DIR / "churn_model.joblib"
scores_path = OUTPUT_DIR / "test_scores.csv"

joblib.dump(selected_model, model_path)

test_scores = pd.DataFrame({
    "subscriber_id": test[ID].values,
    "churn_probability": test_probabilities,
    "churned": y_test.values
})

test_scores.to_csv(scores_path, index=False)

print("Model saved:", model_path)
print("Test scores saved:", scores_path)
print("CSV rows:", len(test_scores))
print("CSV columns:", list(test_scores.columns))


# ============================================================
# 12. RELOAD MODEL AND VERIFY
# ============================================================

reloaded_model = joblib.load(model_path)

reloaded_probabilities = reloaded_model.predict_proba(X_test)[:, 1]

reloaded_predictions = (
    reloaded_probabilities >= selected_threshold
).astype(int)

print("\n========== MODEL RELOAD CHECK ==========")
print(
    "Predictions exactly match:",
    np.array_equal(test_predictions, reloaded_predictions)
)
print(
    "Probabilities match:",
    np.allclose(test_probabilities, reloaded_probabilities)
)


# ============================================================
# 13. MODEL EXPLANATIONS
# ============================================================

# Random Forest feature importance.
print("\n========== RANDOM FOREST TOP 5 FEATURES ==========")

rf_model = rf_grid.best_estimator_

rf_names = (
    rf_model.named_steps["preprocessor"].get_feature_names_out()
)
rf_values = (
    rf_model.named_steps["classifier"].feature_importances_
)

rf_importance = pd.DataFrame({
    "feature": rf_names,
    "importance": rf_values
}).sort_values("importance", ascending=False)

print(rf_importance.head(5).to_string(index=False))


# Logistic Regression coefficient explanation.
print("\n========== LOGISTIC REGRESSION COEFFICIENTS ==========")

lr_model = lr_grid.best_estimator_

lr_names = (
    lr_model.named_steps["preprocessor"].get_feature_names_out()
)
lr_values = lr_model.named_steps["classifier"].coef_[0]

lr_coefficients = pd.DataFrame({
    "feature": lr_names,
    "coefficient": lr_values
})

print("\nTop positive coefficients:")
print(
    lr_coefficients.nlargest(5, "coefficient").to_string(index=False)
)

print("\nTop negative coefficients:")
print(
    lr_coefficients.nsmallest(5, "coefficient").to_string(index=False)
)


# Show Logistic Regression's five CV fold scores.
print("\n========== LOGISTIC REGRESSION CV FOLD SCORES ==========")

for fold in range(5):
    score = lr_grid.cv_results_[
        f"split{fold}_test_score"
    ][lr_grid.best_index_]

    print(f"Fold {fold + 1}: {score:.4f}")

print(
    "CV standard deviation:",
    round(
        lr_grid.cv_results_["std_test_score"][lr_grid.best_index_],
        4
    )
)

print("\n========== PART B MODELING COMPLETED ==========")
