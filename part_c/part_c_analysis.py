from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ==================================================
# PART C - CUSTOMER SEGMENTATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# ==================================================
# 1. LOAD CLEAN SUBSCRIBER DATA
# ==================================================

subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")

print("=" * 65)
print("PART C - CUSTOMER SEGMENTATION")
print("=" * 65)

print("\nSubscribers loaded:", len(subscribers))

# ==================================================
# 2. SELECT CLUSTERING FEATURES
# ==================================================

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X_cluster = subscribers[cluster_features].copy()

print("\nClustering features:")
print(cluster_features)

print("\nMissing values:")
print(X_cluster.isnull().sum())

if X_cluster.isnull().any().any():
    raise ValueError("Missing values found in clustering features.")

# ==================================================
# 3. STANDARDIZE FEATURES
# ==================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_cluster)

print("\nStandardized data shape:", X_scaled.shape)

# ==================================================
# 4. TEST K-MEANS FOR K = 2 TO 8
# ==================================================

kmeans_results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_

    silhouette = silhouette_score(
        X_scaled,
        labels
    )

    kmeans_results.append({
        "K": k,
        "inertia": inertia,
        "silhouette_score": silhouette
    })

    print(
        f"\nK = {k}"
        f"\nInertia = {inertia:.2f}"
        f"\nSilhouette Score = {silhouette:.4f}"
    )

# ==================================================
# 5. SAVE COMPARISON TABLE
# ==================================================

kmeans_comparison = pd.DataFrame(kmeans_results)

kmeans_comparison.to_csv(
    OUTPUT_DIR / "kmeans_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("K-MEANS COMPARISON REPORT")
print("=" * 65)

print(kmeans_comparison.to_string(index=False))

print("\nSaved successfully:")
print(OUTPUT_DIR / "kmeans_comparison.csv")


# ==================================================
# 6. FINAL K-MEANS MODEL: K = 4
# ==================================================

FINAL_K = 4

kmeans = KMeans(
    n_clusters=FINAL_K,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = kmeans.fit_predict(X_scaled)

print("\n" + "=" * 65)
print("FINAL CUSTOMER SEGMENTATION: K = 4")
print("=" * 65)

# ==================================================
# 7. PROFILE EACH SEGMENT
# ==================================================

segment_profile = subscribers.groupby("segment_id").agg(
    customer_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

segment_profile["churn_rate"] *= 100

# Identify Premium and At-Risk segments
premium_segment = segment_profile.loc[
    segment_profile["mean_monthly_recharge"].idxmax(),
    "segment_id"
]

at_risk_segment = segment_profile.loc[
    segment_profile["churn_rate"].idxmax(),
    "segment_id"
]

# Assign business names
def assign_segment_name(row):

    if row["segment_id"] == at_risk_segment:
        return "At-Risk"

    elif row["segment_id"] == premium_segment:
        return "Premium"

    elif row["mean_tenure"] >= segment_profile["mean_tenure"].median():
        return "Loyal Regulars"

    else:
        return "Value Seekers"


segment_profile["segment_name"] = segment_profile.apply(
    assign_segment_name,
    axis=1
)

# Recommended business actions
segment_actions = {
    "At-Risk": "Prioritize retention calls and targeted recharge offers",
    "Premium": "Provide loyalty benefits and premium plan upgrades",
    "Loyal Regulars": "Encourage auto-renewal and long-term subscriptions",
    "Value Seekers": "Offer affordable plans and relevant add-ons"
}

segment_profile["recommended_action"] = (
    segment_profile["segment_name"].map(segment_actions)
)

print("\nSEGMENT PROFILE")
print(segment_profile.to_string(index=False))

print("\nPremium segment ID:", premium_segment)
print("At-Risk segment ID:", at_risk_segment)

# ==================================================
# 8. ASSIGN SEGMENT NAMES TO SUBSCRIBERS
# ==================================================

segment_name_map = dict(
    zip(
        segment_profile["segment_id"],
        segment_profile["segment_name"]
    )
)

subscribers["segment_name"] = (
    subscribers["segment_id"].map(segment_name_map)
)

# ==================================================
# 9. NEW SUBSCRIBER ASSIGNMENT BY HAND
# ==================================================

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_subscriber_scaled = scaler.transform(new_subscriber)

distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_subscriber_scaled,
    axis=1
)

nearest_segment_id = int(np.argmin(distances))

predicted_segment_id = int(
    kmeans.predict(new_subscriber_scaled)[0]
)

print("\n" + "=" * 65)
print("NEW SUBSCRIBER MANUAL ASSIGNMENT")
print("=" * 65)

for segment_id, distance in enumerate(distances):
    print(
        f"Segment {segment_id}: "
        f"Euclidean distance = {distance:.4f}"
    )

print("\nNearest segment ID:", nearest_segment_id)
print("kmeans.predict segment ID:", predicted_segment_id)
print(
    "Assigned segment name:",
    segment_name_map[nearest_segment_id]
)

assert nearest_segment_id == predicted_segment_id, (
    "Manual assignment and KMeans prediction do not match."
)

print("Manual assignment verification: PASSED")

# ==================================================
# 10. SAVE SEGMENT ASSIGNMENTS
# ==================================================

segments_output = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

segments_output.to_csv(
    OUTPUT_DIR / "segments.csv",
    index=False
)

print("\nSaved successfully:")
print(OUTPUT_DIR / "segments.csv")

print("Segment rows:", len(segments_output))


 
# ================================================================
# TASK 3(A): CORRELATION ANALYSIS
# ================================================================

print("\n" + "=" * 65)
print("TASK 3(A): CORRELATION ANALYSIS")
print("=" * 65)

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[correlation_features].corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

correlation_matrix.to_csv(OUTPUT_DIR / "correlation_matrix.csv")

print("\nHIGHLY CORRELATED FEATURE PAIRS (ABS CORRELATION > 0.9)")

high_correlation_pairs = []

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        feature_1 = correlation_features[i]
        feature_2 = correlation_features[j]

        correlation = correlation_matrix.loc[feature_1, feature_2]

        if abs(correlation) > 0.9:
            high_correlation_pairs.append({
                "feature_1": feature_1,
                "feature_2": feature_2,
                "correlation": correlation
            })

for pair in high_correlation_pairs:
    print(
        f"{pair['feature_1']} vs {pair['feature_2']}: "
        f"{pair['correlation']:.3f}"
    )

# ================================================================
# TASK 3(B): SPEND PREDICTION
# ================================================================

print("\n" + "=" * 65)
print("TASK 3(B): SPEND PREDICTION")
print("=" * 65)

spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

# Use only subscribers who have not churned
spend_data = subscribers[
    subscribers["churned"] == 0
].dropna(subset=spend_features + [target]).copy()

X = spend_data[spend_features]
y = spend_data[target]

print("\nNon-churned subscribers:", len(spend_data))

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Evaluation function
def evaluate_spend_model(model_name, model, X_test, y_test):
    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    return {
        "model": model_name,
        "best_alpha": "N/A",
        "cv_r2": np.nan,
        "test_r2": r2,
        "mae": mae,
        "rmse": rmse
    }

# Linear Regression
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

linear_cv_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

linear_result = evaluate_spend_model(
    "Linear Regression",
    linear_pipeline,
    X_test,
    y_test
)

linear_result["cv_r2"] = linear_cv_scores.mean()

# Ridge Regression with alpha tuning
alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_search = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

ridge_search.fit(X_train, y_train)

best_ridge_pipeline = ridge_search.best_estimator_

ridge_result = evaluate_spend_model(
    "Ridge",
    best_ridge_pipeline,
    X_test,
    y_test
)

ridge_result["best_alpha"] = ridge_search.best_params_["model__alpha"]
ridge_result["cv_r2"] = ridge_search.best_score_

# Lasso Regression with alpha tuning
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_search = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid={"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

lasso_search.fit(X_train, y_train)

best_lasso_pipeline = lasso_search.best_estimator_

lasso_result = evaluate_spend_model(
    "Lasso",
    best_lasso_pipeline,
    X_test,
    y_test
)

lasso_result["best_alpha"] = lasso_search.best_params_["model__alpha"]
lasso_result["cv_r2"] = lasso_search.best_score_

# Combine and display results
spend_results = pd.DataFrame([
    linear_result,
    ridge_result,
    lasso_result
])

print("\nSPEND MODEL COMPARISON")
print(spend_results.round(4).to_string(index=False))

spend_results.to_csv(
    OUTPUT_DIR / "spend_model_comparison.csv",
    index=False
)

print("\nBest Ridge alpha:", ridge_search.best_params_["model__alpha"])
print("Best Ridge CV R2:", round(ridge_search.best_score_, 4))

print("\nBest Lasso alpha:", lasso_search.best_params_["model__alpha"])
print("Best Lasso CV R2:", round(lasso_search.best_score_, 4))

print("\nSaved correlation_matrix.csv")
print("Saved spend_model_comparison.csv")



# ================================================================
# TASK 3(C): LASSO FEATURE SELECTION
# ================================================================

print("\n" + "=" * 65)
print("TASK 3(C): LASSO FEATURE SELECTION")
print("=" * 65)

lasso_model = best_lasso_pipeline.named_steps["model"]

lasso_coefficients = pd.DataFrame({
    "feature": spend_features,
    "coefficient": lasso_model.coef_
})

print("\nLASSO COEFFICIENTS")
print(lasso_coefficients.to_string(index=False))

zero_coefficient_features = lasso_coefficients.loc[
    lasso_coefficients["coefficient"] == 0,
    "feature"
].tolist()

print("\nFeatures with exactly zero coefficients:")
print(zero_coefficient_features)

print("Number of zero coefficients:", len(zero_coefficient_features))

# ================================================================
# TASK 3(D): COEFFICIENT STABILITY EXPERIMENT
# ================================================================

print("\n" + "=" * 65)
print("TASK 3(D): COEFFICIENT STABILITY EXPERIMENT")
print("=" * 65)

linear_coefficients = []
ridge_coefficients = []

target_feature = "hours_watched_per_week"

for random_state in range(5):

    # Take a different random 80% sample of training rows
    X_subsample = X_train.sample(
        frac=0.8,
        random_state=random_state
    )

    y_subsample = y_train.loc[X_subsample.index]

    # Linear Regression
    stability_linear = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    stability_linear.fit(X_subsample, y_subsample)

    linear_coefficient = stability_linear.named_steps["model"].coef_[
        spend_features.index(target_feature)
    ]

    linear_coefficients.append(linear_coefficient)

    # Ridge Regression with alpha = 30
    stability_ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    stability_ridge.fit(X_subsample, y_subsample)

    ridge_coefficient = stability_ridge.named_steps["model"].coef_[
        spend_features.index(target_feature)
    ]

    ridge_coefficients.append(ridge_coefficient)

    print(f"\nSample random_state = {random_state}")
    print(f"Linear Regression coefficient: {linear_coefficient:.4f}")
    print(f"Ridge coefficient: {ridge_coefficient:.4f}")

# Population standard deviation (ddof=0)
linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\n" + "-" * 55)
print("COEFFICIENT STABILITY SUMMARY")
print("-" * 55)

print(
    "Linear Regression coefficient standard deviation:",
    round(linear_std, 4)
)

print(
    "Ridge coefficient standard deviation:",
    round(ridge_std, 4)
)

print("\nLower standard deviation means more stable coefficients.")


# ================================================================
# TASK 4: REVENUE AT RISK
# ================================================================

print("\n" + "=" * 65)
print("TASK 4: REVENUE AT RISK")
print("=" * 65)

# Load Part B test predictions
test_scores = pd.read_csv(OUTPUT_DIR / "test_scores.csv")

print("\nPart B test subscribers:", len(test_scores))

# Get subscriber features and segment names
subscriber_details = subscribers[
    ["subscriber_id"] + spend_features + ["segment_name"]
].copy()

# Merge Part B predictions with subscriber details
test_subscribers = test_scores.merge(
    subscriber_details,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

print("Merged test subscribers:", len(test_subscribers))

# Verify that all required prediction features are available
missing_features = test_subscribers[spend_features].isnull().sum()

print("\nMissing prediction features:")
print(missing_features)

if missing_features.sum() > 0:
    raise ValueError(
        "Missing values found in prediction features. "
        "Resolve them before predicting revenue at risk."
    )

# Predict next-cycle recharge using the best Ridge model
test_subscribers["predicted_next_recharge_inr"] = (
    best_ridge_pipeline.predict(test_subscribers[spend_features])
)

# Calculate revenue at risk
test_subscribers["revenue_at_risk_inr"] = (
    test_subscribers["churn_probability"]
    * test_subscribers["predicted_next_recharge_inr"]
)

# Select the 15 subscribers with the highest revenue at risk
retention_priority = (
    test_subscribers
    .sort_values("revenue_at_risk_inr", ascending=False)
    .head(15)
    [[
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]]
    .copy()
)

# Save the final required output
retention_priority.to_csv(
    OUTPUT_DIR / "retention_priority.csv",
    index=False
)

print("\nTOP 15 CUSTOMERS BY REVENUE AT RISK")
print(retention_priority.round(2).to_string(index=False))

total_revenue_at_risk = retention_priority[
    "revenue_at_risk_inr"
].sum()

actual_churners = int(
    retention_priority["churned"].sum()
)

print("\n" + "-" * 55)
print("REVENUE AT RISK SUMMARY")
print("-" * 55)

print("Total revenue at risk (Top 15): INR",
      round(total_revenue_at_risk, 2))

print("Actually churned customers in Top 15:", actual_churners)

print("Total customers in priority list:", len(retention_priority))

print("\nSaved successfully:")
print(OUTPUT_DIR / "retention_priority.csv")

if len(retention_priority) != 15:
    raise ValueError("Expected exactly 15 priority subscribers.")

if actual_churners < 9:
    print("\nWARNING: Fewer than 9 of the top 15 actually churned.")
else:
    print("\nAcceptance criterion PASSED: At least 9 of 15 churned.")

