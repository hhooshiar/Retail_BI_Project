"""
This module contains three independent machine-learning workflows:

1. Regression:
   Estimate order revenue from order quantity, country, and order date.

2. Churn classification:
   Build customer-month snapshots using information available on each
   snapshot date, then label whether the customer places any order in the
   following 180 days.

3. Customer clustering:
   Segment customers using K-Means, log-transforming skewed positive
   variables before standardization.

"""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    TimeSeriesSplit,
    cross_validate,
    GroupShuffleSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.cluster import KMeans

import extract_data


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE = 0.20
CHURN_HORIZON_DAYS = 180
MIN_CLASSIFICATION_ROWS = 30

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "machine_learning"
ML_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")


# ---------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------

def save_figure(fig, filename):
    """Save a figure to the machine-learning output directory."""
    output_path = ML_OUTPUT_DIR / filename
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Chart saved: {output_path}")


def load_sales_data():
    """Load and validate the order-level sales dataset."""
    df = extract_data.extract_sales_data()

    required_columns = {
        "orderid",
        "customerid",
        "orderdate",
        "country",
        "totalquantity",
        "orderrevenue",
        "orderprofit",
    }
    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Sales dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    df = df.copy()
    df["orderdate"] = pd.to_datetime(df["orderdate"], errors="coerce")

    numeric_columns = [
        "totalquantity",
        "orderrevenue",
        "orderprofit",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(
        subset=[
            "orderid",
            "customerid",
            "orderdate",
            "country",
            "totalquantity",
            "orderrevenue",
        ]
    )

    if df.empty:
        raise ValueError("No valid sales records are available for ML.")

    return df.sort_values("orderdate").reset_index(drop=True)


def build_preprocessor(numerical_features, categorical_features=None):
    """Create preprocessing that is fitted only inside each model pipeline."""
    categorical_features = categorical_features or []

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    transformers = [
        ("num", numerical_pipeline, numerical_features),
    ]

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        drop="first",
                    ),
                ),
            ]
        )
        transformers.append(
            ("cat", categorical_pipeline, categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# ---------------------------------------------------------------------
# 1. Regression: order revenue estimation
# ---------------------------------------------------------------------

def prepare_regression_data(df):
    """
    Prepare an order-level estimation dataset.

    Features are information assumed to be available for an order:
    quantity, country, calendar year, and calendar month.
    """
    data = df[
        [
            "orderdate",
            "totalquantity",
            "country",
            "orderrevenue",
        ]
    ].copy()

    data["year"] = data["orderdate"].dt.year
    data["month"] = data["orderdate"].dt.month

    data = data.dropna(
        subset=[
            "totalquantity",
            "country",
            "year",
            "month",
            "orderrevenue",
        ]
    ).sort_values("orderdate")

    feature_columns = [
        "totalquantity",
        "country",
        "year",
        "month",
    ]

    X = data[feature_columns]
    y = data["orderrevenue"]

    if len(data) < 30:
        raise ValueError(
            "At least 30 valid orders are recommended for the "
            "regression workflow."
        )

    split_index = int(len(data) * (1 - TEST_SIZE))
    if split_index < 10 or len(data) - split_index < 5:
        raise ValueError("Not enough records for a chronological train/test split.")

    X_train = X.iloc[:split_index].copy()
    X_test = X.iloc[split_index:].copy()
    y_train = y.iloc[:split_index].copy()
    y_test = y.iloc[split_index:].copy()

    print("\nREGRESSION DATA")
    print("-" * 60)
    print(f"Total observations: {len(data)}")
    print(f"Training observations: {len(X_train)}")
    print(f"Testing observations: {len(X_test)}")
    print(
        f"Training date range: {data['orderdate'].iloc[0].date()} "
        f"to {data['orderdate'].iloc[split_index - 1].date()}"
    )
    print(
        f"Testing date range: {data['orderdate'].iloc[split_index].date()} "
        f"to {data['orderdate'].iloc[-1].date()}"
    )

    return X_train, X_test, y_train, y_test


def evaluate_regression_model(model, X_test, y_test, model_name):
    """Return standard regression metrics for a fitted model."""
    predictions = model.predict(X_test)

    metrics = {
        "Model": model_name,
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions),
    }
    return metrics, predictions


def plot_regression_results(y_test, predictions, residuals):
    """Create actual-vs-predicted and residual diagnostic plots."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(y_test, predictions, alpha=0.75)
    lower = min(float(y_test.min()), float(np.min(predictions)))
    upper = max(float(y_test.max()), float(np.max(predictions)))
    axes[0].plot([lower, upper], [lower, upper], linestyle="--")
    axes[0].set_title("Actual vs Predicted Order Revenue")
    axes[0].set_xlabel("Actual Revenue")
    axes[0].set_ylabel("Predicted Revenue")

    axes[1].scatter(predictions, residuals, alpha=0.75)
    axes[1].axhline(0, linestyle="--")
    axes[1].set_title("Residuals vs Predicted Revenue")
    axes[1].set_xlabel("Predicted Revenue")
    axes[1].set_ylabel("Residual")

    save_figure(fig, "regression_diagnostics.png")


def run_regression(df):
    """Train, compare, tune, and evaluate order revenue models."""
    print("\n" + "=" * 70)
    print("1. REGRESSION - ORDER REVENUE ESTIMATION")
    print("=" * 70)

    X_train, X_test, y_train, y_test = prepare_regression_data(df)

    numerical_features = [
        "totalquantity",
        "year",
        "month",
    ]
    categorical_features = ["country"]

    preprocessor = build_preprocessor(
        numerical_features,
        categorical_features,
    )

    models = {
        "Linear Regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", LinearRegression()),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    DecisionTreeRegressor(
                        max_depth=4,
                        min_samples_split=10,
                        min_samples_leaf=5,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=8,
                        min_samples_split=5,
                        min_samples_leaf=2,
                        max_features=0.8,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    # Chronological cross-validation: each validation fold follows its
    # training fold in time. Preprocessing remains inside each pipeline.
    n_splits = min(5, max(2, len(X_train) // 20))
    time_cv = TimeSeriesSplit(n_splits=n_splits)

    cv_rows = []
    for model_name, model in models.items():
        scores = cross_validate(
            estimator=model,
            X=X_train,
            y=y_train,
            cv=time_cv,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            n_jobs=-1,
            return_train_score=False,
        )

        cv_rows.append(
            {
                "Model": model_name,
                "CV_MAE_Mean": -scores["test_mae"].mean(),
                "CV_MAE_Std": scores["test_mae"].std(),
                "CV_RMSE_Mean": -scores["test_rmse"].mean(),
                "CV_RMSE_Std": scores["test_rmse"].std(),
                "CV_R2_Mean": scores["test_r2"].mean(),
            }
        )

    cv_comparison = pd.DataFrame(cv_rows).sort_values("CV_RMSE_Mean")

    # Fit baseline model configurations and evaluate on the untouched
    # chronological holdout.
    holdout_rows = []
    fitted_models = {}
    predictions_by_model = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        metrics, predictions = evaluate_regression_model(
            model,
            X_test,
            y_test,
            model_name,
        )
        holdout_rows.append(metrics)
        fitted_models[model_name] = model
        predictions_by_model[model_name] = predictions

    holdout_comparison = pd.DataFrame(holdout_rows).sort_values("RMSE")

    # Hyperparameter tuning is performed only on the training period.
    rf_pipeline = models["Random Forest"]
    parameter_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [4, 8, None],
        "model__min_samples_leaf": [2, 4],
        "model__min_samples_split": [5, 10],
    }

    grid_search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=parameter_grid,
        scoring="neg_root_mean_squared_error",
        cv=time_cv,
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    grid_search.fit(X_train, y_train)

    best_rf_model = grid_search.best_estimator_
    best_metrics, best_predictions = evaluate_regression_model(
        best_rf_model,
        X_test,
        y_test,
        "Tuned Random Forest",
    )

    tuned_comparison = pd.concat(
        [
            holdout_comparison,
            pd.DataFrame([best_metrics]),
        ],
        ignore_index=True,
    ).sort_values("RMSE")

    residuals = y_test.to_numpy() - best_predictions
    plot_regression_results(y_test, best_predictions, residuals)

    # Permutation importance is computed on the holdout data. It measures
    # the effect of shuffling each original input column on model error.
    permutation = permutation_importance(
        best_rf_model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "Importance_Mean": permutation.importances_mean,
            "Importance_Std": permutation.importances_std,
        }
    ).sort_values("Importance_Mean", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=importance_df,
        x="Importance_Mean",
        y="Feature",
        ax=ax,
    )
    ax.set_title("Permutation Feature Importance - Tuned Random Forest")
    ax.set_xlabel("Decrease in model score when feature is shuffled")
    ax.set_ylabel("Feature")
    save_figure(fig, "regression_permutation_importance.png")

    prediction_results = pd.DataFrame(
        {
            "Actual_Revenue": y_test,
            "Predicted_Revenue": best_predictions,
        },
        index=y_test.index,
    )
    prediction_results["Error"] = (
        prediction_results["Actual_Revenue"]
        - prediction_results["Predicted_Revenue"]
    )
    prediction_results["Absolute_Error"] = (
        prediction_results["Error"].abs()
    )

    print("\nCross-validation comparison:")
    print(cv_comparison.round(3).to_string(index=False))

    print("\nChronological holdout comparison:")
    print(tuned_comparison.round(3).to_string(index=False))

    print("\nBest Random Forest parameters:")
    print(grid_search.best_params_)

    print("\nPermutation feature importance:")
    print(importance_df.round(4).to_string(index=False))

    return {
        "cv_comparison": cv_comparison,
        "holdout_comparison": tuned_comparison,
        "best_model": best_rf_model,
        "best_parameters": grid_search.best_params_,
        "predictions": prediction_results,
        "feature_importance": importance_df,
    }


# ---------------------------------------------------------------------
# 2. Classification: forward-looking customer churn
# ---------------------------------------------------------------------

def create_customer_snapshots(
    df,
    horizon_days=CHURN_HORIZON_DAYS,
):
    """
    Create monthly customer snapshots.

    Features use only transactions on or before the snapshot date.
    Churn=1 means the customer makes no purchase in the following
    `horizon_days`; churn=0 means at least one purchase occurs.

    Snapshots are only created when the complete future outcome window
    is observable in the available dataset.
    """
    data = df.dropna(
        subset=["customerid", "orderdate", "orderrevenue"]
    ).copy()

    first_date = data["orderdate"].min()
    last_date = data["orderdate"].max()
    last_eligible_snapshot = last_date - pd.Timedelta(days=horizon_days)

    snapshot_dates = pd.date_range(
        start=first_date.to_period("M").to_timestamp("M"),
        end=last_eligible_snapshot,
        freq="ME",
    )

    snapshot_rows = []

    for snapshot_date in snapshot_dates:
        historical = data[data["orderdate"] <= snapshot_date]
        future_end = snapshot_date + pd.Timedelta(days=horizon_days)

        future = data[
            (data["orderdate"] > snapshot_date)
            & (data["orderdate"] <= future_end)
        ]

        if historical.empty:
            continue

        customer_features = historical.groupby("customerid").agg(
            number_of_orders=("orderid", "nunique"),
            total_revenue=("orderrevenue", "sum"),
            total_profit=("orderprofit", "sum"),
            average_order_value=("orderrevenue", "mean"),
            first_order_date=("orderdate", "min"),
            last_order_date=("orderdate", "max"),
        )

        customer_features["days_since_last_order"] = (
            snapshot_date - customer_features["last_order_date"]
        ).dt.days

        customer_features["customer_lifetime_days"] = (
            customer_features["last_order_date"]
            - customer_features["first_order_date"]
        ).dt.days

        future_customer_ids = set(future["customerid"].unique())

        customer_features["churn"] = (
            ~customer_features.index.isin(future_customer_ids)
        ).astype(int)

        customer_features["snapshot_date"] = snapshot_date
        customer_features["snapshot_year"] = snapshot_date.year
        customer_features["snapshot_month"] = snapshot_date.month

        snapshot_rows.append(customer_features.reset_index())

    if not snapshot_rows:
        raise ValueError(
            "Not enough date history to create customer snapshots with "
            f"a complete {horizon_days}-day outcome window."
        )

    snapshots = pd.concat(snapshot_rows, ignore_index=True)

    feature_columns = [
        "number_of_orders",
        "total_revenue",
        "total_profit",
        "average_order_value",
        "days_since_last_order",
        "customer_lifetime_days",
        "snapshot_year",
        "snapshot_month",
    ]

    snapshots = snapshots.dropna(
        subset=feature_columns + ["churn", "customerid", "snapshot_date"]
    )

    return snapshots, feature_columns


def split_churn_data(snapshots, feature_columns):
    """
    Prefer a purged chronological holdout.

    Training snapshots are retained only when their complete label
    horizon ends on or before the first test snapshot. If that split
    cannot support both classes, fall back to a customer-group holdout
    so that the same customer never appears in both partitions.
    """
    unique_dates = sorted(snapshots["snapshot_date"].unique())

    if len(unique_dates) >= 5:
        split_position = int(len(unique_dates) * (1 - TEST_SIZE))
        split_position = min(max(split_position, 1), len(unique_dates) - 1)
        test_start = pd.Timestamp(unique_dates[split_position])

        train_mask = (
            snapshots["snapshot_date"]
            + pd.Timedelta(days=CHURN_HORIZON_DAYS)
            <= test_start
        )
        test_mask = snapshots["snapshot_date"] >= test_start

        train_data = snapshots.loc[train_mask]
        test_data = snapshots.loc[test_mask]

        temporal_is_valid = (
            len(train_data) >= MIN_CLASSIFICATION_ROWS
            and len(test_data) >= 10
            and train_data["churn"].nunique() == 2
            and test_data["churn"].nunique() == 2
        )

        if temporal_is_valid:
            print(
                "Classification split: purged chronological holdout "
                f"(test starts {test_start.date()})."
            )
            return (
                train_data[feature_columns],
                test_data[feature_columns],
                train_data["churn"],
                test_data["churn"],
                "Purged chronological holdout",
            )

    # Fallback: hold out entire customers, never individual snapshot rows.
    splitter = GroupShuffleSplit(
        n_splits=30,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    X = snapshots[feature_columns]
    y = snapshots["churn"]
    groups = snapshots["customerid"]

    for train_indices, test_indices in splitter.split(X, y, groups):
        y_train = y.iloc[train_indices]
        y_test = y.iloc[test_indices]

        if (
            y_train.nunique() == 2
            and y_test.nunique() == 2
            and len(train_indices) >= MIN_CLASSIFICATION_ROWS
        ):
            print(
                "Classification split: customer-group holdout. "
                "This fallback tests generalization to customers not "
                "seen during training; it is not a strict future-period test."
            )
            return (
                X.iloc[train_indices],
                X.iloc[test_indices],
                y_train,
                y_test,
                "Customer-group holdout (fallback)",
            )

    raise ValueError(
        "Could not create a reliable churn train/test split with both "
        "classes in each partition. More customer history or a different "
        "churn definition is required."
    )


def run_classification(df):
    """Train and evaluate forward-looking churn classification models."""
    print("\n" + "=" * 70)
    print("2. CLASSIFICATION - FORWARD-LOOKING CUSTOMER CHURN")
    print("=" * 70)

    snapshots, feature_columns = create_customer_snapshots(df)

    print(f"Customer snapshot rows: {len(snapshots)}")
    print(f"Unique customers: {snapshots['customerid'].nunique()}")
    print(
        f"Snapshot dates: {snapshots['snapshot_date'].min().date()} "
        f"to {snapshots['snapshot_date'].max().date()}"
    )
    print("\nOverall churn label distribution:")
    print(
        snapshots["churn"]
        .value_counts()
        .rename(index={0: "Not churned", 1: "Churned"})
        .to_string()
    )

    X_train, X_test, y_train, y_test, split_method = split_churn_data(
        snapshots,
        feature_columns,
    )

    preprocessor = build_preprocessor(feature_columns)

    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=6,
                        min_samples_split=5,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    comparison_rows = []
    fitted_models = {}
    probabilities = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        positive_probabilities = model.predict_proba(X_test)[:, 1]

        metrics = {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1": f1_score(y_test, predictions, zero_division=0),
            "ROC_AUC": (
                roc_auc_score(y_test, positive_probabilities)
                if y_test.nunique() == 2
                else np.nan
            ),
        }

        comparison_rows.append(metrics)
        fitted_models[model_name] = model
        probabilities[model_name] = positive_probabilities

        print(f"\n{model_name} classification report:")
        print(
            classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                target_names=["Not churned", "Churned"],
                zero_division=0,
            )
        )

    comparison = pd.DataFrame(comparison_rows).sort_values(
        "ROC_AUC",
        ascending=False,
    )

    # Select the best model by holdout ROC-AUC for reporting. The holdout
    # is not used to tune the classification threshold.
    best_model_name = comparison.iloc[0]["Model"]
    best_model = fitted_models[best_model_name]
    best_probabilities = probabilities[best_model_name]
    best_predictions = (best_probabilities >= 0.50).astype(int)

    cm = confusion_matrix(
        y_test,
        best_predictions,
        labels=[0, 1],
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not churned", "Churned"],
        yticklabels=["Not churned", "Churned"],
        ax=axes[0],
    )
    axes[0].set_title(f"Confusion Matrix - {best_model_name}")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    fpr, tpr, _ = roc_curve(y_test, best_probabilities)
    auc_value = roc_auc_score(y_test, best_probabilities)
    axes[1].plot(fpr, tpr, label=f"AUC = {auc_value:.3f}")
    axes[1].plot([0, 1], [0, 1], linestyle="--")
    axes[1].set_title(f"ROC Curve - {best_model_name}")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend()

    save_figure(fig, "churn_model_evaluation.png")

    test_results = X_test.copy()
    test_results["Actual_Churn"] = y_test
    test_results["Predicted_Churn"] = best_predictions
    test_results["Churn_Probability"] = best_probabilities

    print("\nClassification model comparison:")
    print(comparison.round(3).to_string(index=False))
    print(f"\nSelected reporting model: {best_model_name}")
    print(f"Split method: {split_method}")
    print("Classification threshold: 0.50 (default; not tuned on test data)")

    return {
        "snapshots": snapshots,
        "model_comparison": comparison,
        "best_model": best_model,
        "best_model_name": best_model_name,
        "test_results": test_results,
        "split_method": split_method,
    }


# ---------------------------------------------------------------------
# 3. Clustering: customer segmentation
# ---------------------------------------------------------------------

def prepare_clustering_data(df):
    """Create one customer-level record using all available sales history."""
    snapshot_date = df["orderdate"].max() + pd.Timedelta(days=1)

    customer_data = df.groupby("customerid").agg(
        number_of_orders=("orderid", "nunique"),
        total_revenue=("orderrevenue", "sum"),
        total_profit=("orderprofit", "sum"),
        average_order_value=("orderrevenue", "mean"),
        last_order_date=("orderdate", "max"),
    )

    customer_data["days_since_last_order"] = (
        snapshot_date - customer_data["last_order_date"]
    ).dt.days

    feature_columns = [
        "number_of_orders",
        "total_revenue",
        "total_profit",
        "average_order_value",
        "days_since_last_order",
    ]

    customer_data = customer_data.replace(
        [np.inf, -np.inf], np.nan
    ).dropna(subset=feature_columns)

    if len(customer_data) < 10:
        raise ValueError(
            "At least 10 customers are recommended for clustering."
        )

    return customer_data, feature_columns


def run_clustering(df):
    """Select K using silhouette score, fit K-Means, and profile clusters."""
    print("\n" + "=" * 70)
    print("3. CLUSTERING - CUSTOMER SEGMENTATION")
    print("=" * 70)

    customer_data, feature_columns = prepare_clustering_data(df)

    # Signed log transformation reduces skew while preserving the sign
    # of variables such as profit if a customer has a net loss.
    X = customer_data[feature_columns]
    X_log = np.sign(X) * np.log1p(np.abs(X))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)

    max_k = min(10, len(customer_data) - 1)
    candidate_k = range(2, max_k + 1)

    evaluation_rows = []
    for k in candidate_k:
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20,
        )
        labels = model.fit_predict(X_scaled)

        evaluation_rows.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette_score": silhouette_score(
                    X_scaled,
                    labels,
                ),
            }
        )

    cluster_evaluation = pd.DataFrame(evaluation_rows)
    best_k = int(
        cluster_evaluation.loc[
            cluster_evaluation["silhouette_score"].idxmax(),
            "k",
        ]
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(
        cluster_evaluation["k"],
        cluster_evaluation["inertia"],
        marker="o",
    )
    axes[0].set_title("K-Means Elbow Curve")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Inertia")
    axes[0].set_xticks(cluster_evaluation["k"])

    axes[1].plot(
        cluster_evaluation["k"],
        cluster_evaluation["silhouette_score"],
        marker="o",
    )
    axes[1].set_title("Silhouette Score by K")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(cluster_evaluation["k"])

    save_figure(fig, "clustering_k_selection.png")

    final_model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=20,
    )

    customer_data = customer_data.copy()
    customer_data["cluster"] = final_model.fit_predict(X_scaled)

    cluster_profile = customer_data.groupby("cluster").agg(
        number_of_customers=("cluster", "size"),
        average_orders=("number_of_orders", "mean"),
        average_revenue=("total_revenue", "mean"),
        average_profit=("total_profit", "mean"),
        average_order_value=("average_order_value", "mean"),
        average_recency=("days_since_last_order", "mean"),
    ).round(2)

    cluster_profile["customer_share_pct"] = (
        cluster_profile["number_of_customers"]
        / cluster_profile["number_of_customers"].sum()
        * 100
    ).round(2)

    # PCA is used only to visualize the already-created clusters.
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    pca_data = pd.DataFrame(
        {
            "PC1": X_pca[:, 0],
            "PC2": X_pca[:, 1],
            "cluster": customer_data["cluster"].to_numpy(),
        }
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=pca_data,
        x="PC1",
        y="PC2",
        hue="cluster",
        palette="Set2",
        s=75,
        ax=ax,
    )
    ax.set_title(f"Customer Clusters - PCA Projection (K={best_k})")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    save_figure(fig, "customer_clusters_pca.png")

    silhouette_value = silhouette_score(
        X_scaled,
        customer_data["cluster"],
    )

    print("\nCluster selection results:")
    print(cluster_evaluation.round(4).to_string(index=False))
    print(f"\nSelected number of clusters: {best_k}")
    print(f"Final silhouette score: {silhouette_value:.4f}")
    print("\nCustomer cluster profile:")
    print(cluster_profile.to_string())

    return {
        "customer_clusters": customer_data,
        "cluster_profile": cluster_profile,
        "cluster_evaluation": cluster_evaluation,
        "best_k": best_k,
        "silhouette_score": silhouette_value,
        "pca_data": pca_data,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_,
    }


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    """Run all machine-learning workflows and return their outputs."""
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module="sklearn",
    )

    df_sales = load_sales_data()

    print("\nMachine Learning - Retail BI Project")
    print(f"Sales records: {len(df_sales)}")
    print(f"Customers: {df_sales['customerid'].nunique()}")
    print(
        f"Date range: {df_sales['orderdate'].min().date()} "
        f"to {df_sales['orderdate'].max().date()}"
    )
    print(f"Output directory: {ML_OUTPUT_DIR}")

    results = {
        "df_sales": df_sales,
        "regression": run_regression(df_sales),
        "classification": run_classification(df_sales),
        "clustering": run_clustering(df_sales),
    }

    print("\n" + "=" * 70)
    print("MACHINE LEARNING WORKFLOWS COMPLETED")
    print("=" * 70)
    print(f"Charts and outputs saved in: {ML_OUTPUT_DIR}")

    return results


if __name__ == "__main__":
    ml_results = main()
