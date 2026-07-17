"""app_diabetes_sabri.py - diabetes risk classification project.

This project uses health and lifestyle indicators to classify whether
a survey participant has diabetes.

Author: Sabri Hamdaoui
Date: 2026-07

Project workflow:
    - Load and validate the diabetes dataset.
    - Remove duplicate records.
    - Split the data into training, validation, and testing sets.
    - compare multiple Decision Tree depths.
    - Select the best depth using validation F1-score.
    - Evaluate the final classifier.
    - Save predictions, metrics, and visualizations.

Important:
    This project is for educational data analysis only.
    It is not a medical diagnosis tool.

Data source:
    data/raw/diabetes.csv

Run command:
    uv run python -m mlstudio.app_diabetes_sabri
"""

# === Section 1. Imports ===

import logging
from pathlib import Path
from typing import Final

from datafun_toolkit.logger import get_logger, log_header
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# === Section 2. Logger Configuration ===

LOG: logging.Logger = get_logger("ML", level="DEBUG")
log_header(LOG, "ML")

# === Section 3. Project Configuration ===

DATA_PATH: Final[Path] = Path("data/raw/diabetes.csv")
OUTPUT_DIR: Final[Path] = Path("outputs")
CHART_DIR: Final[Path] = Path("docs/images")

TARGET_COL: Final[str] = "Diabetes_binary"

FEATURE_COLS: Final[list[str]] = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

CLASS_NAMES: Final[list[str]] = [
    "No Diabetes",
    "Diabetes",
]

TEST_SIZE: Final[float] = 0.20
VALIDATION_SIZE: Final[float] = 0.20
RANDOM_STATE: Final[int] = 42
MIN_SAMPLES_LEAF: Final[int] = 50
DEPTH_CANDIDATES: Final[list[int]] = list(range(2, 13))

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 140)


# === Section 4. Load the Dataset ===


def load_data() -> pd.DataFrame:
    """Load the diabetes dataset."""
    LOG.info(f"Loading dataset: {DATA_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    LOG.info(f"Loaded rows: {df.shape[0]}")
    LOG.info(f"Loaded columns: {df.shape[1]}")
    LOG.debug(f"First records:\n{df.head()}")

    return df


# === Section 5. Validate and Clean the Dataset ===


def validate_data(df: pd.DataFrame) -> None:
    """Validate required columns and target values."""
    required_cols = FEATURE_COLS + [TARGET_COL]

    missing_cols = [column for column in required_cols if column not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    target_values = set(df[TARGET_COL].dropna().unique())

    if not target_values.issubset({0.0, 1.0}):
        raise ValueError(f"Unexpected target values found: {sorted(target_values)}")

    LOG.info("Dataset validation completed successfully")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove missing and duplicate records."""
    LOG.info("Cleaning dataset")

    original_rows = len(df)
    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    LOG.info(f"Missing values before cleaning: {missing_count}")
    LOG.info(f"Duplicate rows before cleaning: {duplicate_count}")

    df_clean = df[FEATURE_COLS + [TARGET_COL]].dropna().drop_duplicates().copy()

    df_clean[TARGET_COL] = df_clean[TARGET_COL].astype(int)

    removed_rows = original_rows - len(df_clean)

    LOG.info(f"Rows removed during cleaning: {removed_rows}")
    LOG.info(f"Clean rows: {len(df_clean)}")
    LOG.info(
        f"Target distribution:\n{df_clean[TARGET_COL].value_counts().sort_index()}"
    )

    return df_clean


# === Section 6. Split the Dataset ===


def split_data(
    df_clean: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Split data into training, validation, and testing sets."""
    x = df_clean[FEATURE_COLS]
    y = df_clean[TARGET_COL]

    x_train_valid, x_test, y_train_valid, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    x_train, x_valid, y_train, y_valid = train_test_split(
        x_train_valid,
        y_train_valid,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train_valid,
    )

    LOG.info(f"Training rows: {len(x_train)}")
    LOG.info(f"Validation rows: {len(x_valid)}")
    LOG.info(f"Testing rows: {len(x_test)}")

    return x_train, x_valid, x_test, y_train, y_valid, y_test


# === Section 7. Select the Best Tree Depth ===


def select_best_depth(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> tuple[int, pd.DataFrame]:
    """Compare tree depths and select the best validation F1-score."""
    LOG.info("Comparing Decision Tree depths")

    results: list[dict[str, float | int]] = []

    for depth in DEPTH_CANDIDATES:
        model = DecisionTreeClassifier(
            max_depth=depth,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            random_state=RANDOM_STATE,
        )

        model.fit(x_train, y_train)
        y_valid_pred = model.predict(x_valid)

        accuracy = float(accuracy_score(y_valid, y_valid_pred))
        precision = float(
            precision_score(
                y_valid,
                y_valid_pred,
                zero_division=0,
            )
        )
        recall = float(
            recall_score(
                y_valid,
                y_valid_pred,
                zero_division=0,
            )
        )
        f1 = float(
            f1_score(
                y_valid,
                y_valid_pred,
                zero_division=0,
            )
        )

        results.append(
            {
                "max_depth": depth,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
            }
        )

        LOG.info(
            f"Depth {depth}: "
            f"accuracy={accuracy:.3f}, "
            f"precision={precision:.3f}, "
            f"recall={recall:.3f}, "
            f"f1={f1:.3f}"
        )

    results_df = pd.DataFrame(results)

    best_row = results_df.sort_values(
        by=["f1_score", "recall", "max_depth"],
        ascending=[False, False, True],
    ).iloc[0]

    best_depth = int(best_row["max_depth"])

    LOG.info(f"Selected best max_depth: {best_depth}")
    LOG.info(f"Best validation F1-score: {best_row['f1_score']:.3f}")

    return best_depth, results_df


# === Section 8. Train the Final Model ===


def train_final_model(
    x_train: pd.DataFrame,
    x_valid: pd.DataFrame,
    y_train: pd.Series,
    y_valid: pd.Series,
    best_depth: int,
) -> DecisionTreeClassifier:
    """Train the final model using training and validation data."""
    x_final_train = pd.concat(
        [x_train, x_valid],
        ignore_index=True,
    )
    y_final_train = pd.concat(
        [y_train, y_valid],
        ignore_index=True,
    )

    model = DecisionTreeClassifier(
        max_depth=best_depth,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
    )

    model.fit(x_final_train, y_final_train)

    LOG.info(
        f"Final model trained with max_depth={best_depth} "
        f"using {len(x_final_train)} rows"
    )

    return model


# === Section 9. Evaluate the Final Model ===


def evaluate_model(
    model: DecisionTreeClassifier,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.Series, pd.Series, dict[str, float]]:
    """Evaluate the final classifier on unseen test data."""
    y_pred = pd.Series(
        model.predict(x_test),
        index=y_test.index,
        name="predicted_class",
    )

    proba_arr = model.predict_proba(x_test)
    diabetes_probability = pd.Series(
        [float(p[1]) for p in proba_arr],
        index=y_test.index,
        name="diabetes_probability",
    )

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            y_pred,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_test,
            y_pred,
            zero_division=0,
        ),
    }

    LOG.info("========================")
    LOG.info("FINAL TEST RESULTS")
    LOG.info("========================")

    for metric_name, metric_value in metrics.items():
        LOG.info(f"{metric_name}: {metric_value:.3f}")

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0,
    )

    LOG.info(f"Classification report:\n{report}")

    return y_pred, diabetes_probability, metrics


# === Section 10. Save Prediction Results ===


def save_predictions(
    x_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: pd.Series,
    diabetes_probability: pd.Series,
) -> Path:
    """Save test predictions and probabilities to CSV."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prediction_df = x_test.copy()

    prediction_df["actual_class"] = y_test
    prediction_df["predicted_class"] = y_pred
    prediction_df["diabetes_probability"] = diabetes_probability
    prediction_df["prediction_correct"] = (
        prediction_df["actual_class"] == prediction_df["predicted_class"]
    )

    output_path = OUTPUT_DIR / "diabetes_predictions_sabri.csv"

    prediction_df.to_csv(
        output_path,
        index=True,
        index_label="original_row",
    )

    LOG.info(f"Saved predictions: {output_path}")

    return output_path


# === Section 11. Create Visualizations ===


def save_class_distribution(df_clean: pd.DataFrame) -> None:
    """Save the class distribution chart."""
    class_counts = df_clean[TARGET_COL].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(CLASS_NAMES, class_counts.to_numpy())

    ax.set_title("Diabetes Class Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Records")

    fig.tight_layout()

    output_path = CHART_DIR / "diabetes_class_distribution_sabri.png"

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    LOG.info(f"Saved chart: {output_path}")


def save_depth_comparison(results_df: pd.DataFrame) -> None:
    """Save the validation depth-comparison chart."""
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        results_df["max_depth"],
        results_df["f1_score"],
        marker="o",
        label="F1-score",
    )

    ax.plot(
        results_df["max_depth"],
        results_df["recall"],
        marker="o",
        label="Recall",
    )

    ax.set_title("Decision Tree Depth Comparison")
    ax.set_xlabel("Maximum Tree Depth")
    ax.set_ylabel("Validation Score")
    ax.set_xticks(DEPTH_CANDIDATES)
    ax.legend()

    fig.tight_layout()

    output_path = CHART_DIR / "diabetes_depth_comparison_sabri.png"

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    LOG.info(f"Saved chart: {output_path}")


def save_confusion_matrix(
    y_test: pd.Series,
    y_pred: pd.Series,
) -> None:
    """Save the test confusion matrix."""
    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=CLASS_NAMES,
        ax=ax,
    )

    ax.set_title("Diabetes Classification Confusion Matrix")

    fig.tight_layout()

    output_path = CHART_DIR / "diabetes_confusion_matrix_sabri.png"

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    LOG.info(f"Saved chart: {output_path}")


def save_feature_importance(
    model: DecisionTreeClassifier,
) -> None:
    """Save a chart of the ten most important features."""
    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "importance": model.feature_importances_,
        }
    ).sort_values(
        by="importance",
        ascending=False,
    )

    top_features = importance_df.head(10).sort_values(
        by="importance",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.barh(
        top_features["feature"].tolist(),
        top_features["importance"].to_numpy(),
    )

    ax.set_title("Top 10 Diabetes Classification Features")
    ax.set_xlabel("Decision Tree Feature Importance")
    ax.set_ylabel("Feature")

    fig.tight_layout()

    output_path = CHART_DIR / "diabetes_feature_importance_sabri.png"

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    importance_path = OUTPUT_DIR / "diabetes_feature_importance_sabri.csv"

    importance_df.to_csv(importance_path, index=False)

    LOG.info(f"Saved chart: {output_path}")
    LOG.info(f"Saved feature importance: {importance_path}")
    LOG.info(f"Top features:\n{importance_df.head(10)}")


def save_decision_tree(
    model: DecisionTreeClassifier,
) -> None:
    """Save a readable view of the first three tree levels."""
    fig, ax = plt.subplots(figsize=(20, 10))

    plot_tree(
        model,
        feature_names=FEATURE_COLS,
        class_names=CLASS_NAMES,
        max_depth=3,
        filled=True,
        rounded=True,
        fontsize=7,
        ax=ax,
    )

    ax.set_title("Diabetes Decision Tree (First Three Levels)")

    fig.tight_layout()

    output_path = CHART_DIR / "diabetes_decision_tree_sabri.png"

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    LOG.info(f"Saved chart: {output_path}")


def create_visualizations(
    df_clean: pd.DataFrame,
    results_df: pd.DataFrame,
    model: DecisionTreeClassifier,
    y_test: pd.Series,
    y_pred: pd.Series,
) -> None:
    """Create all project charts."""
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_class_distribution(df_clean)
    save_depth_comparison(results_df)
    save_confusion_matrix(y_test, y_pred)
    save_feature_importance(model)
    save_decision_tree(model)


# === Section 12. Predict One Example Record ===


def predict_example(
    model: DecisionTreeClassifier,
) -> None:
    """Predict one example survey record."""
    example_record = pd.DataFrame(
        [
            {
                "HighBP": 1.0,
                "HighChol": 1.0,
                "CholCheck": 1.0,
                "BMI": 32.0,
                "Smoker": 0.0,
                "Stroke": 0.0,
                "HeartDiseaseorAttack": 0.0,
                "PhysActivity": 0.0,
                "Fruits": 1.0,
                "Veggies": 1.0,
                "HvyAlcoholConsump": 0.0,
                "AnyHealthcare": 1.0,
                "NoDocbcCost": 0.0,
                "GenHlth": 3.0,
                "MentHlth": 2.0,
                "PhysHlth": 5.0,
                "DiffWalk": 0.0,
                "Sex": 1.0,
                "Age": 9.0,
                "Education": 5.0,
                "Income": 6.0,
            }
        ]
    )

    predicted_class = int(model.predict(example_record)[0])

    # index into rows then columns to satisfy type checkers
    diabetes_probability = float(model.predict_proba(example_record)[0][1])

    LOG.info("========================")
    LOG.info("EXAMPLE PREDICTION")
    LOG.info("========================")
    LOG.info(f"Predicted class: {CLASS_NAMES[predicted_class]}")
    LOG.info(f"Estimated diabetes probability: {diabetes_probability:.3f}")


# === Section 13. Project Summary ===


def summarize(
    df: pd.DataFrame,
    df_clean: pd.DataFrame,
    best_depth: int,
    metrics: dict[str, float],
) -> None:
    """Log the final project summary."""
    LOG.info("========================")
    LOG.info("PROJECT SUMMARY")
    LOG.info("========================")
    LOG.info(f"Original rows: {len(df)}")
    LOG.info(f"Clean rows: {len(df_clean)}")
    LOG.info(f"Feature count: {len(FEATURE_COLS)}")
    LOG.info(f"Selected tree depth: {best_depth}")
    LOG.info(f"Test accuracy: {metrics['accuracy']:.3f}")
    LOG.info(f"Test precision: {metrics['precision']:.3f}")
    LOG.info(f"Test recall: {metrics['recall']:.3f}")
    LOG.info(f"Test F1-score: {metrics['f1_score']:.3f}")
    LOG.info(f"Charts directory: {CHART_DIR}")
    LOG.info(f"Output directory: {OUTPUT_DIR}")


# === Section 14. Main Workflow ===


def main() -> None:
    """Run the complete diabetes classification project."""
    log_header(LOG, "DIABETES CLASSIFICATION")

    LOG.info("Load dataset")
    df = load_data()

    LOG.info("Validate dataset")
    validate_data(df)

    LOG.info("Clean dataset")
    df_clean = clean_data(df)

    LOG.info("Split dataset")
    (
        x_train,
        x_valid,
        x_test,
        y_train,
        y_valid,
        y_test,
    ) = split_data(df_clean)

    LOG.info("Select best Decision Tree depth")
    best_depth, results_df = select_best_depth(
        x_train,
        y_train,
        x_valid,
        y_valid,
    )

    LOG.info("Train final model")
    model = train_final_model(
        x_train,
        x_valid,
        y_train,
        y_valid,
        best_depth,
    )

    LOG.info("Evaluate final model")
    y_pred, diabetes_probability, metrics = evaluate_model(
        model,
        x_test,
        y_test,
    )

    LOG.info("Save predictions")
    save_predictions(
        x_test,
        y_test,
        y_pred,
        diabetes_probability,
    )

    LOG.info("Create visualizations")
    create_visualizations(
        df_clean,
        results_df,
        model,
        y_test,
        y_pred,
    )

    LOG.info("Predict example record")
    predict_example(model)

    summarize(
        df,
        df_clean,
        best_depth,
        metrics,
    )

    LOG.info("========================")
    LOG.info("Workflow completed successfully!")
    LOG.info("========================")


if __name__ == "__main__":
    main()
