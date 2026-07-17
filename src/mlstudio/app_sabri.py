"""app_sabri.py - student performance classification.

This project classifies students as Pass or Needs Improvement
using a Decision Tree Classifier.

Author: Sabri Hamdaoui
Date: 2026-07

Technical Modification:
    - Converted the regression example into a classification project.
    - Created a pass_status target from the original score column.
    - Students with a score of 70 or higher are classified as Pass.
    - Trained and evaluated a Decision Tree Classifier.
    - Added classification metrics and visualizations.
    - Saved the generated charts in the outputs folder.

Data Source:
- data/raw/hours_scores_sabri.csv

Terminal command:
uv run python -m mlstudio.app_sabri
"""

# === Section 1a. Imports ===

import logging
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# === Section 1b. Configure Logger ===

logging.basicConfig(level=logging.DEBUG)
LOG: logging.Logger = logging.getLogger("ML")

# === Section 1c. Global Constants and Configuration ===

DATASET_NAME: Final[str] = "hours_scores_sabri"
SOURCE_SCORE_COL: Final[str] = "score"
TARGET_COL: Final[str] = "pass_status"

PASS_THRESHOLD: Final[int] = 70
TEST_SIZE: Final[float] = 0.30
RANDOM_STATE: Final[int] = 42
MAX_TREE_DEPTH: Final[int] = 3

FEATURE_COLS: Final[list[str]] = [
    "hours_studied",
    "practice_quizzes",
    "attendance_pct",
    "sleep_hours",
    "prior_score",
]

OUTPUT_DIR: Final[Path] = Path("outputs")

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 120)


# === Section 2. Load the Data ===


def load_data() -> pd.DataFrame:
    """Load the student dataset from the data/raw folder."""
    csv_path = Path("data") / "raw" / f"{DATASET_NAME}.csv"

    LOG.info(f"Loading dataset: {csv_path}")

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset was not found: {csv_path}")

    df = pd.read_csv(csv_path)

    LOG.info(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    LOG.debug(f"\n{df.head()}")

    return df


# === Section 3. Inspect Data Shape and Structure ===


def inspect_basic(df: pd.DataFrame) -> None:
    """Inspect the dataset structure."""
    LOG.info("Column names")
    LOG.debug(f"{list(df.columns)}")

    LOG.info("DataFrame information")
    df.info()

    LOG.info(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")


# === Section 4. Check Data Quality ===


def check_quality(df: pd.DataFrame) -> None:
    """Check required columns, missing values, and duplicate rows."""
    required_cols = FEATURE_COLS + [SOURCE_SCORE_COL]

    missing_cols = [column for column in required_cols if column not in df.columns]

    if missing_cols:
        raise ValueError(f"Required columns are missing: {missing_cols}")

    LOG.info("Missing values by column")
    LOG.debug(f"\n{df[required_cols].isna().sum()}")

    duplicate_count = int(df.duplicated().sum())
    LOG.info(f"Duplicate row count: {duplicate_count}")


# === Section 5. Create the Classification Target ===


def make_clean_view(df: pd.DataFrame) -> pd.DataFrame:
    """Create a clean view and derive the classification target."""
    LOG.info("Creating clean classification view")

    selected_cols = FEATURE_COLS + [SOURCE_SCORE_COL]

    df_clean = df[selected_cols].dropna().copy()

    df_clean[TARGET_COL] = df_clean[SOURCE_SCORE_COL].apply(
        lambda score: "Pass" if score >= PASS_THRESHOLD else "Needs Improvement"
    )

    modeling_cols = FEATURE_COLS + [TARGET_COL]
    df_model = df_clean[modeling_cols].copy()

    class_counts = df_model[TARGET_COL].value_counts()

    LOG.info(f"Created target '{TARGET_COL}' using threshold {PASS_THRESHOLD}")
    LOG.info(f"Clean view: {df_model.shape[0]} rows, {df_model.shape[1]} columns")
    LOG.info(f"Class counts:\n{class_counts}")

    if df_model[TARGET_COL].nunique() < 2:
        raise ValueError(
            "The target contains only one class. "
            "Change PASS_THRESHOLD so both classes are represented."
        )

    return df_model


# === Section 6. Train and Evaluate the Classifier ===


def train_model(
    df_model: pd.DataFrame,
) -> tuple[DecisionTreeClassifier, pd.Series, pd.Series]:
    """Train and evaluate a Decision Tree Classifier."""
    LOG.info("Training DecisionTreeClassifier model")

    x = df_model[FEATURE_COLS]
    y = df_model[TARGET_COL]

    class_counts = y.value_counts()

    stratify_target = y if int(class_counts.min()) >= 2 else None

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_target,
    )

    model = DecisionTreeClassifier(
        max_depth=MAX_TREE_DEPTH,
        random_state=RANDOM_STATE,
    )

    model.fit(x_train, y_train)

    y_pred = pd.Series(
        model.predict(x_test),
        index=y_test.index,
        name="predicted_class",
    )

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0,
    )

    LOG.info(f"Training rows: {len(x_train)}")
    LOG.info(f"Testing rows: {len(x_test)}")
    LOG.info(f"Decision tree max depth: {MAX_TREE_DEPTH}")
    LOG.info(f"Accuracy: {accuracy:.3f}")
    LOG.info(f"Classification report:\n{report}")

    prediction_table = pd.DataFrame(
        {
            "actual": y_test,
            "predicted": y_pred,
        }
    )

    LOG.info(f"Test predictions:\n{prediction_table}")

    return model, y_test, y_pred


# === Section 7. Predict One New Student ===


def predict_example(model: DecisionTreeClassifier) -> None:
    """Predict the classification of one new student."""
    LOG.info("Predicting one new student")

    new_student = pd.DataFrame(
        [
            {
                "hours_studied": 6.5,
                "practice_quizzes": 4,
                "attendance_pct": 92,
                "sleep_hours": 7.0,
                "prior_score": 72,
            }
        ]
    )

    predicted_class = str(model.predict(new_student)[0])

    class_probabilities = model.predict_proba(new_student)[0]

    probability_table = {
        class_name: round(float(probability), 3)
        for class_name, probability in zip(
            model.classes_,
            class_probabilities,
            strict=True,
        )
    }

    LOG.info(f"New student:\n{new_student}")
    LOG.info(f"Predicted class: {predicted_class}")
    LOG.info(f"Class probabilities: {probability_table}")


# === Section 8. Create and Save Visualizations ===


def make_plots(
    df_model: pd.DataFrame,
    model: DecisionTreeClassifier,
    y_test: pd.Series,
    y_pred: pd.Series,
) -> None:
    """Create and save classification charts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Class distribution chart

    LOG.info("Creating class distribution chart")

    class_counts = df_model[TARGET_COL].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(8, 5))

    class_counts.plot(
        kind="bar",
        ax=ax,
    )

    ax.set_title("Student Classification Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Students")
    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()

    class_chart_path = OUTPUT_DIR / "class_distribution_sabri.png"

    fig.savefig(str(class_chart_path), dpi=150)

    LOG.info(f"Saved chart: {class_chart_path}")

    # Confusion matrix

    LOG.info("Creating confusion matrix")

    fig, ax = plt.subplots(figsize=(7, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=list(model.classes_),
        ax=ax,
    )

    ax.set_title("Decision Tree Confusion Matrix")

    fig.tight_layout()

    confusion_path = OUTPUT_DIR / "confusion_matrix_sabri.png"

    fig.savefig(str(confusion_path), dpi=150)

    LOG.info(f"Saved chart: {confusion_path}")

    # Decision tree chart

    LOG.info("Creating decision tree visualization")

    fig, ax = plt.subplots(figsize=(16, 8))

    plot_tree(
        model,
        feature_names=FEATURE_COLS,
        class_names=[str(value) for value in model.classes_],
        filled=True,
        rounded=True,
        ax=ax,
    )

    ax.set_title("Student Pass Classification Decision Tree")

    fig.tight_layout()

    tree_path = OUTPUT_DIR / "decision_tree_sabri.png"

    fig.savefig(str(tree_path), dpi=150)

    LOG.info(f"Saved chart: {tree_path}")


# === Section 9. Summary ===


def summarize(
    df: pd.DataFrame,
    df_model: pd.DataFrame,
) -> None:
    """Log a summary of the classification workflow."""
    LOG.info("========================")
    LOG.info("SUMMARY")
    LOG.info("========================")

    LOG.info(f"Dataset: {DATASET_NAME}")
    LOG.info(f"Original rows: {df.shape[0]}")
    LOG.info(f"Modeling rows: {df_model.shape[0]}")
    LOG.info(f"Features: {FEATURE_COLS}")
    LOG.info(f"Original numeric outcome: {SOURCE_SCORE_COL}")
    LOG.info(f"Classification target: {TARGET_COL}")
    LOG.info(f"Pass threshold: {PASS_THRESHOLD}")
    LOG.info(f"Class counts:\n{df_model[TARGET_COL].value_counts()}")
    LOG.info(f"Charts saved in: {OUTPUT_DIR}")


# === Main Function ===


def main() -> None:
    """Run the student classification workflow."""

    LOG.info("========================")
    LOG.info("START main()")
    LOG.info("========================")

    LOG.info("Load dataset..............")
    df = load_data()

    LOG.info("Inspect dataset...........")
    inspect_basic(df)

    LOG.info("Check data quality........")
    check_quality(df)

    LOG.info("Create classification target")
    df_model = make_clean_view(df)

    LOG.info("Train classifier..........")
    model, y_test, y_pred = train_model(df_model)

    LOG.info("Predict one student.......")
    predict_example(model)

    LOG.info("Create charts.............")
    make_plots(
        df_model,
        model,
        y_test,
        y_pred,
    )

    LOG.info("Summarize workflow........")
    summarize(df, df_model)

    LOG.info("Displaying charts. Close the chart windows to continue.")

    plt.show()

    LOG.info("Workflow complete")
    LOG.info("========================")
    LOG.info("Executed successfully!")
    LOG.info("========================")


if __name__ == "__main__":
    main()
