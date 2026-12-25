"""Data preprocessing and exploratory data analysis (EDA) pipeline.

Loads the unmodified UCI Student Performance Mathematics dataset (student-mat.csv),
constructs a binary Pass/Fail target from G3, excludes G1/G2/G3 from input features
to prevent data leakage, builds a reproducible preprocessing pipeline for numerical
and categorical features, generates EDA figures, and saves processed datasets.

Usage:
    python -m src.data_preprocessing
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for reliable script execution.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Project paths & reproducible configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "student-mat.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

CSV_DELIMITER = ";"
LEAKAGE_COLUMNS: tuple[str, ...] = ("G1", "G2", "G3")
TARGET_COLUMN = "target"
TARGET_LABEL_COLUMN = "performance"
PASS_THRESHOLD = 10
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Consistent color palette for report figures
COLOR_FAIL = "#D64545"
COLOR_PASS = "#2E8B57"
COLOR_NEUTRAL = "#3B6FB6"
COLOR_MUTED = "#6C757D"


def compute_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file without modifying it."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw semicolon-delimited student dataset and validate key columns."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")

    df = pd.read_csv(path, sep=CSV_DELIMITER)

    missing_required = [col for col in LEAKAGE_COLUMNS if col not in df.columns]
    if missing_required:
        raise ValueError(
            f"Expected columns missing from dataset: {missing_required}. "
            f"Check that the file uses '{CSV_DELIMITER}' as delimiter."
        )
    return df


def create_binary_target(df: pd.DataFrame, threshold: int = PASS_THRESHOLD) -> pd.Series:
    """Create binary target: 1 = Pass (G3 >= threshold), 0 = Fail (G3 < threshold)."""
    return (df["G3"] >= threshold).astype(int).rename(TARGET_COLUMN)


def split_features_and_target(
    df: pd.DataFrame, threshold: int = PASS_THRESHOLD
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input features (excluding G1, G2, G3) and binary Pass/Fail target."""
    y = create_binary_target(df, threshold=threshold)
    X = df.drop(columns=list(LEAKAGE_COLUMNS)).copy()

    # Guardrail against accidental target/grade leakage
    leaked = [col for col in LEAKAGE_COLUMNS if col in X.columns]
    if leaked:
        raise RuntimeError(f"Data leakage detected! Found columns in features: {leaked}")

    return X, y


def identify_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify numerical and categorical feature names in deterministic order.

    Includes pandas 'string' dtype alongside 'object' and 'category' so the helper
    behaves consistently across both pandas 2.x and pandas 3.x.
    """
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    uncovered = set(X.columns) - set(numeric_features) - set(categorical_features)
    if uncovered:
        raise ValueError(f"Unhandled feature dtypes for columns: {sorted(uncovered)}")

    return numeric_features, categorical_features


def build_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    """Build a reproducible scikit-learn preprocessing pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def compute_class_distribution(y: pd.Series) -> dict[str, dict[str, int | float]]:
    """Compute counts and percentages for Fail (0) and Pass (1)."""
    total = len(y)
    counts = y.value_counts().to_dict()
    fail_count = int(counts.get(0, 0))
    pass_count = int(counts.get(1, 0))
    return {
        "Fail (0)": {
            "count": fail_count,
            "percentage": round((fail_count / total) * 100, 2) if total else 0.0,
        },
        "Pass (1)": {
            "count": pass_count,
            "percentage": round((pass_count / total) * 100, 2) if total else 0.0,
        },
    }


def _configure_plot_style() -> None:
    """Apply clean, consistent matplotlib styling for report figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )


def generate_eda_figures(
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    numeric_features: list[str],
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save exploratory data analysis charts to figures_dir."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()
    saved_paths: list[Path] = []

    # 1. Original G3 Final Grade Distribution with Pass/Fail threshold
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bins = np.arange(-0.5, 21.5, 1.0)
    fail_grades = df.loc[y == 0, "G3"]
    pass_grades = df.loc[y == 1, "G3"]
    ax.hist(fail_grades, bins=bins, color=COLOR_FAIL, alpha=0.85, edgecolor="white", label=f"Fail (G3 < {PASS_THRESHOLD}, n={len(fail_grades)})")
    ax.hist(pass_grades, bins=bins, color=COLOR_PASS, alpha=0.85, edgecolor="white", label=f"Pass (G3 >= {PASS_THRESHOLD}, n={len(pass_grades)})")
    ax.axvline(PASS_THRESHOLD - 0.5, color="#222222", linestyle="--", linewidth=1.6, label=f"Pass threshold (G3 = {PASS_THRESHOLD})")
    ax.set_xticks(range(0, 21))
    ax.set_xlabel("Final Grade (G3, 0–20 scale)")
    ax.set_ylabel("Number of Students")
    ax.set_title("Distribution of Final Mathematics Grades (G3)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD")
    fig.tight_layout()
    out = figures_dir / "g3_grade_distribution.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    saved_paths.append(out)

    # 2. Binary Target Class Distribution
    dist = compute_class_distribution(y)
    labels = ["Fail (G3 < 10)", "Pass (G3 >= 10)"]
    counts = [dist["Fail (0)"]["count"], dist["Pass (1)"]["count"]]
    pcts = [dist["Fail (0)"]["percentage"], dist["Pass (1)"]["percentage"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    bars = ax.bar(labels, counts, color=[COLOR_FAIL, COLOR_PASS], width=0.55, edgecolor="white")
    for bar, count, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_ylabel("Number of Students")
    ax.set_title("Target Class Distribution (Pass vs Fail)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    out = figures_dir / "target_class_distribution.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    saved_paths.append(out)

    # 3. Pass Rate by Past Failures and Weekly Study Time
    analysis_df = X.copy()
    analysis_df[TARGET_COLUMN] = y
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)

    study_labels = {1: "<2 hrs", 2: "2–5 hrs", 3: "5–10 hrs", 4: ">10 hrs"}
    panel_specs = [
        ("failures", "Past Class Failures", {0: "0", 1: "1", 2: "2", 3: "3"}),
        ("studytime", "Weekly Study Time", study_labels),
    ]
    for ax, (col, xlabel, label_map) in zip(axes, panel_specs):
        grouped = analysis_df.groupby(col)[TARGET_COLUMN].agg(["mean", "count"]).sort_index()
        x_pos = np.arange(len(grouped))
        rates = grouped["mean"] * 100
        bar_colors = plt.cm.viridis(np.linspace(0.3, 0.78, len(grouped)))
        bars = ax.bar(x_pos, rates, color=bar_colors, width=0.6, edgecolor="white")
        for bar, rate, n in zip(bars, rates, grouped["count"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2,
                f"{rate:.1f}%\n(n={n})",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels([label_map.get(v, str(v)) for v in grouped.index])
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 112)
        ax.set_title(f"Pass Rate by {xlabel}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Pass Rate (%)")
    fig.suptitle("Academic Indicators vs Pass Rate", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = figures_dir / "pass_rate_by_failures_and_studytime.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(out)

    # 4. Absences Distribution by Pass/Fail
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    fail_abs = analysis_df.loc[analysis_df[TARGET_COLUMN] == 0, "absences"]
    pass_abs = analysis_df.loc[analysis_df[TARGET_COLUMN] == 1, "absences"]
    bp = ax.boxplot(
        [fail_abs, pass_abs],
        tick_labels=["Fail (G3 < 10)", "Pass (G3 >= 10)"],
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#222222", "markersize": 6},
        medianprops={"color": "#111111", "linewidth": 1.6},
    )
    for patch, color in zip(bp["boxes"], [COLOR_FAIL, COLOR_PASS]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.text(1, fail_abs.max() + 2, f"Mean: {fail_abs.mean():.1f}\nMed: {fail_abs.median():.1f}", ha="center", fontsize=8.5, color="#333333")
    ax.text(2, pass_abs.max() + 2, f"Mean: {pass_abs.mean():.1f}\nMed: {pass_abs.median():.1f}", ha="center", fontsize=8.5, color="#333333")
    ax.set_ylabel("Number of School Absences")
    ax.set_title("School Absences Distribution by Performance")
    ax.set_ylim(-2, max(fail_abs.max(), pass_abs.max()) + 14)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    out = figures_dir / "absences_by_performance.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    saved_paths.append(out)

    # 5. Pass Rate Across Key Categorical Features
    key_cats = [
        ("higher", "Wants Higher Education"),
        ("schoolsup", "Extra School Support"),
        ("internet", "Home Internet Access"),
        ("paid", "Extra Paid Classes"),
        ("school", "School"),
        ("sex", "Sex"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.2), sharey=True)
    for ax, (col, title) in zip(axes.flat, key_cats):
        grouped = analysis_df.groupby(col)[TARGET_COLUMN].agg(["mean", "count"]).sort_index()
        x_pos = np.arange(len(grouped))
        rates = grouped["mean"] * 100
        bars = ax.bar(x_pos, rates, color=COLOR_NEUTRAL, alpha=0.88, width=0.55, edgecolor="white")
        for bar, rate, n in zip(bars, rates, grouped["count"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2,
                f"{rate:.1f}%\n(n={n})",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(v) for v in grouped.index])
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 112)
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("Pass Rate (%)")
    axes[1, 0].set_ylabel("Pass Rate (%)")
    fig.suptitle("Pass Rate by Selected Student Attributes", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = figures_dir / "categorical_pass_rates.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(out)

    # 6. Correlation of Numerical Features with Binary Target (Pass = 1)
    corrs = analysis_df[numeric_features].corrwith(analysis_df[TARGET_COLUMN]).sort_values()
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    bar_colors = [COLOR_FAIL if v < 0 else COLOR_PASS for v in corrs.values]
    bars = ax.barh(corrs.index, corrs.values, color=bar_colors, edgecolor="white", alpha=0.88)
    ax.axvline(0, color="#222222", linewidth=1.0)
    for bar, val in zip(bars, corrs.values):
        offset = 0.008 if val >= 0 else -0.008
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, fontsize=8.5)
    pad = max(abs(corrs.min()), abs(corrs.max())) * 1.25
    ax.set_xlim(-pad, pad)
    ax.set_xlabel("Pearson Correlation with Target (Pass = 1, Fail = 0)")
    ax.set_title("Numerical Feature Correlations with Pass/Fail (G1, G2, G3 Excluded)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    out = figures_dir / "numerical_correlation_with_target.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    saved_paths.append(out)

    # 7. Numerical Feature Correlation Heatmap (Input Features + Target)
    corr_cols = numeric_features + [TARGET_COLUMN]
    corr_matrix = analysis_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10.2, 8.6))
    im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(corr_cols)))
    ax.set_yticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(corr_cols, fontsize=9)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            val = corr_matrix.iat[i, j]
            text_color = "white" if abs(val) >= 0.55 else "#111111"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color=text_color)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Pearson Correlation")
    ax.set_title("Correlation Matrix — Numerical Features & Target (No G1/G2/G3)", pad=14)
    ax.grid(False)
    fig.tight_layout()
    out = figures_dir / "numerical_correlation_heatmap.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    saved_paths.append(out)

    return saved_paths


def run_pipeline(
    raw_path: Path = RAW_DATA_PATH,
    processed_dir: Path = PROCESSED_DIR,
    figures_dir: Path = FIGURES_DIR,
    threshold: int = PASS_THRESHOLD,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save_figures: bool = True,
) -> dict[str, Any]:
    """Run the full reproducible preprocessing and EDA pipeline (no model training)."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load unmodified raw dataset
    df_raw = load_raw_data(raw_path)
    raw_sha256 = compute_sha256(raw_path)

    # 2. Construct binary target and exclude G1, G2, G3 from features
    X, y = split_features_and_target(df_raw, threshold=threshold)
    numeric_features, categorical_features = identify_feature_types(X)

    # 3. Reproducible stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # 4. Fit preprocessing ONLY on training data to prevent leakage
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    X_train_array = preprocessor.fit_transform(X_train)
    X_test_array = preprocessor.transform(X_test)
    feature_names_out = preprocessor.get_feature_names_out().tolist()

    X_train_processed = pd.DataFrame(
        X_train_array, columns=feature_names_out, index=X_train.index
    )
    X_test_processed = pd.DataFrame(
        X_test_array, columns=feature_names_out, index=X_test.index
    )

    # 5. Save processed datasets and reusable preprocessor
    cleaned_df = X.copy()
    cleaned_df[TARGET_COLUMN] = y
    cleaned_df[TARGET_LABEL_COLUMN] = np.where(y == 1, "Pass", "Fail")

    cleaned_path = processed_dir / "student_mat_cleaned.csv"
    x_train_raw_path = processed_dir / "X_train_raw.csv"
    x_test_raw_path = processed_dir / "X_test_raw.csv"
    x_train_proc_path = processed_dir / "X_train_processed.csv"
    x_test_proc_path = processed_dir / "X_test_processed.csv"
    y_train_path = processed_dir / "y_train.csv"
    y_test_path = processed_dir / "y_test.csv"
    preprocessor_path = processed_dir / "preprocessor.joblib"
    metadata_path = processed_dir / "preprocessing_metadata.json"

    cleaned_df.to_csv(cleaned_path, index=False)
    X_train.to_csv(x_train_raw_path, index=False)
    X_test.to_csv(x_test_raw_path, index=False)
    X_train_processed.to_csv(x_train_proc_path, index=False)
    X_test_processed.to_csv(x_test_proc_path, index=False)
    y_train.to_frame(name=TARGET_COLUMN).to_csv(y_train_path, index=False)
    y_test.to_frame(name=TARGET_COLUMN).to_csv(y_test_path, index=False)
    joblib.dump(preprocessor, preprocessor_path)

    # 6. Generate EDA figures
    figure_paths: list[Path] = []
    if save_figures:
        figure_paths = generate_eda_figures(
            df_raw, X, y, numeric_features, figures_dir=figures_dir
        )

    # 7. Save metadata JSON for full reproducibility
    metadata: dict[str, Any] = {
        "raw_data_path": str(raw_path.relative_to(PROJECT_ROOT)),
        "raw_data_sha256": raw_sha256,
        "csv_delimiter": CSV_DELIMITER,
        "raw_shape": list(df_raw.shape),
        "missing_values_raw": int(df_raw.isna().sum().sum()),
        "duplicate_rows_raw": int(df_raw.duplicated().sum()),
        "excluded_leakage_columns": list(LEAKAGE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "target_definition": f"Pass (1) if G3 >= {threshold} else Fail (0)",
        "pass_threshold": threshold,
        "test_size": test_size,
        "random_state": random_state,
        "stratified_split": True,
        "input_feature_count": X.shape[1],
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "processed_feature_count": len(feature_names_out),
        "processed_feature_names": feature_names_out,
        "split_shapes": {
            "X_train_raw": list(X_train.shape),
            "X_test_raw": list(X_test.shape),
            "X_train_processed": list(X_train_processed.shape),
            "X_test_processed": list(X_test_processed.shape),
            "y_train": [len(y_train)],
            "y_test": [len(y_test)],
        },
        "class_distribution": {
            "overall": compute_class_distribution(y),
            "train": compute_class_distribution(y_train),
            "test": compute_class_distribution(y_test),
        },
        "saved_artifacts": [
            str(p.relative_to(PROJECT_ROOT))
            for p in [
                cleaned_path,
                x_train_raw_path,
                x_test_raw_path,
                x_train_proc_path,
                x_test_proc_path,
                y_train_path,
                y_test_path,
                preprocessor_path,
                metadata_path,
            ]
        ],
        "saved_figures": [
            str(p.relative_to(PROJECT_ROOT)) for p in figure_paths
        ],
    }

    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    """Execute the preprocessing and EDA pipeline and print a summary."""
    summary = run_pipeline()

    print("=== Preprocessing & EDA Summary ===")
    print(f"Raw dataset shape       : {tuple(summary['raw_shape'])}")
    print(f"Raw missing / duplicates: {summary['missing_values_raw']} / {summary['duplicate_rows_raw']}")
    print(f"Excluded leakage columns: {summary['excluded_leakage_columns']}")
    print(f"Target definition       : {summary['target_definition']}")
    print(
        f"Input features          : {summary['input_feature_count']} "
        f"({len(summary['numeric_features'])} numeric, "
        f"{len(summary['categorical_features'])} categorical)"
    )
    print(f"Processed feature count : {summary['processed_feature_count']}")
    print(
        f"Train / Test split      : {summary['split_shapes']['X_train_processed'][0]} / "
        f"{summary['split_shapes']['X_test_processed'][0]} "
        f"(test_size={summary['test_size']}, random_state={summary['random_state']}, stratified=True)"
    )
    print("\nClass distribution:")
    for split_name, dist in summary["class_distribution"].items():
        fail = dist["Fail (0)"]
        passed = dist["Pass (1)"]
        print(
            f"  {split_name:8s}: Pass={passed['count']:3d} ({passed['percentage']:5.2f}%) | "
            f"Fail={fail['count']:3d} ({fail['percentage']:5.2f}%)"
        )
    print(f"\nSaved {len(summary['saved_artifacts'])} processed artifacts to data/processed/")
    print(f"Saved {len(summary['saved_figures'])} EDA figures to reports/figures/")


if __name__ == "__main__":
    main()
