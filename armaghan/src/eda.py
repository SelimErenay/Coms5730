from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import to_rgb

from armaghan.src.preprocess import load_raw_data, clean_data

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "armaghan" / "figures"
TARGET = "Heart Attack Risk (Binary)"

# Main colors requested
LIGHT_BLUE = "#8ECAE6"
MUSTARD_YELLOW = "#E9C46A"

# Extra soft colors for multi-level categorical variables
SOFT_TEAL = "#7FB7A3"
SOFT_SLATE = "#B8C4D6"

CLASS_COLORS = {
    0: LIGHT_BLUE,
    1: MUSTARD_YELLOW
}

LEVEL_PALETTE = [
    LIGHT_BLUE,
    MUSTARD_YELLOW,
    SOFT_TEAL,
    SOFT_SLATE
]


def apply_minimal_theme():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#D9D9D9",
        "axes.labelcolor": "#333333",
        "axes.titlecolor": "#1F1F1F",
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
        "axes.labelsize": 10,
        "xtick.color": "#4D4D4D",
        "ytick.color": "#4D4D4D",
        "grid.color": "#ECECEC",
        "grid.linestyle": "-",
        "grid.linewidth": 0.8,
        "font.size": 10,
        "legend.frameon": False
    })


def save_current_figure(filename: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def clean_axis_ygrid(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D9D9D9")
    ax.spines["bottom"].set_color("#D9D9D9")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)


def get_text_color(hex_color: str) -> str:
    r, g, b = to_rgb(hex_color)
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#1F1F1F" if luminance > 0.62 else "white"


def get_numeric_columns(df: pd.DataFrame):
    preferred = [
        "Age",
        "Cholesterol",
        "Heart rate",
        "Exercise Hours Per Week",
        "BMI",
        "Blood sugar",
        "Troponin",
        "CK-MB",
        "Stress Level",
        "Sleep Hours Per Day",
        "Income",
        "Systolic blood pressure",
        "Diastolic blood pressure",
        "Sedentary Hours Per Day",
        "Physical Activity Days Per Week",
    ]

    numeric_cols = []
    for col in preferred:
        if col in df.columns and col != TARGET:
            if pd.api.types.is_numeric_dtype(df[col]) and df[col].nunique() > 6:
                numeric_cols.append(col)

    return numeric_cols


def get_categorical_columns(df: pd.DataFrame):
    preferred = [
        "Diabetes",
        "Family History",
        "Smoking",
        "Obesity",
        "Alcohol Consumption",
        "Diet",
        "Previous Heart Problems",
        "Medication Use",
        "Gender"
    ]

    categorical_cols = []
    for col in preferred:
        if col in df.columns and col != TARGET:
            if df[col].nunique() <= 6:
                categorical_cols.append(col)

    return categorical_cols


def plot_numeric_distributions_grid(df: pd.DataFrame, numeric_cols):
    ncols = 3
    nrows = math.ceil(len(numeric_cols) / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 3.8 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, col in zip(axes, numeric_cols):
        class_0 = df[df[TARGET] == 0][col]
        class_1 = df[df[TARGET] == 1][col]

        bins = 30 if df[col].nunique() > 20 else min(df[col].nunique(), 20)

        ax.hist(
            class_0,
            bins=bins,
            density=True,
            alpha=0.65,
            color=LIGHT_BLUE,
            label="Class 0",
            edgecolor="white",
            linewidth=0.4
        )
        ax.hist(
            class_1,
            bins=bins,
            density=True,
            alpha=0.65,
            color=MUSTARD_YELLOW,
            label="Class 1",
            edgecolor="white",
            linewidth=0.4
        )

        ax.set_title(col, pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("Density")
        clean_axis_ygrid(ax)

    for ax in axes[len(numeric_cols):]:
        fig.delaxes(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.01)
    )
    fig.suptitle(
        "Numeric Feature Distributions by Target Class",
        y=1.03,
        fontsize=17,
        fontweight="semibold"
    )
    fig.tight_layout(pad=2.0)

    save_current_figure("numeric_distributions_grid.png")


def annotate_vertical_segments(ax, x_positions, bottoms, values, colors, max_total):
    for x, bottom, value, color in zip(x_positions, bottoms, values, colors):
        if value <= 0:
            continue

        # Only label if the segment is tall enough to read
        if value >= 0.05 * max_total:
            ax.text(
                x,
                bottom + value / 2,
                f"{int(value)}",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="semibold",
                color=get_text_color(color)
            )

def plot_categorical_feature_grid(df: pd.DataFrame, categorical_cols):
    ncols = 3
    nrows = 3

    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 4.4 * nrows))
    axes = np.array(axes).reshape(-1)

    # Global max so all panels share the same y-scale
    max_total = 0
    global_levels = set()

    for col in categorical_cols:
        count_table = pd.crosstab(df[TARGET], df[col], dropna=False)
        count_table = count_table.reindex(index=[0, 1], fill_value=0).sort_index(axis=1)
        max_total = max(max_total, count_table.sum(axis=1).max())
        global_levels.update(count_table.columns.tolist())

    global_levels = sorted(global_levels)

    legend_handles = []
    legend_labels = []

    for i, level in enumerate(global_levels):
        color = LEVEL_PALETTE[i % len(LEVEL_PALETTE)]
        legend_handles.append(Patch(facecolor=color, edgecolor="none"))
        legend_labels.append(str(level))

    for ax, col in zip(axes, categorical_cols):
        count_table = pd.crosstab(df[TARGET], df[col], dropna=False)
        count_table = count_table.reindex(index=[0, 1], fill_value=0).sort_index(axis=1)

        x = np.arange(len(count_table.index))
        bottom = np.zeros(len(count_table.index))

        levels = list(count_table.columns)

        for level in levels:
            values = count_table[level].values
            color = LEVEL_PALETTE[global_levels.index(level) % len(LEVEL_PALETTE)]

            ax.bar(
                x,
                values,
                bottom=bottom,
                color=color,
                width=0.62,
                edgecolor="white",
                linewidth=0.8
            )

            annotate_vertical_segments(
                ax=ax,
                x_positions=x,
                bottoms=bottom,
                values=values,
                colors=[color] * len(values),
                max_total=max_total
            )

            bottom += values

        ax.set_xticks(x)
        ax.set_xticklabels(["Class 0", "Class 1"])

        ax.set_title(col, pad=8)
        ax.set_ylabel("Count")
        ax.set_ylim(0, max_total * 1.08)
        clean_axis_ygrid(ax)

    for ax in axes[len(categorical_cols):]:
        fig.delaxes(ax)

    # Single clean legend at the top, no figure title
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        ncol=min(4, len(legend_labels)),
        bbox_to_anchor=(0.5, 0.985),
        title="Feature levels",
        handlelength=1.6,
        columnspacing=1.4
    )

    # Reserve just enough room for the legend
    fig.tight_layout(rect=[0, 0, 1, 0.95], pad=2.0)

    save_current_figure("categorical_target_grid_counts.png")

def main():
    apply_minimal_theme()

    raw_df = load_raw_data()
    cleaned_df = clean_data(raw_df)

    numeric_cols = get_numeric_columns(cleaned_df)
    categorical_cols = get_categorical_columns(cleaned_df)

    print("Raw shape:", raw_df.shape)
    print("Cleaned shape:", cleaned_df.shape)

    print("\nNumeric columns used:")
    print(numeric_cols)

    print("\nCategorical columns used:")
    print(categorical_cols)

    print("\nCreating EDA figures...")
    plot_numeric_distributions_grid(cleaned_df, numeric_cols)
    plot_categorical_feature_grid(cleaned_df, categorical_cols)

    print(f"Figures saved in: {FIG_DIR}")


if __name__ == "__main__":
    main()