
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data/ml"

OUTPUT_DIR = BASE_DIR / "outputs/ml/eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "provisional_label"

sns.set_theme(style="whitegrid")

plt.rcParams["figure.dpi"] = 120


# ==========================================================
# 2. LOAD TRAINING DATA
# ==========================================================

# EDA for model development uses training data only.
# Keep the test dataset untouched.

df = pd.read_csv(
    DATA_DIR / "train_dataset.csv"
)

X = pd.read_csv(
    DATA_DIR / "X_train.csv"
)

df["date"] = pd.to_datetime(
    df["date"],
    errors="raise"
)

FEATURES = X.columns.tolist()

print("Training dataset:", df.shape)
print("Selected features:", len(FEATURES))

if df[TARGET].nunique() != 2:
    raise ValueError(
        "Training data must contain both classes."
    )

df["class_name"] = df[TARGET].map({

    0: "Assumed non-flood",

    1: "Flood"

})

COLORS = {

    "Assumed non-flood": "#3498db",

    "Flood": "#e74c3c"

}


# ==========================================================
# 3. CLASS DISTRIBUTION
# ==========================================================

counts = df["class_name"].value_counts()

fig, ax = plt.subplots(figsize=(8, 6))

bars = ax.bar(

    counts.index,

    counts.values,

    color=[COLORS[c] for c in counts.index]

)

ax.bar_label(bars)

ax.set_yscale("log")

ax.set_title("Training Class Distribution")

ax.set_ylabel("Number of observations (log scale)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_class_distribution.png",
    dpi=300
)

plt.close()


# ==========================================================
# 4. RAINFALL DISTRIBUTION
# ==========================================================

fig, ax = plt.subplots(figsize=(10, 6))

sns.histplot(

    data=df,

    x="forecast_rainfall_daily_mm",

    hue="class_name",

    palette=COLORS,

    bins=40,

    stat="density",

    common_norm=False,

    element="step",

    ax=ax

)

ax.set_title(
    "Previous-Day Rainfall Distribution"
)

ax.set_xlabel("Rainfall (mm)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_rainfall_distribution.png",
    dpi=300
)

plt.close()


# ==========================================================
# 5. SOIL MOISTURE DISTRIBUTION
# ==========================================================

fig, ax = plt.subplots(figsize=(10, 6))

sns.histplot(

    data=df,

    x="forecast_soil_moisture_daily",

    hue="class_name",

    palette=COLORS,

    bins=30,

    stat="density",

    common_norm=False,

    element="step",

    ax=ax

)

ax.set_title(
    "Previous-Day Soil Moisture Distribution"
)

ax.set_xlabel("Volumetric soil moisture (m³/m³)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_soil_moisture_distribution.png",
    dpi=300
)

plt.close()


# ==========================================================
# 6. FEATURE BOXPLOTS
# ==========================================================

fig, axes = plt.subplots(
    4,
    2,
    figsize=(15, 18)
)

axes = axes.flatten()

for i, feature in enumerate(FEATURES):

    sns.boxplot(

        data=df,

        x="class_name",

        y=feature,

        hue="class_name",

        palette=COLORS,

        legend=False,

        ax=axes[i]

    )

    axes[i].set_title(
        feature.replace("forecast_", "")
    )

    axes[i].set_xlabel("")

    axes[i].set_ylabel("Value")

    # Show individual positive observations.
    positives = df[df[TARGET].eq(1)]

    sns.stripplot(

        data=positives,

        x="class_name",

        y=feature,

        order=["Assumed non-flood", "Flood"],

        color="black",

        size=6,

        ax=axes[i]

    )

for j in range(len(FEATURES), len(axes)):
    axes[j].set_visible(False)

fig.suptitle(
    "Hydrometeorological Feature Comparison",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "04_feature_boxplots.png",
    dpi=300
)

plt.close()


# ==========================================================
# 7. RAINFALL VS SOIL MOISTURE
# ==========================================================

fig, ax = plt.subplots(figsize=(10, 7))

negative = df[df[TARGET].eq(0)]
positive = df[df[TARGET].eq(1)]

ax.scatter(

    negative["forecast_rainfall_sum_3d"],

    negative["forecast_soil_moisture_daily"],

    color="#3498db",

    alpha=0.25,

    s=20,

    label="Assumed non-flood"

)

ax.scatter(

    positive["forecast_rainfall_sum_3d"],

    positive["forecast_soil_moisture_daily"],

    color="#e74c3c",

    edgecolor="black",

    marker="X",

    s=150,

    label="Flood"

)

ax.set_xlabel("Antecedent 3-day rainfall (mm)")

ax.set_ylabel("Soil moisture (m³/m³)")

ax.set_title(
    "Rainfall and Soil Moisture Interaction"
)

ax.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "05_rainfall_soil_interaction.png",
    dpi=300
)

plt.close()


# ==========================================================
# 8. FEATURE CORRELATION
# ==========================================================

correlation = df[FEATURES].corr(
    method="spearman"
)

fig, ax = plt.subplots(figsize=(12, 10))

sns.heatmap(

    correlation,

    annot=True,

    fmt=".2f",

    cmap="coolwarm",

    center=0,

    vmin=-1,

    vmax=1,

    square=True,

    ax=ax

)

ax.set_title(
    "Training Feature Correlation"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "06_feature_correlation.png",
    dpi=300
)

plt.close()


# ==========================================================
# 9. MISSING VALUE ANALYSIS
# ==========================================================

missing = (

    df[FEATURES]
    .isna()
    .mean()
    .mul(100)
    .sort_values()

)

fig, ax = plt.subplots(figsize=(11, 7))

missing.plot.barh(

    color="#f39c12",

    ax=ax

)

ax.set_xlabel("Missing observations (%)")

ax.set_title(
    "Training Feature Missing Values"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "07_missing_values.png",
    dpi=300
)

plt.close()


# ==========================================================
# 10. FLOOD EVENT FEATURE AUDIT
# ==========================================================

positive_events = df.loc[

    df[TARGET].eq(1),

    ["date", "episode_id"] + FEATURES

]

positive_events.to_csv(

    OUTPUT_DIR / "training_flood_event_audit.csv",

    index=False

)

print("\nTraining flood events:")

print(
    positive_events.to_string(index=False)
)


# ==========================================================
# 11. DESCRIPTIVE STATISTICS
# ==========================================================

statistics = df.groupby(

    "class_name"

)[FEATURES].agg([

    "count",

    "mean",

    "median",

    "std",

    "min",

    "max"

])

statistics.to_csv(

    OUTPUT_DIR / "class_feature_statistics.csv"

)


# ==========================================================
# 12. MONTHLY EVENT DISTRIBUTION
# ==========================================================

positive = positive.copy()

positive["month"] = positive["date"].dt.month

monthly_counts = (

    positive.groupby("month")
    .size()
    .reindex(range(1, 13), fill_value=0)

)

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(

    monthly_counts.index,

    monthly_counts.values,

    color="#e74c3c"

)

ax.set_xticks(range(1, 13))

ax.set_xticklabels([

    "Jan", "Feb", "Mar", "Apr",

    "May", "Jun", "Jul", "Aug",

    "Sep", "Oct", "Nov", "Dec"

])

ax.set_ylabel("Flood observations")

ax.set_title(
    "Monthly Distribution of Training Flood Events"
)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "08_monthly_flood_distribution.png",

    dpi=300

)

plt.close()


# ==========================================================
# 13. FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 60)

print("EXPLORATORY DATA ANALYSIS COMPLETED")

print("=" * 60)

print("\nClass distribution:")

print(counts)

print("\nMissing feature percentages:")

print(missing)

print("\nOutput directory:", OUTPUT_DIR)

print("\nAll EDA plots saved successfully.")
