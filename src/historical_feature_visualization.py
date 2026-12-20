
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data/ml"

OUTPUT_DIR = BASE_DIR / "outputs/ml"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

correlation = pd.read_csv(

    DATA_DIR / "feature_correlation.csv",

    index_col=0

)

labels = [

    name.replace("forecast_", "")

    for name in correlation.columns

]

fig, ax = plt.subplots(
    figsize=(12, 10)
)

image = ax.imshow(

    correlation.values,

    cmap="coolwarm",

    vmin=-1,

    vmax=1

)

ax.set_xticks(range(len(labels)))

ax.set_yticks(range(len(labels)))

ax.set_xticklabels(
    labels,
    rotation=45,
    ha="right"
)

ax.set_yticklabels(labels)

for i in range(len(labels)):

    for j in range(len(labels)):

        value = correlation.iloc[i, j]

        ax.text(

            j,

            i,

            f"{value:.2f}",

            ha="center",

            va="center",

            fontsize=9

        )

fig.colorbar(image, ax=ax)

ax.set_title(
    "Chamoli Training Feature Correlation"
)

plt.tight_layout()

plt.savefig(

    OUTPUT_DIR / "feature_correlation.png",

    dpi=300,

    bbox_inches="tight"

)

plt.show()
