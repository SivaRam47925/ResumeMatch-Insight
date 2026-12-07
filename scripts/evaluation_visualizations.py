
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from pathlib import Path

BASE = Path("results/evaluation")
OUTPUT = BASE / "plots"

OUTPUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

df = pd.read_csv(BASE / "evaluation_pairs.csv")

corr = pd.read_csv(
    BASE / "overall_correlations.csv"
)

ranking = pd.read_csv(
    BASE / "per_job_ranking_metrics.csv"
)

category = pd.read_csv(
    BASE / "category_evaluation.csv"
)

labels = [
    "weak_positive",
    "medium_positive",
    "strong_positive"
]


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


# ==========================================
# 1. Reference final score vs BGE similarity
# ==========================================

plt.figure(figsize=(9, 6))

sns.regplot(
    data=df,
    x="final_score",
    y="cosine_similarity",
    scatter_kws={
        "alpha": 0.3,
        "s": 18
    },
    line_kws={"color": "red"}
)

plt.title(
    "BGE Similarity vs Reference Final Score"
)

plt.xlabel("Reference Final Score")
plt.ylabel("BGE Cosine Similarity")

save_plot("01_final_score_agreement.png")


# ==========================================
# 2. Reference semantic score vs BGE
# ==========================================

plt.figure(figsize=(9, 6))

sns.regplot(
    data=df,
    x="semantic_score",
    y="cosine_similarity",
    scatter_kws={
        "alpha": 0.3,
        "s": 18
    },
    line_kws={"color": "red"}
)

plt.title(
    "BGE Similarity vs Reference Semantic Score"
)

plt.xlabel("Reference Semantic Score")
plt.ylabel("BGE Cosine Similarity")

save_plot("02_semantic_score_agreement.png")


# ==========================================
# 3. Correlation heatmap
# ==========================================

plt.figure(figsize=(9, 7))

heatmap_data = corr.set_index(
    "reference_score"
)[["pearson", "spearman", "kendall"]]

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".3f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5
)

plt.title(
    "Correlation with Reference Matching Scores"
)

plt.xlabel("Correlation Metric")
plt.ylabel("Reference Feature")

save_plot("03_correlation_heatmap.png")


# ==========================================
# 4. NDCG vs random baseline
# ==========================================

plt.figure(figsize=(8, 6))

x = np.arange(2)
width = 0.35

model_scores = [
    ranking["ndcg_at_5"].mean(),
    ranking["ndcg_at_10"].mean()
]

random_scores = [
    ranking["random_ndcg_at_5"].mean(),
    ranking["random_ndcg_at_10"].mean()
]

bars1 = plt.bar(
    x - width / 2,
    model_scores,
    width,
    label="BGE Model"
)

bars2 = plt.bar(
    x + width / 2,
    random_scores,
    width,
    label="Random Baseline"
)

plt.bar_label(bars1, fmt="%.4f", padding=3)
plt.bar_label(bars2, fmt="%.4f", padding=3)

plt.xticks(x, ["NDCG@5", "NDCG@10"])
plt.ylim(0, 1.05)

plt.ylabel("Mean NDCG")
plt.title("BGE Ranking vs Random Baseline")
plt.legend()

save_plot("04_ndcg_baseline_comparison.png")


# ==========================================
# 5. Label-strength distribution
# ==========================================

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="label_strength",
    y="cosine_similarity",
    order=labels
)

plt.xticks(
    [0, 1, 2],
    ["Weak Positive",
     "Medium Positive",
     "Strong Positive"]
)

plt.title(
    "Cosine Similarity by Reference Label Strength"
)

plt.xlabel("Reference Label Strength")
plt.ylabel("BGE Cosine Similarity")

save_plot("05_label_strength_boxplot.png")


# ==========================================
# 6. Category-wise ranking performance
# ==========================================

category_names = {
    "BUSINESS-DEVELOPMENT": "Business Development",
    "FINANCE": "Finance",
    "HR": "Human Resources",
    "INFORMATION-TECHNOLOGY": "IT",
    "SALES": "Sales"
}

category["display_category"] = (
    category["job_category"].map(category_names)
)

category_plot = category.melt(
    id_vars="display_category",
    value_vars=[
        "mean_ndcg_at_5",
        "mean_ndcg_at_10"
    ],
    var_name="metric",
    value_name="score"
)

category_plot["metric"] = (
    category_plot["metric"].map({
        "mean_ndcg_at_5": "NDCG@5",
        "mean_ndcg_at_10": "NDCG@10"
    })
)

plt.figure(figsize=(11, 6))

sns.barplot(
    data=category_plot,
    x="display_category",
    y="score",
    hue="metric"
)

plt.ylim(0, 1.05)
plt.xticks(rotation=15)

plt.xlabel("Job Category")
plt.ylabel("Mean NDCG")
plt.title("Category-wise Ranking Performance")
plt.legend(title="Metric")

save_plot("06_category_ranking_performance.png")


# ==========================================
# 7. Per-job Spearman distribution
# ==========================================

plt.figure(figsize=(9, 6))

sns.histplot(
    ranking["spearman"].dropna(),
    bins=15,
    kde=True
)

plt.axvline(
    ranking["spearman"].mean(),
    color="red",
    linestyle="--",
    label=(
        f"Mean = "
        f"{ranking['spearman'].mean():.4f}"
    )
)

plt.axvline(
    0,
    color="black",
    linestyle=":",
    label="Zero correlation"
)

plt.xlabel("Spearman Correlation")
plt.ylabel("Number of Jobs")
plt.title("Distribution of Per-job Ranking Agreement")
plt.legend()

save_plot("07_per_job_spearman_distribution.png")


# ==========================================
# 8. Category-wise comparison with random
# ==========================================

plt.figure(figsize=(11, 6))

x = np.arange(len(category))
width = 0.35

plt.bar(
    x - width / 2,
    category["mean_ndcg_at_10"],
    width,
    label="BGE Model"
)

plt.bar(
    x + width / 2,
    category["random_ndcg_at_10"],
    width,
    label="Random Baseline"
)

plt.xticks(
    x,
    category["display_category"],
    rotation=15
)

plt.ylim(0, 1.05)

plt.ylabel("Mean NDCG@10")
plt.xlabel("Job Category")

plt.title(
    "Category-wise BGE Performance vs Random Baseline"
)

plt.legend()

save_plot("08_category_baseline_comparison.png")


print("\n===== VISUALIZATION SUMMARY =====")

print(
    "Total PNG files:",
    len(list(OUTPUT.glob("*.png")))
)

print("Output directory:", OUTPUT)

print("\nEvaluation visualizations completed successfully.")
