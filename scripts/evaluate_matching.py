
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import pearsonr, spearmanr, kendalltau
from sklearn.metrics import ndcg_score

OUTPUT_DIR = Path("results/evaluation")

df = pd.read_csv(
    OUTPUT_DIR / "evaluation_pairs.csv"
)

PREDICTED = "cosine_similarity"

REFERENCE_COLUMNS = [
    "final_score",
    "semantic_score",
    "raw_score",
    "skill_score",
    "position_score",
    "category_score",
    "experience_score",
    "education_score"
]

print("Evaluation pairs:", len(df))
print("Evaluated jobs:", df["job_id"].nunique())


# ==========================================
# 1. OVERALL CORRELATION ANALYSIS
# ==========================================

def calculate_correlations(predicted, reference):

    if predicted.nunique() < 2 or reference.nunique() < 2:
        return {
            "pearson": np.nan,
            "spearman": np.nan,
            "kendall": np.nan
        }

    return {
        "pearson": pearsonr(predicted, reference)[0],
        "spearman": spearmanr(predicted, reference)[0],
        "kendall": kendalltau(predicted, reference)[0]
    }


correlation_records = []

for column in REFERENCE_COLUMNS:

    metrics = calculate_correlations(
        df[PREDICTED],
        df[column]
    )

    correlation_records.append({
        "reference_score": column,
        "evaluated_pairs": len(df),
        **metrics
    })

correlations = pd.DataFrame(correlation_records)

print("\n===== OVERALL CORRELATIONS =====")

print(
    correlations.round(4).to_string(index=False)
)

correlations.to_csv(
    OUTPUT_DIR / "overall_correlations.csv",
    index=False
)


# ==========================================
# 2. PER-JOB RANKING EVALUATION
# ==========================================

ranking_records = []

rng = np.random.default_rng(42)

for job_id, group in df.groupby("job_id"):

    predicted = group[PREDICTED]

    reference = group["final_score"]

    # Shift reference scores to zero minimum
    # to emphasize relative relevance.
    relevance = reference.to_numpy()
    relevance = relevance - relevance.min()

    metrics = calculate_correlations(
        predicted,
        reference
    )

    predicted_array = predicted.to_numpy()

    # Random-ranking baseline
    random_ndcg5 = []
    random_ndcg10 = []

    if len(group) >= 2 and relevance.max() > 0:

        ndcg5 = ndcg_score(
            [relevance],
            [predicted_array],
            k=5
        )

        ndcg10 = ndcg_score(
            [relevance],
            [predicted_array],
            k=10
        )

        for _ in range(100):

            random_scores = rng.random(len(group))

            random_ndcg5.append(
                ndcg_score(
                    [relevance],
                    [random_scores],
                    k=5
                )
            )

            random_ndcg10.append(
                ndcg_score(
                    [relevance],
                    [random_scores],
                    k=10
                )
            )

    else:

        ndcg5 = np.nan
        ndcg10 = np.nan
        random_ndcg5 = [np.nan]
        random_ndcg10 = [np.nan]

    ranking_records.append({
        "job_id": job_id,
        "job_title": group["job_title"].iloc[0],
        "job_category": group["job_category"].iloc[0],
        "evaluated_candidates": len(group),
        **metrics,
        "ndcg_at_5": ndcg5,
        "ndcg_at_10": ndcg10,
        "random_ndcg_at_5": np.mean(random_ndcg5),
        "random_ndcg_at_10": np.mean(random_ndcg10)
    })

ranking = pd.DataFrame(ranking_records)

ranking.to_csv(
    OUTPUT_DIR / "per_job_ranking_metrics.csv",
    index=False
)

metric_columns = [
    "pearson",
    "spearman",
    "kendall",
    "ndcg_at_5",
    "ndcg_at_10",
    "random_ndcg_at_5",
    "random_ndcg_at_10"
]

summary = ranking[metric_columns].agg(
    ["count", "mean", "median", "std", "min", "max"]
).T

print("\n===== PER-JOB RANKING SUMMARY =====")

print(summary.round(4).to_string())

summary.to_csv(
    OUTPUT_DIR / "ranking_summary.csv"
)


# ==========================================
# 3. CATEGORY-WISE EVALUATION
# ==========================================

category_records = []

for category, group in df.groupby("job_category"):

    metrics = calculate_correlations(
        group[PREDICTED],
        group["final_score"]
    )

    category_ranking = ranking[
        ranking["job_category"] == category
    ]

    category_records.append({
        "job_category": category,
        "evaluated_pairs": len(group),
        "evaluated_jobs": group["job_id"].nunique(),
        "mean_cosine_similarity": group[PREDICTED].mean(),
        **metrics,
        "mean_job_spearman":
            category_ranking["spearman"].mean(),
        "mean_ndcg_at_5":
            category_ranking["ndcg_at_5"].mean(),
        "mean_ndcg_at_10":
            category_ranking["ndcg_at_10"].mean(),
        "random_ndcg_at_5":
            category_ranking["random_ndcg_at_5"].mean(),
        "random_ndcg_at_10":
            category_ranking["random_ndcg_at_10"].mean()
    })

category_metrics = pd.DataFrame(category_records)

print("\n===== CATEGORY-WISE EVALUATION =====")

print(
    category_metrics.round(4).to_string(index=False)
)

category_metrics.to_csv(
    OUTPUT_DIR / "category_evaluation.csv",
    index=False
)


# ==========================================
# 4. LABEL-STRENGTH ANALYSIS
# ==========================================

label_order = [
    "weak_positive",
    "medium_positive",
    "strong_positive"
]

label_metrics = df.groupby("label_strength").agg(
    count=(PREDICTED, "count"),
    mean_cosine=(PREDICTED, "mean"),
    median_cosine=(PREDICTED, "median"),
    std_cosine=(PREDICTED, "std"),
    min_cosine=(PREDICTED, "min"),
    max_cosine=(PREDICTED, "max"),
    mean_reference=("final_score", "mean")
).reindex(label_order)

print("\n===== LABEL-STRENGTH ANALYSIS =====")

print(label_metrics.round(4).to_string())

label_metrics.to_csv(
    OUTPUT_DIR / "label_strength_evaluation.csv"
)


# ==========================================
# 5. FINAL SUMMARY
# ==========================================

print("\n===== FINAL EVALUATION SUMMARY =====")

for column in ["final_score", "semantic_score"]:

    row = correlations[
        correlations["reference_score"] == column
    ].iloc[0]

    print("\nReference:", column)
    print("Pearson:", round(row["pearson"], 4))
    print("Spearman:", round(row["spearman"], 4))
    print("Kendall:", round(row["kendall"], 4))

print("\nMean per-job Spearman:",
      round(ranking["spearman"].mean(), 4))

print("Mean NDCG@5:",
      round(ranking["ndcg_at_5"].mean(), 4))

print("Mean NDCG@10:",
      round(ranking["ndcg_at_10"].mean(), 4))

print("Random baseline NDCG@5:",
      round(ranking["random_ndcg_at_5"].mean(), 4))

print("Random baseline NDCG@10:",
      round(ranking["random_ndcg_at_10"].mean(), 4))

print("\nValid NDCG jobs:",
      ranking["ndcg_at_5"].notna().sum())

print("Total evaluated jobs:", len(ranking))

print("\nAll evaluation results saved successfully.")
print("Model evaluation completed successfully.")
