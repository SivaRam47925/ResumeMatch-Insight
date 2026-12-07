
import pandas as pd
import numpy as np
from pathlib import Path

OUTPUT_DIR = Path("results/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading semantic matching results...")

predictions = pd.read_csv(
    "results/matching/all_semantic_matches.csv"
)

print("Loading dataset reference matches...")

references = pd.read_csv(
    "data/processed/matches.csv"
)

KEYS = ["candidate_id", "job_id"]

print("\n===== INPUT DATASETS =====")

print("Predicted pairs:", len(predictions))
print("Reference pairs:", len(references))

assert not predictions.duplicated(KEYS).any()
assert not references.duplicated(KEYS).any()

# Merge predicted and reference scores
evaluation = predictions.merge(
    references,
    on=KEYS,
    how="inner",
    validate="one_to_one"
)

print("\n===== EVALUATION COVERAGE =====")

print("Total possible pairs:", len(predictions))
print("Reference pairs:", len(references))
print("Successfully merged pairs:", len(evaluation))

assert len(evaluation) == len(references)

unlabeled_pairs = len(predictions) - len(evaluation)

print("Unlabeled pairs:", unlabeled_pairs)

print(
    "Reference coverage:",
    round(len(evaluation) / len(predictions) * 100, 2),
    "%"
)

print(
    "Unique evaluated candidates:",
    evaluation["candidate_id"].nunique()
)

print(
    "Unique evaluated jobs:",
    evaluation["job_id"].nunique()
)

# Validate scores
score_columns = [
    "cosine_similarity",
    "final_score",
    "semantic_score",
    "raw_score",
    "skill_score",
    "position_score",
    "category_score",
    "experience_score",
    "education_score"
]

assert np.isfinite(
    evaluation[score_columns].to_numpy()
).all()

print("\n===== SCORE STATISTICS =====")

print(
    evaluation[score_columns]
    .describe()
    .round(4)
    .to_string()
)

print("\n===== LABEL DISTRIBUTION =====")

print(
    evaluation["label_strength"]
    .value_counts()
)

print("\n===== LABEL-WISE SIMILARITY =====")

print(
    evaluation.groupby("label_strength")[
        ["cosine_similarity",
         "final_score",
         "semantic_score"]
    ].agg(
        ["count", "mean", "median"]
    ).round(4).to_string()
)

print("\n===== JOB CATEGORY COVERAGE =====")

print(
    evaluation.groupby("job_category")
    .size()
    .to_string()
)

# Recalculate ranks only among reference-labeled
# candidates for each job.

evaluation["evaluated_predicted_rank"] = (
    evaluation.groupby("job_id")[
        "cosine_similarity"
    ].rank(
        ascending=False,
        method="average"
    )
)

evaluation["evaluated_reference_rank"] = (
    evaluation.groupby("job_id")[
        "final_score"
    ].rank(
        ascending=False,
        method="average"
    )
)

print("\n===== EVALUATION RANK VALIDATION =====")

print(
    "Missing predicted ranks:",
    evaluation["evaluated_predicted_rank"]
    .isna().sum()
)

print(
    "Missing reference ranks:",
    evaluation["evaluated_reference_rank"]
    .isna().sum()
)

print("\n===== REFERENCES PER JOB =====")

print(
    evaluation.groupby("job_id")
    .size()
    .describe()
    .round(2)
)

assert not evaluation.isna().any().any()

# Save evaluation dataset
output_file = OUTPUT_DIR / "evaluation_pairs.csv"

evaluation.to_csv(
    output_file,
    index=False
)

print("\nEvaluation dataset saved:", output_file)
print("Evaluation dataset shape:", evaluation.shape)

print("\nEvaluation preparation completed successfully.")
