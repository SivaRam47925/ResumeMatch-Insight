
import time
import numpy as np
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("results/matching")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading saved embeddings...")

resume_embeddings = np.load(
    "data/embeddings/resume_embeddings.npy"
)

job_embeddings = np.load(
    "data/embeddings/job_embeddings.npy"
)

resume_meta = pd.read_csv(
    "data/embeddings/resume_metadata.csv"
)

job_meta = pd.read_csv(
    "data/embeddings/job_metadata.csv"
)

print("Resume embeddings:", resume_embeddings.shape)
print("Job embeddings:", job_embeddings.shape)

assert resume_embeddings.shape == (len(resume_meta), 768)
assert job_embeddings.shape == (len(job_meta), 768)

assert resume_meta["candidate_id"].is_unique
assert job_meta["job_id"].is_unique

# Calculate cosine similarity
print("\nCalculating cosine similarity...")

start = time.perf_counter()

similarity_matrix = (
    resume_embeddings @ job_embeddings.T
)

elapsed = time.perf_counter() - start

assert np.isfinite(similarity_matrix).all()
assert similarity_matrix.min() >= -1.00001
assert similarity_matrix.max() <= 1.00001

# Correct minor floating-point boundary errors
similarity_matrix = np.clip(
    similarity_matrix, -1.0, 1.0
)

print("Similarity matrix shape:",
      similarity_matrix.shape)

print("Total matching scores:",
      similarity_matrix.size)

print("Calculation time:",
      round(elapsed, 6), "seconds")

print("\n===== SIMILARITY STATISTICS =====")

print("Minimum score:",
      round(float(similarity_matrix.min()), 4))

print("Maximum score:",
      round(float(similarity_matrix.max()), 4))

print("Mean score:",
      round(float(similarity_matrix.mean()), 4))

print("Median score:",
      round(float(np.median(similarity_matrix)), 4))

print("Standard deviation:",
      round(float(similarity_matrix.std()), 4))

# Save similarity matrix
np.save(
    OUTPUT_DIR / "similarity_matrix.npy",
    similarity_matrix
)

# Create all resume-job pairs
records = []

for i in range(len(resume_meta)):

    for j in range(len(job_meta)):

        records.append({
            "candidate_id":
                resume_meta.iloc[i]["candidate_id"],

            "target_position":
                resume_meta.iloc[i]["target_position"],

            "resume_category":
                resume_meta.iloc[i]["inferred_category"],

            "job_id":
                job_meta.iloc[j]["job_id"],

            "job_title":
                job_meta.iloc[j]["job_title"],

            "job_category":
                job_meta.iloc[j]["category"],

            "cosine_similarity":
                float(similarity_matrix[i, j])
        })

matches = pd.DataFrame(records)

assert len(matches) == similarity_matrix.size

assert not matches.duplicated(
    ["candidate_id", "job_id"]
).any()

# Rank candidates for each job
matches = matches.sort_values(
    ["job_id", "cosine_similarity", "candidate_id"],
    ascending=[True, False, True]
)

matches["candidate_rank_for_job"] = (
    matches.groupby("job_id").cumcount() + 1
)

# Rank jobs for each candidate
matches = matches.sort_values(
    ["candidate_id", "cosine_similarity", "job_id"],
    ascending=[True, False, True]
)

matches["job_rank_for_candidate"] = (
    matches.groupby("candidate_id").cumcount() + 1
)

# Identify same-category matches
matches["same_category"] = (
    matches["resume_category"]
    == matches["job_category"]
)

# Save all matching results
matches.to_csv(
    OUTPUT_DIR / "all_semantic_matches.csv",
    index=False
)

# Top 10 candidates for each job
top_candidates = matches[
    matches["candidate_rank_for_job"] <= 10
].sort_values(
    ["job_id", "candidate_rank_for_job"]
)

top_candidates.to_csv(
    OUTPUT_DIR / "top10_candidates_per_job.csv",
    index=False
)

# Top 5 jobs for each candidate
top_jobs = matches[
    matches["job_rank_for_candidate"] <= 5
].sort_values(
    ["candidate_id", "job_rank_for_candidate"]
)

top_jobs.to_csv(
    OUTPUT_DIR / "top5_jobs_per_candidate.csv",
    index=False
)

# Validate output sizes
assert len(top_candidates) == len(job_meta) * 10
assert len(top_jobs) == len(resume_meta) * 5

print("\n===== MATCHING SUMMARY =====")

print("Total resume-job pairs:", len(matches))

print("Unique candidates:",
      matches["candidate_id"].nunique())

print("Unique jobs:",
      matches["job_id"].nunique())

print("Top candidate records:", len(top_candidates))
print("Top job records:", len(top_jobs))

# Compare same-category and cross-category scores
print("\n===== CATEGORY SIMILARITY ANALYSIS =====")

print(
    matches.groupby("same_category")[
        "cosine_similarity"
    ].agg(
        ["count", "mean", "median", "min", "max"]
    ).round(4)
)

# Display example candidate ranking
example_job = job_meta.iloc[0]["job_id"]

example = top_candidates[
    top_candidates["job_id"] == example_job
]

print("\n===== SAMPLE JOB MATCHING =====")

print("Job ID:", example_job)
print("Job title:", job_meta.iloc[0]["job_title"])

print(
    example[[
        "candidate_rank_for_job",
        "candidate_id",
        "resume_category",
        "cosine_similarity"
    ]].to_string(index=False)
)

print("\nAll matching results saved successfully.")
print("Semantic matching completed successfully.")
