import pandas as pd
from pathlib import Path

data_dir = Path("data/raw")

# Exclude existing embeddings to reduce memory usage
cv = pd.read_csv(
    data_dir / "cv.csv",
    usecols=[
        "candidate_id",
        "target_position",
        "resume_text",
        "inferred_category",
        "clean_skills",
        "years_experience"
    ]
)

jobs = pd.read_csv(
    data_dir / "job.csv",
    usecols=[
        "job_id",
        "job_title",
        "category",
        "job_description",
        "job_text",
        "clean_skills",
        "years_required"
    ]
)

matches = pd.read_csv(data_dir / "matches.csv")

print("\n===== RESUME CATEGORY DISTRIBUTION =====")
print(cv["inferred_category"].value_counts())

print("\n===== JOB CATEGORY DISTRIBUTION =====")
print(jobs["category"].value_counts())

print("\n===== MATCH LABEL DISTRIBUTION =====")
print(matches["label_strength"].value_counts())

print("\n===== UNIQUE IDENTIFIERS =====")

print("Unique candidate IDs:",
      cv["candidate_id"].nunique())

print("Duplicate candidate IDs:",
      cv["candidate_id"].duplicated().sum())

print("Unique job IDs:",
      jobs["job_id"].nunique())

print("Duplicate job IDs:",
      jobs["job_id"].duplicated().sum())

print("Duplicate candidate-job pairs:",
      matches.duplicated(
          subset=["candidate_id", "job_id"]
      ).sum())

print("\n===== DATASET RELATIONSHIPS =====")

print("Candidates appearing in matches:",
      matches["candidate_id"].nunique())

print("Jobs appearing in matches:",
      matches["job_id"].nunique())

print("Invalid candidate references:",
      (~matches["candidate_id"].isin(
          cv["candidate_id"]
      )).sum())

print("Invalid job references:",
      (~matches["job_id"].isin(
          jobs["job_id"]
      )).sum())

print("\n===== TEXT LENGTH ANALYSIS =====")

text_columns = {
    "Resume text": cv["resume_text"],
    "Job description": jobs["job_description"],
    "Job text": jobs["job_text"]
}

for name, texts in text_columns.items():

    lengths = texts.str.split().str.len()

    print(f"\n{name} word counts:")
    print(lengths.describe().round(2))

    print("Empty text records:",
          texts.str.strip().eq("").sum())

print("\n===== MATCHING SCORE STATISTICS =====")

score_columns = [
    "final_score",
    "raw_score",
    "semantic_score",
    "skill_score",
    "position_score",
    "category_score",
    "experience_score",
    "education_score"
]

print(matches[score_columns].describe().round(4).T)

print("\n===== MATCHES PER JOB =====")
print(matches.groupby("job_id").size().describe())

print("\n===== MATCHES PER CANDIDATE =====")
print(matches.groupby("candidate_id").size().describe())

print("\nDetailed dataset analysis completed.")
