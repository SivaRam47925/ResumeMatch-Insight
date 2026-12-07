import pandas as pd

cv = pd.read_csv(
    "data/raw/cv.csv",
    usecols=["candidate_id", "inferred_category"]
)

jobs = pd.read_csv(
    "data/raw/job.csv",
    usecols=["job_id", "category"]
)

matches = pd.read_csv(
    "data/raw/matches.csv",
    usecols=[
        "candidate_id",
        "job_id",
        "label_strength",
        "final_score",
        "semantic_score"
    ]
)

# Connect the three datasets
merged = matches.merge(
    cv,
    on="candidate_id",
    how="left"
).merge(
    jobs,
    on="job_id",
    how="left"
)

print("\n===== MATCHES BY RESUME CATEGORY =====")
print(merged["inferred_category"].value_counts())

print("\n===== MATCHES BY JOB CATEGORY =====")
print(merged["category"].value_counts())

print("\n===== RESUME VS JOB CATEGORY =====")
print(pd.crosstab(
    merged["inferred_category"],
    merged["category"]
))

print("\n===== LABELS BY JOB CATEGORY =====")
print(pd.crosstab(
    merged["category"],
    merged["label_strength"]
))

print("\n===== CANDIDATE COVERAGE BY CATEGORY =====")
print(
    merged.groupby("inferred_category")
    ["candidate_id"].nunique()
)

print("\n===== JOB COVERAGE BY CATEGORY =====")
print(
    merged.groupby("category")
    ["job_id"].nunique()
)

print("\n===== MATCHES PER JOB BY CATEGORY =====")

job_counts = merged.groupby(
    ["category", "job_id"]
).size().reset_index(name="match_count")

print(
    job_counts.groupby("category")
    ["match_count"].describe().round(2)
)

print("\nMatch coverage analysis completed.")
