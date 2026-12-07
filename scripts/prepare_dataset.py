import pandas as pd
from pathlib import Path

RANDOM_STATE = 42

raw_dir = Path("data/raw")
output_dir = Path("data/processed")

output_dir.mkdir(parents=True, exist_ok=True)

# Load selected columns
cv = pd.read_csv(
    raw_dir / "cv.csv",
    usecols=[
        "candidate_id",
        "target_position",
        "resume_text",
        "clean_skills",
        "education_text",
        "experience_text",
        "years_experience",
        "inferred_category"
    ]
)

jobs = pd.read_csv(
    raw_dir / "job.csv",
    usecols=[
        "job_id",
        "job_title",
        "category",
        "job_description",
        "job_text",
        "clean_skills",
        "education_text",
        "years_required"
    ]
)

matches = pd.read_csv(raw_dir / "matches.csv")

categories = {
    "INFORMATION-TECHNOLOGY": 100,
    "FINANCE": 100,
    "SALES": 100,
    "BUSINESS-DEVELOPMENT": 83,
    "HR": 80
}

# Exclude candidates without reference matches
eligible_cv = cv[
    cv["candidate_id"].isin(matches["candidate_id"])
].copy()

# Select resumes by category
resume_samples = []

for category, sample_size in categories.items():

    category_cv = eligible_cv[
        eligible_cv["inferred_category"] == category
    ]

    selected = category_cv.sample(
        n=min(sample_size, len(category_cv)),
        random_state=RANDOM_STATE
    )

    resume_samples.append(selected)

sampled_cv = pd.concat(
    resume_samples,
    ignore_index=True
)

# Find reference matches for selected candidates
candidate_matches = matches[
    matches["candidate_id"].isin(
        sampled_cv["candidate_id"]
    )
].copy()

# Count available reference matches for each job
job_coverage = (
    candidate_matches.groupby("job_id")
    .size()
    .reset_index(name="reference_count")
)

eligible_jobs = jobs.merge(
    job_coverage,
    on="job_id",
    how="inner",
    validate="one_to_one"
)

# Select 10 jobs per category
# Prioritize jobs with sufficient reference coverage
job_samples = []

for category in categories:

    category_jobs = eligible_jobs[
        eligible_jobs["category"] == category
    ]

    selected = category_jobs.sort_values(
        ["reference_count", "job_id"],
        ascending=[False, True]
    ).head(10)

    job_samples.append(selected)

sampled_jobs = pd.concat(
    job_samples,
    ignore_index=True
)

# Retain matching records for selected resumes and jobs
sampled_matches = candidate_matches[
    candidate_matches["job_id"].isin(
        sampled_jobs["job_id"]
    )
].copy()

# Remove temporary selection column
sampled_jobs = sampled_jobs.drop(
    columns=["reference_count"]
)

# Validate selected datasets
assert len(sampled_cv) == 463
assert len(sampled_jobs) == 50

assert sampled_cv["candidate_id"].is_unique
assert sampled_jobs["job_id"].is_unique

assert sampled_matches["candidate_id"].isin(
    sampled_cv["candidate_id"]
).all()

assert sampled_matches["job_id"].isin(
    sampled_jobs["job_id"]
).all()

# Save processed datasets
sampled_cv.to_csv(
    output_dir / "resumes.csv",
    index=False
)

sampled_jobs.to_csv(
    output_dir / "jobs.csv",
    index=False
)

sampled_matches.to_csv(
    output_dir / "matches.csv",
    index=False
)

# Display results
print("\n===== PROCESSED DATASET SHAPES =====")

print("Resumes:", sampled_cv.shape)
print("Jobs:", sampled_jobs.shape)
print("Matches:", sampled_matches.shape)

print("\n===== SELECTED RESUME CATEGORIES =====")
print(sampled_cv["inferred_category"].value_counts())

print("\n===== SELECTED JOB CATEGORIES =====")
print(sampled_jobs["category"].value_counts())

print("\n===== SELECTED MATCH LABELS =====")
print(sampled_matches["label_strength"].value_counts())

print("\n===== REFERENCE MATCHES PER JOB =====")
print(
    sampled_matches.groupby("job_id")
    .size().describe().round(2)
)

print("\n===== REFERENCE COVERAGE =====")

total_pairs = len(sampled_cv) * len(sampled_jobs)
reference_pairs = len(sampled_matches)

print("Possible resume-job pairs:", total_pairs)
print("Available reference pairs:", reference_pairs)
print("Unlabeled pairs:", total_pairs - reference_pairs)

print(
    "Reference coverage:",
    round(reference_pairs / total_pairs * 100, 2),
    "%"
)

print(
    "Selected candidates with reference matches:",
    sampled_matches["candidate_id"].nunique()
)

print(
    "Selected jobs with reference matches:",
    sampled_matches["job_id"].nunique()
)

print("\n===== MISSING VALUES =====")

print("Resumes:", sampled_cv.isnull().sum().sum())
print("Jobs:", sampled_jobs.isnull().sum().sum())
print("Matches:", sampled_matches.isnull().sum().sum())

print("\nDataset preparation completed successfully.")
print("Saved to:", output_dir.resolve())
