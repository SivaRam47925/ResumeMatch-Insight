import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

output_dir = Path("results/eda")
output_dir.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

cv = pd.read_csv(
    "data/raw/cv.csv",
    usecols=[
        "candidate_id",
        "inferred_category",
        "resume_text",
        "years_experience"
    ]
)

jobs = pd.read_csv(
    "data/raw/job.csv",
    usecols=[
        "job_id",
        "category",
        "job_description",
        "job_text",
        "years_required"
    ]
)

matches = pd.read_csv("data/raw/matches.csv")

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print("Saved:", filename)


# 1. Resume category distribution

plt.figure(figsize=(11, 6))

cv["inferred_category"].value_counts().plot(
    kind="barh",
    color="steelblue"
)

plt.title("Resume Category Distribution")
plt.xlabel("Number of Resumes")
plt.ylabel("Category")
plt.gca().invert_yaxis()

save_plot("01_resume_categories.png")


# 2. Job category distribution

plt.figure(figsize=(11, 6))

jobs["category"].value_counts().plot(
    kind="barh",
    color="teal"
)

plt.title("Job Category Distribution")
plt.xlabel("Number of Jobs")
plt.ylabel("Category")
plt.gca().invert_yaxis()

save_plot("02_job_categories.png")


# 3. Match label distribution

plt.figure(figsize=(8, 6))

matches["label_strength"].value_counts().plot(
    kind="bar",
    color=["steelblue", "orange", "seagreen"]
)

plt.title("Match Label Distribution")
plt.xlabel("Label Strength")
plt.ylabel("Number of Matches")
plt.xticks(rotation=15)

save_plot("03_match_labels.png")


# 4. Resume text length distribution

cv["word_count"] = (
    cv["resume_text"].str.split().str.len()
)

plt.figure(figsize=(10, 6))

sns.histplot(
    cv["word_count"],
    bins=35,
    kde=True,
    color="steelblue"
)

plt.title("Resume Text Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")

save_plot("04_resume_text_length.png")


# 5. Job text length distribution

plt.figure(figsize=(10, 6))

sns.histplot(
    jobs["job_description"].str.split().str.len(),
    bins=40,
    color="teal",
    label="Job Description",
    alpha=0.5
)

sns.histplot(
    jobs["job_text"].str.split().str.len(),
    bins=40,
    color="orange",
    label="Job Text",
    alpha=0.5
)

plt.title("Job Document Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.legend()

save_plot("05_job_text_length.png")


# 6. Reference matching score distributions

plt.figure(figsize=(10, 6))

sns.histplot(
    matches["final_score"],
    bins=40,
    kde=True,
    color="steelblue",
    label="Final Score",
    alpha=0.4
)

sns.histplot(
    matches["semantic_score"],
    bins=40,
    kde=True,
    color="seagreen",
    label="Semantic Score",
    alpha=0.4
)

plt.title("Reference Matching Score Distributions")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.legend()

save_plot("06_matching_scores.png")


# 7. Score correlation heatmap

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

plt.figure(figsize=(11, 8))

sns.heatmap(
    matches[score_columns].corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Reference Score Correlation Heatmap")

save_plot("07_score_correlation.png")


# 8. Resume-job category heatmap

merged = matches.merge(
    cv[["candidate_id", "inferred_category"]],
    on="candidate_id",
    validate="many_to_one"
).merge(
    jobs[["job_id", "category"]],
    on="job_id",
    validate="many_to_one"
)

category_matrix = pd.crosstab(
    merged["inferred_category"],
    merged["category"]
)

plt.figure(figsize=(12, 8))

sns.heatmap(
    category_matrix,
    annot=True,
    fmt=",d",
    cmap="Blues"
)

plt.title("Resume vs Job Category Matches")
plt.xlabel("Job Category")
plt.ylabel("Resume Category")

save_plot("08_category_match_heatmap.png")


# 9. Matching labels by job category

label_matrix = pd.crosstab(
    merged["category"],
    merged["label_strength"]
)

label_matrix.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 7),
    color=["steelblue", "seagreen", "orange"]
)

plt.title("Match Labels by Job Category")
plt.xlabel("Job Category")
plt.ylabel("Number of Matches")
plt.xticks(rotation=25)

save_plot("09_labels_by_category.png")


print("\nAll EDA visualizations generated successfully.")
print("Output directory:", output_dir.resolve())
