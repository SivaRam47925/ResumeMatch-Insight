import pandas as pd
from transformers import AutoTokenizer
from pathlib import Path

MODEL_NAME = "BAAI/bge-base-en-v1.5"
MAX_LENGTH = 512

print("Loading BGE tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    cache_dir="models/cache",
    local_files_only=True
)

print("Tokenizer loaded successfully.")
print("Tokenizer type:", type(tokenizer).__name__)
print("Vocabulary size:", tokenizer.vocab_size)
print("Maximum sequence length:", MAX_LENGTH)

special_tokens = tokenizer.num_special_tokens_to_add(
    pair=False
)

print("Special tokens:", special_tokens)
print("Available content tokens:",
      MAX_LENGTH - special_tokens)

# Load processed datasets
cv = pd.read_csv("data/processed/resumes.csv")
jobs = pd.read_csv("data/processed/jobs.csv")

Path("results").mkdir(exist_ok=True)


def analyze_tokens(name, texts):

    token_counts = []

    for text in texts:

        tokens = tokenizer.encode(
            str(text),
            add_special_tokens=True,
            truncation=False,
            verbose=False
        )

        token_counts.append(len(tokens))

    lengths = pd.Series(token_counts)

    exceeds_limit = (lengths > MAX_LENGTH).sum()
    within_limit = (lengths <= MAX_LENGTH).sum()

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("\nToken length statistics:")
    print(lengths.describe().round(2))

    print("\nTotal documents:", len(lengths))
    print("Within 512-token limit:", within_limit)
    print("Exceeding 512-token limit:", exceeds_limit)

    print(
        "Percentage exceeding limit:",
        round(exceeds_limit / len(lengths) * 100, 2),
        "%"
    )

    print("Maximum token count:", lengths.max())

    return token_counts


# Analyze resume text
cv["token_count"] = analyze_tokens(
    "RESUME TEXT",
    cv["resume_text"]
)

# Analyze full job descriptions
jobs["description_token_count"] = analyze_tokens(
    "JOB DESCRIPTION",
    jobs["job_description"]
)

# Analyze alternative job text
jobs["job_text_token_count"] = analyze_tokens(
    "JOB TEXT",
    jobs["job_text"]
)

# Save resume token statistics
cv[[
    "candidate_id",
    "inferred_category",
    "token_count"
]].to_csv(
    "results/resume_token_lengths.csv",
    index=False
)

# Save job token statistics
jobs[[
    "job_id",
    "category",
    "description_token_count",
    "job_text_token_count"
]].to_csv(
    "results/job_token_lengths.csv",
    index=False
)

print("\nToken statistics saved successfully.")
print("Token analysis completed.")
