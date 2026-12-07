import pandas as pd
from text_preprocessing import (
    load_tokenizer,
    clean_text,
    chunk_text,
    MAX_LENGTH
)

print("Loading tokenizer...")

tokenizer = load_tokenizer()

print("Tokenizer loaded successfully.")

cv = pd.read_csv(
    "data/processed/resumes.csv"
)

jobs = pd.read_csv(
    "data/processed/jobs.csv"
)


def test_documents(name, texts):

    total_chunks = 0
    chunked_documents = 0
    max_chunk_length = 0
    chunk_counts = []

    for text in texts:

        text = clean_text(text)

        chunks = chunk_text(text, tokenizer)

        total_chunks += len(chunks)
        chunk_counts.append(len(chunks))

        if len(chunks) > 1:
            chunked_documents += 1

        for chunk in chunks:

            length = len(
                tokenizer.encode(
                    chunk,
                    add_special_tokens=True,
                    truncation=False,
                    verbose=False
                )
            )

            assert length <= MAX_LENGTH

            max_chunk_length = max(
                max_chunk_length,
                length
            )

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("Total documents:", len(texts))

    print(
        "Single-chunk documents:",
        len(texts) - chunked_documents
    )

    print(
        "Multi-chunk documents:",
        chunked_documents
    )

    print("Total chunks:", total_chunks)

    print(
        "Maximum chunks per document:",
        max(chunk_counts)
    )

    print(
        "Maximum chunk token length:",
        max_chunk_length
    )

    print("\nChunk count distribution:")

    print(
        pd.Series(chunk_counts)
        .value_counts()
        .sort_index()
    )

    print("\nAll chunks within model limit.")

    return total_chunks


resume_chunks = test_documents(
    "RESUME PREPROCESSING",
    cv["resume_text"]
)

job_chunks = test_documents(
    "JOB DESCRIPTION PREPROCESSING",
    jobs["job_description"]
)

print("\n===== FINAL PREPROCESSING SUMMARY =====")

print("Total resumes:", len(cv))
print("Total jobs:", len(jobs))
print("Total resume chunks:", resume_chunks)
print("Total job chunks:", job_chunks)

print(
    "Total chunks for embedding generation:",
    resume_chunks + job_chunks
)

print("\nPreprocessing test completed successfully.")
