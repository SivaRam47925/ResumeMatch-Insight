
import time
import gc
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from sentence_transformers import SentenceTransformer
from text_preprocessing import (
    load_tokenizer,
    chunk_text,
    MODEL_NAME
)

BATCH_SIZE = 8
EMBEDDING_DIM = 768

OUTPUT_DIR = Path("data/embeddings")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Verify GPU availability
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

print("GPU:", torch.cuda.get_device_name(0))

# Load tokenizer
print("\nLoading tokenizer...")
tokenizer = load_tokenizer()

# Load embedding model
print("\nLoading BGE embedding model...")

start = time.perf_counter()

model = SentenceTransformer(
    MODEL_NAME,
    device="cuda",
    cache_folder="models/cache",
    local_files_only=True
)

model.eval()

print("Model loaded successfully.")
print("Model device:", model.device)
print("Embedding dimensions:",
      model.get_sentence_embedding_dimension())
print("Maximum sequence length:",
      model.max_seq_length)

print(
    "Model loading time:",
    round(time.perf_counter() - start, 2),
    "seconds"
)

assert model.get_sentence_embedding_dimension() == EMBEDDING_DIM
assert model.max_seq_length == 512

# Load datasets
cv = pd.read_csv("data/processed/resumes.csv")
jobs = pd.read_csv("data/processed/jobs.csv")


def generate_embeddings(name, texts):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    all_chunks = []
    document_ranges = []

    # Prepare document chunks
    for text in texts:

        chunks = chunk_text(text, tokenizer)

        start_index = len(all_chunks)

        all_chunks.extend(chunks)

        end_index = len(all_chunks)

        document_ranges.append(
            (start_index, end_index)
        )

    print("Total documents:", len(texts))
    print("Total chunks:", len(all_chunks))
    print("Batch size:", BATCH_SIZE)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start_time = time.perf_counter()

    # Generate embeddings using Jetson GPU
    with torch.inference_mode():

        chunk_embeddings = model.encode(
            all_chunks,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    print("\nChunk embedding shape:",
          chunk_embeddings.shape)

    # Aggregate chunks into document embeddings
    document_embeddings = []

    for start_index, end_index in document_ranges:

        vectors = chunk_embeddings[
            start_index:end_index
        ]

        mean_vector = np.mean(vectors, axis=0)

        norm = np.linalg.norm(mean_vector)

        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid embedding norm.")

        normalized_vector = mean_vector / norm

        document_embeddings.append(
            normalized_vector
        )

    document_embeddings = np.asarray(
        document_embeddings,
        dtype=np.float32
    )

    # Validate final embeddings
    assert document_embeddings.shape == (
        len(texts), EMBEDDING_DIM
    )

    assert np.isfinite(document_embeddings).all()

    norms = np.linalg.norm(
        document_embeddings,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5
    )

    print("\nFinal document embedding shape:",
          document_embeddings.shape)

    print("Data type:", document_embeddings.dtype)
    print("Minimum vector norm:", norms.min())
    print("Maximum vector norm:", norms.max())

    print(
        "Inference time:",
        round(elapsed, 2),
        "seconds"
    )

    print(
        "Documents per second:",
        round(len(texts) / elapsed, 2)
    )

    print(
        "Peak allocated GPU memory:",
        round(
            torch.cuda.max_memory_allocated()
            / (1024 ** 2),
            2
        ),
        "MB"
    )

    print("Embedding validation passed.")

    return document_embeddings


# Generate resume embeddings
resume_embeddings = generate_embeddings(
    "RESUME EMBEDDING GENERATION",
    cv["resume_text"]
)

# Generate job embeddings
job_embeddings = generate_embeddings(
    "JOB EMBEDDING GENERATION",
    jobs["job_description"]
)

# Save embedding matrices
np.save(
    OUTPUT_DIR / "resume_embeddings.npy",
    resume_embeddings
)

np.save(
    OUTPUT_DIR / "job_embeddings.npy",
    job_embeddings
)

# Save row-to-document mappings
cv[[
    "candidate_id",
    "target_position",
    "inferred_category"
]].to_csv(
    OUTPUT_DIR / "resume_metadata.csv",
    index=False
)

jobs[[
    "job_id",
    "job_title",
    "category"
]].to_csv(
    OUTPUT_DIR / "job_metadata.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL EMBEDDING SUMMARY")
print("=" * 60)

print("Resume embeddings:", resume_embeddings.shape)
print("Job embeddings:", job_embeddings.shape)

print(
    "Total document embeddings:",
    len(resume_embeddings) + len(job_embeddings)
)

print("Embedding files saved successfully.")

# Release GPU resources
del model
gc.collect()

torch.cuda.synchronize()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()

print("\nEmbedding generation completed successfully.")
