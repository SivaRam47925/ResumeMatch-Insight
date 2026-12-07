import torch
import time
import gc
from sentence_transformers import SentenceTransformer

print("CUDA available:", torch.cuda.is_available())

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

model_name = "BAAI/bge-base-en-v1.5"

print("\nLoading embedding model...")
start = time.time()

model = SentenceTransformer(
    model_name,
    device=device,
    cache_folder="models/cache"
)

print("Model loaded successfully")
print("Loading time:", round(time.time() - start, 2), "seconds")
print("Model device:", model.device)
print("Embedding dimensions:", model.get_sentence_embedding_dimension())
print("Maximum sequence length:", model.max_seq_length)

sentences = [
    "Experienced data scientist skilled in Python and machine learning.",
    "Seeking a data scientist with Python and machine learning experience.",
    "Experienced chef specializing in Italian cuisine."
]

start = time.time()

embeddings = model.encode(
    sentences,
    normalize_embeddings=True,
    convert_to_tensor=True
)

print("\nEmbedding shape:", embeddings.shape)
print("Embedding device:", embeddings.device)
print("Inference time:", round(time.time() - start, 2), "seconds")

similarities = embeddings @ embeddings.T

print("\nCosine similarity matrix:")
print(similarities.cpu().numpy())

# Explicit memory cleanup
del similarities
del embeddings
del model

gc.collect()

if torch.cuda.is_available():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

print("\nModel test completed successfully.")
