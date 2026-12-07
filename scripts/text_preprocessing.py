import re
from transformers import AutoTokenizer

MODEL_NAME = "BAAI/bge-base-en-v1.5"
MAX_LENGTH = 512
CHUNK_OVERLAP = 50


def load_tokenizer():

    return AutoTokenizer.from_pretrained(
        MODEL_NAME,
        cache_dir="models/cache",
        local_files_only=True
    )


def clean_text(text):

    text = str(text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def chunk_text(text, tokenizer):

    text = clean_text(text)

    if not text:
        raise ValueError("Document contains no text.")

    special_tokens = (
        tokenizer.num_special_tokens_to_add(pair=False)
    )

    chunk_size = MAX_LENGTH - special_tokens

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )

    # Documents within the model limit
    if len(token_ids) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(token_ids):

        end = min(
            start + chunk_size,
            len(token_ids)
        )

        chunk_ids = token_ids[start:end]

        chunk = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )

        # Verify the decoded chunk still fits
        chunk_length = len(
            tokenizer.encode(
                chunk,
                add_special_tokens=True,
                truncation=False,
                verbose=False
            )
        )

        if chunk_length > MAX_LENGTH:

            raise ValueError(
                f"Chunk exceeds model limit: "
                f"{chunk_length} tokens"
            )

        chunks.append(chunk)

        if end == len(token_ids):
            break

        start = end - CHUNK_OVERLAP

    return chunks
