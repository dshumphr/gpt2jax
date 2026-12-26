"""
Downloads and evaluates HellaSwag in Python.
https://github.com/rowanz/hellaswag
Example HellaSwag json item:
{"ind": 24, "activity_label": "Roof shingle removal", "ctx_a": "A man is sitting on a roof.", "ctx_b": "he", "ctx": "A man is sitting on a roof. he", "split": "val", "split_type": "indomain", "label": 3, "endings": ["is using wrap to wrap a pair of skis.", "is ripping level tiles off.", "is holding a rubik's cube.", "starts pulling up roofing on a roof."], "source_id": "activitynet~v_-JhWjGDPHMY"}
ind: dataset ID
activity_label: The ActivityNet or WikiHow label for this example
context: There are two formats. The full context is in ctx. When the context ends in an (incomplete) noun phrase, like for ActivityNet, this incomplete noun phrase is in ctx_b, and the context up until then is in ctx_a. This can be useful for models such as BERT that need the last sentence to be complete. However, it's never required. If ctx_b is nonempty, then ctx is the same thing as ctx_a, followed by a space, then ctx_b.
endings: a list of 4 endings. The correct index is given by label (0,1,2, or 3)
split: train, val, or test.
split_type: indomain if the activity label is seen during training, else zeroshot
source_id: Which video or WikiHow article this example came from
gpt2 (124M)
- eleuther harness reports acc 28.92%, acc_norm 31.14% (multiple choice style)
- this script: 10042 acc: 0.2859 acc_norm: 0.2955 (completion style)
gpt2-xl (1558M)
- eleuther harness reports acc 40.04%, acc_norm 50.89% (multiple choice style)
- this script: 10042 acc: 0.3842 acc_norm: 0.4893 (completion style)
The validation set of HellaSwag has a total of 10,042 examples.
"""

import os
import json
import requests
import tiktoken
from tqdm import tqdm
import numpy as np
import jax
import jax.numpy as jnp

# -----------------------------------------------------------------------------
DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), "hellaswag")

def download_file(url: str, fname: str, chunk_size=1024):
    """Helper function to download a file from a given url"""
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    tmp_fname = fname + ".tmp"
    with open(tmp_fname, "wb") as file, tqdm(
        desc=fname,
        total=total,
        unit="iB",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in resp.iter_content(chunk_size=chunk_size):
            size = file.write(data)
            bar.update(size)
    os.replace(tmp_fname, fname)

# Original GitHub repo (rowanz/hellaswag) was DMCA-removed; use official HuggingFace parquet mirror.
hellaswags = {
    "train": "https://huggingface.co/datasets/Rowan/hellaswag/resolve/main/data/train-00000-of-00001.parquet",
    "val": "https://huggingface.co/datasets/Rowan/hellaswag/resolve/main/data/validation-00000-of-00001.parquet",
    "test": "https://huggingface.co/datasets/Rowan/hellaswag/resolve/main/data/test-00000-of-00001.parquet",
}

enc = tiktoken.get_encoding("gpt2")

def download(split):
    """Downloads HellaSwag into DATA_CACHE_DIR as JSONL."""
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    data_url = hellaswags[split]
    data_filename = os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.jsonl")
    if not os.path.exists(data_filename):
        import pyarrow.parquet as pq

        parquet_filename = os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.parquet")
        print(f"Downloading {data_url} to {parquet_filename}...")
        download_file(data_url, parquet_filename)
        table = pq.read_table(parquet_filename)
        tmp_jsonl = data_filename + ".tmp"
        with open(tmp_jsonl, "w") as f:
            for row in table.to_pylist():
                if row.get("label") not in (None, ""):
                    row["label"] = int(row["label"])
                f.write(json.dumps(row) + "\n")
        os.replace(tmp_jsonl, data_filename)
        os.remove(parquet_filename)

def render_example(example):
    """
    Given the example as a dictionary, render it as three JAX arrays:
    - tokens (the tokens of context + completion, of size 4xN, as there are always 4 candidates)
    - mask (is 1 in the region of the candidate completion, where we evaluate likelihoods)
    - label (the index of the correct completion, which we hope has the highest likelihood)
    """
    ctx = example["ctx"]
    label = example["label"]
    endings = example["endings"]

    # data needed to reproduce this eval on the C size
    data = {
        "label": label,
        "ctx_tokens": None,
        "ending_tokens": [],
    }

    # gather up all the tokens
    ctx_tokens = enc.encode(ctx)
    data["ctx_tokens"] = ctx_tokens
    tok_rows = []
    mask_rows = []
    for end in endings:
        end_tokens = enc.encode(" " + end) # note: prepending " " because GPT-2 tokenizer
        tok_rows.append(ctx_tokens + end_tokens)
        mask_rows.append([0]*len(ctx_tokens) + [1]*len(end_tokens))
        data["ending_tokens"].append(end_tokens)

    # have to be careful during the collation because the number of tokens in each row can differ
    max_len = max(len(row) for row in tok_rows)
    tokens = jnp.zeros((4, max_len), dtype=jnp.int32)
    mask = jnp.zeros((4, max_len), dtype=jnp.int32)
    for i, (tok_row, mask_row) in enumerate(zip(tok_rows, mask_rows)):
        tokens = tokens.at[i, :len(tok_row)].set(jnp.array(tok_row))
        mask = mask.at[i, :len(mask_row)].set(jnp.array(mask_row))

    return data, tokens, mask, label

def iterate_examples(split):
    # there are 10,042 examples in total in val
    download(split)
    with open(os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.jsonl"), "r") as f:
        for line in f:
            example = json.loads(line)
            yield example

_BATCH_CACHE = {}

def prepare_hellaswag_batches(split="val", batch_size=32, buckets=(64, 128, 256, 512, 1024)):
    """Tokenize HellaSwag once in NumPy and pack into fixed-shape length buckets.

    Returns a list of (tokens_b4l, mask_b4l, labels_b, valid_count) tuples where
    tokens_b4l and mask_b4l have shape (batch_size, 4, bucket_len) and dtype int32.
    """
    cache_key = (split, batch_size, tuple(buckets))
    if cache_key in _BATCH_CACHE:
        return _BATCH_CACHE[cache_key]

    bucket_items = {b: [] for b in buckets}
    max_bucket = buckets[-1]

    for example in iterate_examples(split):
        ctx_tokens = enc.encode(example["ctx"])
        tok_rows = []
        mask_rows = []
        for end in example["endings"]:
            end_tokens = enc.encode(" " + end)
            tok_rows.append(ctx_tokens + end_tokens)
            mask_rows.append([0] * len(ctx_tokens) + [1] * len(end_tokens))
        seq_len = max(len(r) for r in tok_rows)
        if seq_len > max_bucket:
            raise ValueError(f"HellaSwag example length {seq_len} exceeds max bucket {max_bucket}")
        bucket_len = next(b for b in buckets if seq_len <= b)
        bucket_items[bucket_len].append((tok_rows, mask_rows, example["label"]))

    batches = []
    for bucket_len in buckets:
        items = bucket_items[bucket_len]
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            valid_count = len(chunk)
            tokens = np.zeros((batch_size, 4, bucket_len), dtype=np.int32)
            mask = np.zeros((batch_size, 4, bucket_len), dtype=np.int32)
            labels = np.zeros((batch_size,), dtype=np.int32)
            for bi, (tok_rows, mask_rows, label) in enumerate(chunk):
                labels[bi] = label
                for ei, (tok_row, mask_row) in enumerate(zip(tok_rows, mask_rows)):
                    n = len(tok_row)
                    tokens[bi, ei, :n] = tok_row
                    mask[bi, ei, :n] = mask_row
            batches.append((tokens, mask, labels, valid_count))

    _BATCH_CACHE[cache_key] = batches
    return batches