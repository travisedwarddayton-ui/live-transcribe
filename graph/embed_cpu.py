#!/usr/bin/env python3
"""Embed meeting text with the SAME model the rest of Bartholdi uses.

    Qwen/Qwen3-Embedding-8B, 4096-d, bfloat16, normalized, CPU.

Mixing embedders inside one Lance table silently breaks semantic search — the
vectors are in different spaces but the column still accepts them — so this
mirrors `Deathstar-Lakehouse/etl/bartholdi_embed_cpu.py` exactly rather than
picking a cheaper model.

CPU by explicit instruction: the 4090 stays with the resident vLLM engine.

Run with the hivemind venv (it has sentence-transformers + torch):
    /mnt/projects/dev/hivemind/.venv/bin/python graph/embed_cpu.py < texts.json

stdin  JSON list of strings
stdout JSON list of 4096-float lists
"""
import json
import os
import sys

os.environ.setdefault("HF_HOME", "/mnt/projects/cache/huggingface")
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # hard guarantee: no GPU

import torch  # noqa: E402

torch.set_num_threads(14)  # box has 16; leave headroom for the live services

from sentence_transformers import SentenceTransformer  # noqa: E402

MODEL_ID = "Qwen/Qwen3-Embedding-8B"
DIM = 4096


def main() -> int:
    texts = json.load(sys.stdin)
    if not isinstance(texts, list) or not texts:
        print("[]")
        return 0

    model = SentenceTransformer(MODEL_ID, model_kwargs={"torch_dtype": "bfloat16"},
                                device="cpu")
    dim = int(model.get_sentence_embedding_dimension())
    assert dim == DIM, f"expected {DIM}-d, model reports {dim}"

    # Documents are embedded bare; only queries get the instruct prefix. Mixing
    # the two puts queries and documents in different regions of the space.
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=1,
                        convert_to_numpy=True).astype("float32")
    json.dump([v.tolist() for v in vecs], sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
