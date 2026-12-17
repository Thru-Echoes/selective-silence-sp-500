"""Embeddings of the call pilot's candidate REAP input, and label-free neighbour diagnostics.

Each encoder setup (model, pinned revision, text put before every passage) is
a frozen ``EncoderSpec``. Embeddings are L2-normalized and cached outside both
repositories under ``~/.cache/reap/datasets/call_pilot_prep/<key>/`` with a
metadata file that names the setup and the SHA-256 of the exact input texts;
a cache whose metadata or file hash does not match is never reused.

The diagnostics describe, for each setup, what a passage's nearest
neighbours share with it (source, company, call section, term, document
type, a keyword family) against the share expected from passages of other
documents drawn at random, and how much the neighbour sets of two setups
agree. They need no topic labels. The keyword family is a lexical proxy,
not a topic label: an encoder that matches words more literally scores
higher on it.

Exports: ``EncoderSpec``, ``ENCODER_SPECS``, ``get_texts_sha256``,
``get_cached_embeddings``, ``set_cached_embeddings``,
``get_local_embeddings``, ``get_openai_embeddings``, ``get_neighbors``,
``get_neighbor_share``, ``get_keyword_share``, ``get_neighbor_overlap``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class EncoderSpec(BaseModel):
    """One encoder setup: a model at a pinned revision and the text put before each passage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(..., description="Short id of the setup, used for cache folders.")
    model: str = Field(..., description="Hugging Face repository or OpenAI model id.")
    provider: Literal["local", "openai"] = Field(..., description="Where the model runs.")
    revision: str = Field(..., description="Hugging Face commit; 'api' for an API model.")
    prefix: str = Field(..., description="Text put before every passage ('' for none).")
    max_tokens: int = Field(..., gt=0, description="Longest input the setup accepts.")
    role: Literal["candidate", "reference"] = Field(
        default="candidate",
        description="'reference': a small encoder measured only for comparison, not a candidate.",
    )
    note: str = Field(..., description="Why this setup is measured.")


ENCODER_SPECS: tuple[EncoderSpec, ...] = (
    EncoderSpec(
        key="e5_large_v2",
        model="intfloat/e5-large-v2",
        provider="local",
        revision="f169b11e22de13617baa190a028a32f3493550b6",
        prefix="query: ",
        max_tokens=512,
        note="The AI-art case study's encoder (1,024 dimensions), with its 'query: ' prefix.",
    ),
    EncoderSpec(
        key="openai_3_large",
        model="text-embedding-3-large",
        provider="openai",
        revision="api",
        prefix="",
        max_tokens=8191,
        note="OpenAI's largest embedding model (3,072 dimensions); rejects, never cuts, "
        "longer inputs.",
    ),
    EncoderSpec(
        key="openai_3_small",
        model="text-embedding-3-small",
        provider="openai",
        revision="api",
        prefix="",
        max_tokens=8191,
        role="reference",
        note="OpenAI's smaller embedding model (1,536 dimensions), for comparison.",
    ),
)


def get_texts_sha256(texts: list[str]) -> str:
    """SHA-256 of an ordered list of texts (length-prefixed, so no two lists collide). Pure."""
    h = hashlib.sha256()
    for t in texts:
        b = t.encode("utf-8")
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()


def _meta(spec: EncoderSpec, texts: list[str]) -> dict[str, Any]:
    keep = ("key", "model", "provider", "revision", "prefix", "max_tokens")
    return {
        **spec.model_dump(include=set(keep)),
        "n_texts": len(texts),
        "texts_sha256": get_texts_sha256(texts),
        "normalized": True,
    }


def get_cached_embeddings(root: Path, spec: EncoderSpec, texts: list[str]) -> np.ndarray | None:
    """Cached embeddings of ``texts`` under ``spec``, or None when absent or not matching.

    Side effects: reads the cache folder.
    """
    folder = root / spec.key
    meta_path, arr_path = folder / "meta.json", folder / "embeddings.npy"
    if not (meta_path.is_file() and arr_path.is_file()):
        return None
    meta = json.loads(meta_path.read_text())
    want = _meta(spec, texts)
    if any(meta.get(k) != v for k, v in want.items()):
        return None
    if hashlib.sha256(arr_path.read_bytes()).hexdigest() != meta.get("embeddings_sha256"):
        return None
    return np.load(arr_path)


def _atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def set_cached_embeddings(
    root: Path, spec: EncoderSpec, texts: list[str], emb: np.ndarray, extra: dict[str, Any]
) -> str:
    """Write embeddings and their metadata atomically; return the embeddings' SHA-256.

    Side effects: writes ``<root>/<key>/embeddings.npy`` and ``meta.json``.
    """
    import io

    buf = io.BytesIO()
    np.save(buf, emb.astype(np.float32))
    payload = buf.getvalue()
    sha = hashlib.sha256(payload).hexdigest()
    folder = root / spec.key
    _atomic(folder / "embeddings.npy", payload)
    meta = {**_meta(spec, texts), "embeddings_sha256": sha, "shape": list(emb.shape), **extra}
    _atomic(folder / "meta.json", (json.dumps(meta, indent=1) + "\n").encode())
    return sha


def _normalize(emb: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    if not np.all(np.isfinite(emb)) or np.any(norms == 0):
        raise ValueError("embeddings hold non-finite values or zero vectors")
    return (emb / norms).astype(np.float32)


def get_local_embeddings(
    spec: EncoderSpec, texts: list[str], batch_size: int = 8
) -> tuple[np.ndarray, dict[str, Any]]:
    """Embed texts with a local sentence-transformers model at its pinned revision.

    Output: L2-normalized float32 array and run facts (device, dtype, seconds,
    longest input in tokens). Side effects: loads the model from the local
    Hugging Face cache (no download) and runs it on MPS when available.

    Raises
    ------
    ValueError : If any input is longer than the setup accepts.
    """
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32
    model = SentenceTransformer(
        spec.model,
        revision=spec.revision,
        device=device,
        local_files_only=True,
        model_kwargs={"dtype": dtype},
    )
    inputs = [spec.prefix + t for t in texts]
    longest = max(len(ids) for ids in model.tokenizer(inputs)["input_ids"])
    if longest > spec.max_tokens:
        raise ValueError(f"{spec.key}: an input of {longest} tokens is longer than accepted")
    model.max_seq_length = min(spec.max_tokens, max(longest, 8))
    start = time.monotonic()
    emb = model.encode(
        inputs, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False
    )
    del model
    if device == "mps":
        import gc

        gc.collect()
        torch.mps.empty_cache()
    facts = {
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "seconds": round(time.monotonic() - start, 1),
        "longest_input_tokens": int(longest),
    }
    return _normalize(np.asarray(emb, dtype=np.float64)), facts


def get_openai_embeddings(
    client: Any, spec: EncoderSpec, texts: list[str], batch_size: int = 128, max_attempts: int = 4
) -> tuple[np.ndarray, dict[str, Any]]:
    """Embed texts with an OpenAI embedding model, in batches, retrying failed batches.

    Output: L2-normalized float32 array and run facts (calls, prompt tokens,
    reported model ids, seconds). Side effects: calls the OpenAI API.
    """
    out: list[list[float]] = []
    tokens, calls, reported = 0, 0, set()
    start = time.monotonic()
    for i in range(0, len(texts), batch_size):
        batch = [spec.prefix + t for t in texts[i : i + batch_size]]
        for attempt in range(1, max_attempts + 1):
            try:
                resp = client.embeddings.create(model=spec.model, input=batch)
                break
            except Exception:  # transient API failure; retried, then raised
                if attempt == max_attempts:
                    raise
                time.sleep(2**attempt)
        calls += 1
        tokens += int(resp.usage.prompt_tokens)
        reported.add(resp.model)
        out += [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
    facts = {
        "n_calls": calls,
        "prompt_tokens": tokens,
        "reported_models": sorted(reported),
        "seconds": round(time.monotonic() - start, 1),
    }
    return _normalize(np.asarray(out, dtype=np.float64)), facts


def get_neighbors(emb: np.ndarray, parents: list[str], k: int = 10) -> np.ndarray:
    """Indices of each passage's ``k`` nearest neighbours by cosine, other documents only. Pure.

    Inputs: L2-normalized embeddings and each passage's parent (document or
    call event); passages of the same parent are never neighbours.
    """
    codes = np.unique(np.asarray(parents), return_inverse=True)[1]
    out = np.empty((len(emb), k), dtype=np.int64)
    for start in range(0, len(emb), 1024):
        sims = emb[start : start + 1024] @ emb.T
        same = codes[start : start + 1024, None] == codes[None, :]
        sims[same] = -np.inf
        part = np.argpartition(-sims, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sims, part, axis=1), axis=1)
        out[start : start + 1024] = np.take_along_axis(part, order, axis=1)
    return out


def get_neighbor_share(
    nbrs: np.ndarray, values: list[str], parents: list[str], rows: np.ndarray
) -> dict[str, float]:
    """How often neighbours share a property, against the share expected by chance. Pure.

    Inputs: neighbour indices, each passage's value of the property and its
    parent, and the rows (passages) to summarize. ``observed`` is the mean
    share of a passage's neighbours with its value; ``baseline`` is the mean
    share of passages of other parents with its value; ``excess`` is their
    difference.
    """
    v = np.asarray(values)
    p = np.asarray(parents)
    observed = (v[nbrs[rows]] == v[rows, None]).mean(axis=1)
    _, v_codes, v_counts = np.unique(v, return_inverse=True, return_counts=True)
    pairs = np.char.add(np.char.add(p.astype(str), "\x00"), v.astype(str))
    _, pv_codes, pv_counts = np.unique(pairs, return_inverse=True, return_counts=True)
    _, p_codes, p_counts = np.unique(p, return_inverse=True, return_counts=True)
    same_value_other_parent = v_counts[v_codes] - pv_counts[pv_codes]
    other_parent = len(v) - p_counts[p_codes]
    baseline = (same_value_other_parent / other_parent)[rows]
    return {
        "observed": round(float(observed.mean()), 4),
        "baseline": round(float(baseline.mean()), 4),
        "excess": round(float(observed.mean() - baseline.mean()), 4),
        "n": int(len(rows)),
    }


def get_keyword_share(
    nbrs: np.ndarray, families: list[set[str]], parents: list[str], rows: np.ndarray
) -> dict[str, float]:
    """How often neighbours share at least one keyword family, against chance. Pure.

    ``baseline`` is the mean share of passages of other parents that share a
    family with the passage.
    """
    names = sorted(set().union(*families))
    index = {n: i for i, n in enumerate(names)}
    m = np.zeros((len(families), len(names)), dtype=np.float32)
    for i, fam in enumerate(families):
        for f in fam:
            m[i, index[f]] = 1.0
    codes = np.unique(np.asarray(parents), return_inverse=True)[1]
    shares = (m[rows] @ m.T) > 0
    other = codes[rows, None] != codes[None, :]
    observed = np.take_along_axis(shares, nbrs[rows], axis=1).mean(axis=1)
    baseline = (shares & other).sum(axis=1) / other.sum(axis=1)
    return {
        "observed": round(float(observed.mean()), 4),
        "baseline": round(float(baseline.mean()), 4),
        "excess": round(float(observed.mean() - baseline.mean()), 4),
        "n": int(len(rows)),
    }


def get_neighbor_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Mean Jaccard overlap of two setups' neighbour sets for the same passages. Pure."""
    vals = []
    for x, y in zip(a, b):
        sx, sy = set(x.tolist()), set(y.tolist())
        vals.append(len(sx & sy) / len(sx | sy))
    return round(float(np.mean(vals)), 4)
