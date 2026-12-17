"""Embeddings for exploration: encoder specs, encoding, and the outside-repo cache.

Embedding matrices never enter a repository. They are cached under
``~/.cache/reap/label_exploration/`` (or ``REAP_EXPLORATION_CACHE``), named
by passage set and encoder, and every read checks the SHA-256 recorded at
write time, so a changed or swapped file fails loudly.

Exports: ``ENCODERS``, ``get_cache_root``, ``get_embeddings``,
``set_cached_matrix``, ``get_cached_matrix``.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import numpy as np
from label_discovery.files import _set_bytes_atomic, get_file_sha256

from label_exploration.schemas import EncoderSpec

ENCODERS: dict[str, EncoderSpec] = {
    spec.encoder_id: spec
    for spec in (
        EncoderSpec(
            encoder_id="minilm_l6",
            kind="sentence_transformers",
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            max_seq_length=256,
        ),
        EncoderSpec(
            encoder_id="minilm_multi",
            kind="sentence_transformers",
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            max_seq_length=128,
        ),
        EncoderSpec(
            encoder_id="mpnet",
            kind="sentence_transformers",
            model_name="sentence-transformers/all-mpnet-base-v2",
            max_seq_length=384,
        ),
        EncoderSpec(
            encoder_id="e5_large",
            kind="sentence_transformers",
            model_name="intfloat/e5-large-v2",
            prefix="query: ",
            max_seq_length=512,
        ),
        EncoderSpec(
            encoder_id="openai_te3l",
            kind="openai",
            model_name="text-embedding-3-large",
            settings={"batch_size": 128},
        ),
        EncoderSpec(
            encoder_id="tfidf",
            kind="tfidf",
            model_name="tfidf-svd",
            settings={
                "sublinear_tf": True,
                "stop_words": "english",
                "min_df": 2,
                "n_components": 100,
            },
        ),
    )
}


def get_cache_root() -> Path:
    """The exploration cache folder (created if missing). Side effects: reads env, may mkdir."""
    root = Path(
        os.environ.get("REAP_EXPLORATION_CACHE", "~/.cache/reap/label_exploration")
    ).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _get_normalized(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def get_embeddings(
    spec: EncoderSpec, texts: list[str], seed: int, client: Any = None
) -> tuple[np.ndarray, int, str, dict[str, int]]:
    """Encode texts with one encoder; rows are L2-normalised.

    Returns the matrix, the number of texts longer than the token limit, the
    device used, and token usage (OpenAI only; empty otherwise). ``seed``
    drives the TF-IDF reduction. ``client`` is an OpenAI client, required for
    the OpenAI encoder. Side effects: loads local models (may download them)
    or calls the OpenAI embeddings API.

    Raises
    ------
    ValueError : If the OpenAI encoder is used without a client, or a reply
        has the wrong number of rows.
    """
    if spec.kind == "sentence_transformers":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(spec.model_name, device="cpu")
        if spec.max_seq_length:
            model.max_seq_length = spec.max_seq_length
        prepared = [spec.prefix + t for t in texts]
        lengths = [len(ids) for ids in model.tokenizer(prepared)["input_ids"]]
        limit = int(model.max_seq_length or 10**9)
        matrix = model.encode(
            prepared, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(matrix, dtype=np.float32), sum(n > limit for n in lengths), "cpu", {}
    if spec.kind == "openai":
        if client is None:
            raise ValueError("the OpenAI encoder needs a client")
        batch = int(spec.settings.get("batch_size", 128))  # type: ignore[arg-type]
        rows: list[list[float]] = []
        usage = {"prompt_tokens": 0, "n_calls": 0}
        for start in range(0, len(texts), batch):
            chunk = [spec.prefix + t for t in texts[start : start + batch]]
            reply = client.embeddings.create(model=spec.model_name, input=chunk)
            if len(reply.data) != len(chunk):
                raise ValueError("embedding reply has the wrong number of rows")
            rows.extend(item.embedding for item in sorted(reply.data, key=lambda d: d.index))
            usage["prompt_tokens"] += int(getattr(reply.usage, "prompt_tokens", 0) or 0)
            usage["n_calls"] += 1
        return _get_normalized(np.asarray(rows, dtype=np.float32)), 0, "api", usage
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    settings = spec.settings
    tfidf = TfidfVectorizer(
        sublinear_tf=bool(settings["sublinear_tf"]),
        stop_words=str(settings["stop_words"]),
        min_df=int(settings["min_df"]),  # type: ignore[arg-type]
    ).fit_transform(texts)
    n_components = min(int(settings["n_components"]), tfidf.shape[1] - 1)  # type: ignore[arg-type]
    reduced = TruncatedSVD(n_components=n_components, random_state=seed).fit_transform(tfidf)
    return _get_normalized(reduced), 0, "cpu", {}


def set_cached_matrix(path: Path, ids: list[str], matrix: np.ndarray) -> str:
    """Write ids and matrix to an ``.npz`` atomically; return its SHA-256.

    Side effects: writes ``path``.
    """
    buffer = io.BytesIO()
    np.savez(buffer, ids=np.asarray(ids), matrix=matrix)
    path.parent.mkdir(parents=True, exist_ok=True)
    _set_bytes_atomic(path, buffer.getvalue())
    return get_file_sha256(path)


def get_cached_matrix(path: Path, sha256: str) -> tuple[list[str], np.ndarray]:
    """Read a cached matrix after checking its SHA-256. Side effects: reads ``path``.

    Raises
    ------
    FileNotFoundError : If the file is missing.
    ValueError : If its hash differs from the recorded one.
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = get_file_sha256(path)
    if actual != sha256:
        raise ValueError(f"{path.name}: SHA-256 {actual[:12]} differs from recorded {sha256[:12]}")
    with np.load(path, allow_pickle=False) as data:
        return [str(i) for i in data["ids"]], np.asarray(data["matrix"])
