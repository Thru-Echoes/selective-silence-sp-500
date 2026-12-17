"""The vector cache never hands a passage's cut text the vector of its full text
(scripts/run_case3_rebuild.py, get_vectors). The encoder is replaced by a stand-in, since the test
is about the cache, not the encoder."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_case3_rebuild as rb  # noqa: E402


def test_cut_text_is_encoded_and_full_text_reuses_the_id_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import call_pilot.embed as emb

    calls: list[list[str]] = []

    def fake(spec: Any, texts: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
        calls.append(list(texts))
        return np.array([[float(len(t)), 1.0] for t in texts]), {"device": "test", "seconds": 0.0}

    monkeypatch.setattr(emb, "get_local_embeddings", fake)
    monkeypatch.setattr(rb, "get_table", lambda: pd.DataFrame({"id": ["a", "b"], "text": ["full text of a", "full b"]}))
    np.savez(tmp_path / "e5.npz", ids=np.array(["a", "b"]), vectors=np.array([[9.0, 9.0], [8.0, 8.0]], dtype=np.float32))
    x, facts = rb.get_vectors(tmp_path, "e5", ["a", "b"], ["full text of a", "full b"])
    assert calls == [] and facts["encoded"] == 0 and x[0, 0] == 9.0
    x, facts = rb.get_vectors(tmp_path, "e5", ["a", "b"], ["cut a", "full b"])
    assert calls == [["cut a"]] and x[0, 0] == 5.0 and x[1, 0] == 8.0
    x, facts = rb.get_vectors(tmp_path, "e5", ["a"], ["cut a"])
    assert len(calls) == 1 and facts["encoded"] == 0 and x[0, 0] == 5.0
