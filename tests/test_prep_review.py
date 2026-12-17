"""Tests for the preprocessing review of the call pilot's REAP input.

Pure functions are checked on small made-up inputs with known answers; the
reader is checked on a real Parquet file written to a temporary folder; the
token counter runs on a real cached tokenizer when it is on this machine;
and the committed review files are checked for passage text against the
packet when the packet is present.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_call_pilot as drv  # noqa: E402
from call_pilot import access  # noqa: E402
from call_pilot import embed as em  # noqa: E402
from call_pilot import prep_review as pr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "results" / "corporate_presidential" / "call_pilot" / "prep_review"


def test_features_flag_non_content_patterns_and_counts() -> None:
    call = (
        "Thank you, operator. Before we begin, our remarks include forward-looking statements. "
        "Um, revenue rose 12% to $3.4 billion and we expect Acme Widgets to keep growing."
    )
    f = pr.get_passage_features(call, ("acme widgets",))
    assert f["has_opening_thanks"] == 1 and f["has_operator"] == 1
    assert f["has_safe_harbor"] == 1 and f["has_filler"] == 1
    assert f["has_stage_marker"] == 0 and f["names_own_company"] == 1
    assert f["number_share"] > 0 and f["money_terms"] >= 3
    pres = "THE PRESIDENT: We are going to build clean energy jobs. (Applause.) Thank you."
    g = pr.get_passage_features(pres)
    assert g["has_speaker_label"] == 1 and g["has_stage_marker"] == 1
    assert g["has_opening_thanks"] == 0 and g["names_own_company"] == 0
    assert g["first_plural_share"] > 0
    plain = pr.get_passage_features("Solar output rose. Wind output fell in March.")
    assert all(plain[f"has_{k}"] == 0 for k in pr.PATTERNS)
    assert plain["capitalized_share"] == pytest.approx(1 / 8)


def test_repeat_table_counts_other_documents() -> None:
    run = "we remind you that this call contains statements about the future"
    df = pd.DataFrame(
        {
            "passage_id": ["a1", "b1", "c1", "d1", "a2"],
            "parent": ["A", "B", "C", "D", "A"],
            "text": [
                f"{run} and costs.",
                f"Hello. {run} today.",
                f"{run}.",
                "Nothing shared with anyone else in this passage at all here.",
                f"{run} again.",
            ],
        }
    )
    shared, top = pr.get_repeat_table(df)
    assert shared["a1"] == 2 and shared["b1"] == 2 and shared["c1"] == 2
    assert shared["d1"] == 0
    assert shared["a2"] == 2  # the same document does not count as another
    assert top and top[0][1] == 3


def test_profile_shares_and_truncation() -> None:
    rows = []
    for i, (n, tok) in enumerate([(30, 40), (100, 130), (240, 600), (50, 70)]):
        f = pr.get_passage_features("word " * n)
        rows.append({**f, "passage_id": f"p{i}", "parent": f"d{i % 2}", "source": "x"})
        rows[-1]["tokens__enc"] = tok
        rows[-1]["other_parents_shared"] = i
    df = pd.DataFrame(rows)
    prof = pr.get_profile(df, ["source"], {"enc": 512})["x"]
    assert prof["n_passages"] == 4 and prof["n_parents"] == 2
    assert prof["share_under_40_words"] == 0.25
    assert prof["tokens"]["enc"]["share_truncated"] == 0.25
    assert prof["share_repeat_1plus_other_docs"] == 0.75
    assert prof["share_repeat_3plus_other_docs"] == 0.25


def test_review_sample_meets_quotas_caps_parents_and_is_fixed() -> None:
    df = pd.DataFrame(
        {
            "passage_id": [f"p{i}" for i in range(40)],
            "source": ["call"] * 20 + ["presidential"] * 20,
            "stratum": ["s"] * 20 + ["t"] * 20,
            "parent": [f"d{i % 5}" for i in range(40)],
        }
    )
    quotas = {("call", "s"): 6, ("presidential", "t"): 4}
    a = pr.get_review_sample(df, quotas, "salt")
    b = pr.get_review_sample(df, quotas, "salt")
    assert list(a["passage_id"]) == list(b["passage_id"])
    assert (a["source"] == "call").sum() == 6
    assert a.groupby(["source", "parent"]).size().max() <= 2
    with pytest.raises(ValueError, match="quota not met"):
        pr.get_review_sample(df, {("call", "s"): 11}, "salt")


def test_excerpt_parts() -> None:
    text = "".join(str(i % 10) for i in range(10_000))
    e = pr.get_excerpt(text)
    assert e["n_chars"] == 10_000 and e["head"] == text[:2500] and e["tail"] == text[-1500:]
    assert len(e["middle"]) == 1500
    short = pr.get_excerpt("abc")
    assert short["head"] == "abc" and short["middle"] == "" and short["tail"] == ""


def test_text_reader_reads_allowed_rows_across_row_groups_and_refuses_others(
    tmp_path: Path,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    texts = [f"transcript {i}" for i in range(6)]
    pq.write_table(pa.table({"transcript_clean": texts}), tmp_path / "f.parquet", row_group_size=2)
    reg = pd.DataFrame(
        {
            "dataset": ["fool_transcripts"] * 3,
            "native_key": ["1", "4", "5"],
            "company_unit": ["A", "A", "B"],
            "excluded_reason": ["", "", ""],
            "side_company_option": ["explore", "explore", "reserve"],
            "source_file": ["f.parquet"] * 3,
            "source_row": ["1", "4", "5"],
        }
    )
    sample = pd.DataFrame({"company_unit": ["A", "B"], "stage": [10, 10]})
    allowed = access.get_allowed_calls(reg, sample, stage=10)
    got = access.read_call_texts(tmp_path, allowed, allowed)
    assert got == {"1": "transcript 1", "4": "transcript 4"}
    with pytest.raises(ValueError, match="outside the allowlist"):
        access.read_call_texts(tmp_path, reg.loc[reg["native_key"] == "5"], allowed)


def _walk_objects(schema: dict) -> list[dict]:
    found = []
    if schema.get("type") == "object":
        found.append(schema)
        for v in schema["properties"].values():
            found += _walk_objects(v)
    if schema.get("type") == "array":
        found += _walk_objects(schema["items"])
    return found


def test_response_formats_are_strict() -> None:
    for fmt in (pr.get_analyst_format(), pr.get_adversarial_format(), pr.get_confirmation_format()):
        assert fmt["json_schema"]["strict"] is True
        for obj in _walk_objects(fmt["json_schema"]["schema"]):
            assert obj["additionalProperties"] is False
            assert set(obj["required"]) == set(obj["properties"])


def _client(replies: list[str]) -> SimpleNamespace:
    requests: list[dict] = []

    def create(**req: object) -> SimpleNamespace:
        requests.append(dict(req))
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
        )
        msg = SimpleNamespace(content=replies.pop(0))
        return SimpleNamespace(
            id="r",
            model="fake-model",
            usage=usage,
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
        )

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)), requests=requests
    )


def test_review_pass_retries_until_valid_json_then_gives_up() -> None:
    client = _client(["", "not json", '{"summary": "ok"}'])
    got, logs = pr.run_review_pass(client, "m", "sys", "prompt", pr.get_analyst_format())
    assert got == {"summary": "ok"} and len(logs) == 3
    assert logs[0]["error"] and logs[2]["error"] == ""
    assert client.requests[0]["reasoning_effort"] == "high"
    client = _client(["", "", ""])
    got, logs = pr.run_review_pass(client, "m", "sys", "prompt", pr.get_analyst_format())
    assert got is None and len(logs) == 3


def test_prompts_carry_the_lens_the_packet_and_every_review() -> None:
    files = {"BRIEF.md": "brief", "sample.jsonl": '{"id": "x1"}\n'}
    for lens in pr.LENSES:
        p = pr.get_analyst_prompt(lens, files)
        assert p.startswith(pr.LENSES[lens]) and "===== sample.jsonl =====" in p
    reviews = {"gpt_noise": {"candidates": []}, "claude": {"c": 1}}
    for angle in pr.ATTACK_ANGLES:
        a = pr.get_adversarial_prompt(angle, reviews, files)
        assert a.startswith(pr.ATTACK_ANGLES[angle])
        assert "===== review: gpt_noise =====" in a and "===== review: claude =====" in a
    instructions = drv.PREP_CLAUDE_INSTRUCTIONS.format(
        n_lenses=len(pr.LENSES), lenses="\n\n".join(f"- {v}" for v in pr.LENSES.values())
    )
    assert all(v in instructions for v in pr.LENSES.values())
    assert "review.json" in instructions and "diagnostics.json" in instructions
    brief = pr.get_brief("profile note", "setup note")
    assert "profile note" in brief and "setup note" in brief and "diagnostics.json" in brief
    assert set(pr.LENSES) == {"noise", "geometry", "validity", "encoder"}


def test_token_counts_with_a_cached_tokenizer() -> None:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("intfloat/e5-large-v2", local_files_only=True)
    except Exception:  # not cached on this machine
        pytest.skip("e5-large-v2 tokenizer not cached")

    def count(batch: list[str]) -> list[int]:
        return [len(x) for x in tok(batch, add_special_tokens=True)["input_ids"]]

    plain = pr.get_token_counts(["clean energy jobs"], count, "")
    prefixed = pr.get_token_counts(["clean energy jobs"], count, "query: ")
    assert prefixed[0] == plain[0] + 2  # "query" and ":"


@pytest.mark.parametrize("version", ["prep_review", "prep_review_v2"])
def test_committed_prep_files_carry_no_passage_text(version: str) -> None:
    folder = PREP.parent / version
    if not (folder / "profile.json").is_file():
        pytest.skip("preprocessing review not run")
    profile = json.loads((folder / "profile.json").read_text())
    assert "text" not in json.dumps(list(profile))
    assert "text" not in pd.read_csv(folder / "sample.csv").columns
    data = os.environ.get("REAP_DATA")
    sample = Path(data or "") / "call_pilot" / version / "packet" / "sample.jsonl"
    if not data or not sample.is_file():
        return
    names = ("prep_review", "prep_runs", "prep_review_v2", "prep_runs_v2", "prep_embed")
    committed = "".join(
        f.read_text(errors="ignore")
        for d in (PREP.parent / n for n in names)
        if d.is_dir()
        for f in d.rglob("*")
        if f.is_file()
    )
    for line in sample.read_text().splitlines():
        snippet = " ".join(json.loads(line)["text"].split()[:12])
        assert snippet not in committed, "passage text found in a committed file"


def _unit(rows: list[list[float]]) -> np.ndarray:
    a = np.asarray(rows, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def test_neighbors_skip_the_same_document_and_shares_against_chance() -> None:
    emb = _unit([[1, 0], [0.99, 0.1], [0.98, 0.2], [0, 1], [0.1, 0.99], [0.2, 0.98]])
    parents = ["a", "a", "b", "c", "c", "d"]
    nb = em.get_neighbors(emb, parents, k=2)
    assert 1 not in nb[0] and 0 not in nb[1]  # same document is never a neighbour
    assert nb[0][0] == 2  # nearest other-document passage
    source = ["x", "x", "x", "y", "y", "y"]
    share = em.get_neighbor_share(nb, source, parents, np.arange(6))
    # passage 0: other-document passages are 2 (x), 3, 4, 5 (y) -> baseline 1/4
    assert share["observed"] > share["baseline"] and share["n"] == 6
    one = em.get_neighbor_share(nb, source, parents, np.array([0]))
    assert one["baseline"] == pytest.approx(0.25)
    fams = [{"oil"}, {"oil"}, {"oil", "gas"}, {"solar"}, {"solar"}, {"gas"}]
    kw = em.get_keyword_share(nb, fams, parents, np.array([0]))
    assert kw["baseline"] == pytest.approx(0.25)  # only passage 2 shares a family
    assert em.get_neighbor_overlap(nb, nb) == 1.0


def test_embedding_cache_round_trip_and_mismatch(tmp_path: Path) -> None:
    spec = em.ENCODER_SPECS[0]
    texts = ["clean energy", "oil supply"]
    emb = _unit([[1, 2, 3], [3, 2, 1]])
    em.set_cached_embeddings(tmp_path, spec, texts, emb, {"seconds": 1.0})
    got = em.get_cached_embeddings(tmp_path, spec, texts)
    assert got is not None and np.allclose(got, emb)
    assert em.get_cached_embeddings(tmp_path, spec, ["clean energy", "gas"]) is None
    other = spec.model_copy(update={"prefix": "passage: "})
    assert em.get_cached_embeddings(tmp_path, other, texts) is None
    (tmp_path / spec.key / "embeddings.npy").write_bytes(b"tampered")
    assert em.get_cached_embeddings(tmp_path, spec, texts) is None
    assert em.get_texts_sha256(["ab", "c"]) != em.get_texts_sha256(["a", "bc"])


def test_openai_embeddings_batch_in_order_and_normalize() -> None:
    calls: list[list[str]] = []

    def create(model: str, input: list[str]) -> SimpleNamespace:
        calls.append(input)
        data = [
            SimpleNamespace(index=i, embedding=[float(len(t)), 1.0]) for i, t in enumerate(input)
        ][::-1]  # returned out of order
        return SimpleNamespace(data=data, model=model, usage=SimpleNamespace(prompt_tokens=3))

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    spec = next(s for s in em.ENCODER_SPECS if s.provider == "openai")
    emb, facts = em.get_openai_embeddings(client, spec, ["a", "bbb", "cc"], batch_size=2)
    assert len(calls) == 2 and facts["n_calls"] == 2 and facts["prompt_tokens"] == 6
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0)
    assert emb[1][0] > emb[2][0] > emb[0][0]  # rows follow the input order


def test_encoder_specs_are_unique_and_pinned() -> None:
    keys = [s.key for s in em.ENCODER_SPECS]
    assert len(keys) == len(set(keys))
    for s in em.ENCODER_SPECS:
        assert s.revision == "api" if s.provider == "openai" else len(s.revision) == 40


def test_flat_turns_split_on_inline_speaker_labels() -> None:
    from call_pilot import explore as ex

    text = (
        "﻿ Operator : Good morning, and welcome. Jane Roe : Thanks. Our solar sales rose. "
        "We expect more. John Q. Smith : Can you talk about oil prices? Jane Roe : Sure."
    )
    turns = ex.get_flat_turns(text)
    assert [t["speaker"] for t in turns] == ["Operator", "Jane Roe", "John Q. Smith", "Jane Roe"]
    assert turns[1]["text"] == "Thanks. Our solar sales rose. We expect more."


def test_fool_turns_drop_web_metadata_and_participant_list() -> None:
    from call_pilot import explore as ex

    text = (
        '"datePublished":"2024-07-30"}\nOperator:\nWelcome to the call.\nJane Roe:\n'
        "Our emissions fell.\nSecond paragraph on solar.\nCall participants:\nJane Roe\n--\nCEO"
    )
    turns = ex.get_fool_turns(text)
    assert [t["speaker"] for t in turns] == ["Operator", "Jane Roe"]
    assert turns[1]["text"] == "Our emissions fell.\nSecond paragraph on solar."


def test_turn_passages_skip_operator_and_need_a_keyword() -> None:
    from call_pilot import explore as ex
    from label_discovery.passages import ChunkingRule

    long = " ".join(["Our new solar plant cut emissions and lowered energy costs."] * 4)
    turns = [
        {"speaker": "Operator", "text": long},
        {"speaker": "Jane Roe", "text": long},
        {"speaker": "Jane Roe", "text": "Revenue grew in every region this quarter, " * 6},
    ]
    ps = ex.get_turn_passages("k1", "g1", "ACME", "fool_transcripts", turns, ChunkingRule())
    assert len(ps) == 1 and ps[0]["passage_id"] == "fool_transcripts|k1|t1|p0"
    assert ps[0]["parent"] == "g1" and ps[0]["stratum"] == "unknown"


def test_neighbor_table_observed_and_expected() -> None:
    from call_pilot import explore as ex

    nb = np.array([[1], [0], [3], [2]])
    table = ex.get_neighbor_table(nb, ["a", "a", "b", "b"], ["p", "q", "r", "s"])
    assert table["a"]["observed"] == {"a": 1.0, "b": 0.0}
    assert table["a"]["expected"]["a"] == pytest.approx(1 / 3, abs=1e-4)  # rounded to 4 places


def test_explore_quotas_are_cut_to_what_each_cell_can_give() -> None:
    q = drv.get_explore_quotas(8)
    assert q[("white_house", "obama")] == 2 and q[("sp500_call_turns", "analyst_question")] == 3
    df = pd.DataFrame(
        {
            "dataset": ["fool_transcripts"] * 5,
            "stratum": ["unknown"] * 5,
            "parent": ["a", "a", "a", "a", "b"],
        }
    )
    cut = drv.get_quota_capacity(df, {("fool_transcripts", "unknown"): 8}, cap=3)
    assert cut[("fool_transcripts", "unknown")] == 4


def test_fool_legacy_layout_uses_the_participant_list() -> None:
    from call_pilot import explore as ex

    text = (
        "Contents:\nPrepared Remarks\nQuestions and Answers\nCall Participants\n"
        "Prepared Remarks:\n\nOperator\nWelcome to the call.\n\n"
        "Jane Roe\n--\nChief Executive Officer\n"
        "\nOur emissions fell.\n\nSolar grew.\nQuestions & Answers:\n\nOperator\nFirst question.\n"
        "Sam Poe\n--\nBig Bank -- Analyst\n\nWhat about gas prices?\nJane Roe\n--\n"
        "Chief Executive Officer\n\nThey fell.\n\nCall participants:\nJane Roe\n--\n"
        "Chief Executive Officer\nSam Poe\n--\nBig Bank -- Analyst\n"
    )
    turns = ex.get_fool_turns(text)
    assert [(t["speaker"], t["section"]) for t in turns] == [
        ("Operator", "prepared"),
        ("Jane Roe", "prepared"),
        ("Operator", "qa"),
        ("Sam Poe", "qa"),
        ("Jane Roe", "qa"),
    ]
    assert turns[1]["text"] == "Our emissions fell.\n\nSolar grew."
    assert turns[3]["text"] == "What about gas prices?"


def test_eda_helpers() -> None:
    from call_pilot import explore as ex

    shares = ex.get_family_shares([{"oil"}, {"oil", "solar"}, {"solar"}], ["a", "a", "b"])
    assert shares["a"] == {"oil": 1.0, "solar": 0.5} and shares["b"]["oil"] == 0.0
    emb = _unit([[1, 0.1], [1, 0.3], [0.1, 1], [0.3, 1]])
    c = ex.get_centered(emb, ["x", "x", "y", "y"])
    assert np.allclose(np.linalg.norm(c, axis=1), 1.0)
    assert np.allclose(c[0], -c[1], atol=1e-6)  # two points of a group mirror its mean
    texts = ["solar solar solar panels"] * 5 + ["oil drilling rigs"] * 5
    words = ex.get_distinctive_words(texts, np.array([True] * 5 + [False] * 5), top=2)
    assert words[0] == "solar"
    comp = ex.get_composition(["a", "b", "b", "c"], np.array([0, 1, 2]))
    assert list(comp) == ["b", "a"] and comp["b"] == pytest.approx(0.667)


def test_report_is_built_from_committed_results_without_passage_text() -> None:
    from call_pilot.report import get_report_html

    base = PREP.parent
    paths = [
        base / "embed_explore" / "pilot" / "neighbors.json",
        base / "embed_eda" / "pilot" / "eda.json",
        base / "prep_embed" / "diagnostics.json",
    ]
    if not all(p.is_file() for p in paths):
        pytest.skip("exploration results not present")
    explore, eda, cand = (json.loads(p.read_text()) for p in paths)
    page = get_report_html(explore, eda, cand, {"fig.png": "a figure"})
    assert page.count("<table>") >= 6 and '<img src="fig.png"' in page
    data = os.environ.get("REAP_DATA")
    text = Path(data or "") / "call_pilot" / "embed_explore" / "pilot" / "passages.jsonl"
    if data and text.is_file():
        for line in text.read_text().splitlines():
            snippet = " ".join(json.loads(line)["text"].split()[:10])
            assert snippet not in page
