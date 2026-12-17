"""Compare the lists that steered the sampling of passages with the terms other studies use
(Chapter 2 case study of US presidents and S&P 500 companies).

How the sample was drawn (``run_env_coding.py``, tranche ``floor``): in the sampled documents,
every passage that a list found was taken from earnings calls and presidential documents, a
fifth of such passages from sustainability reports, and one in twenty of the passages that
nothing found. A passage was found when one of the four vocabulary lists of the vocabulary pilot
matched it, or when the passage table already carried a route for it: the first keyword list,
the wider climate and energy list, the other-environment list, or a place next to a passage
that the first keyword list matched. A language model then applied the codebook to every sampled
passage, and estimates weight each passage by its recorded probability of being sampled.

This script takes a list of terms that other studies use for climate and environmental language
(``inputs/terms_from_other_studies.csv`` in the output folder) and reports, for each term, how
many passages of the sampled documents contain it, how many of those the sampling rule found
and which list found them, and how the codebook coded the sampled ones. It also counts what the
sampling rule did not find: the sampled passages that nothing found and that the codebook coded
environmental. It matches text and tabulates saved codes: it runs no model, draws no sample and
fits no map.

How an outside term is matched (``get_term_pattern``): upper and lower case are the same, except
for an acronym of two to six capital letters; a term starts and ends on a word boundary; spaces,
hyphens and commas between its words are interchangeable; the last word may take a plural ending;
text in parentheses is optional. The bigrams of one source are printed in a reduced form ("global
warm" for "global warming"), with small words such as "the" left out; for those, each word may
take any ending (a final "e" may give way to "ing" or "ed", a final "y" to "ies" or "ied") and
up to three small words may sit between the two words. This is an approximation of the form
the source reduced its text to, not a reconstruction of it.

Subcommands (``all`` runs every one in this order):
- ``match``: reads the text of the sampled documents from the local passage table, finds every
  outside term and each of the four lists in every passage, and checks that the result
  reproduces the saved draw (the number of passages found in each source and term, and whether
  each sampled passage was found). Writes counts by term, one row of flags per sampled passage,
  and one row of counts per document; no text.
- ``tables``: the comparison tables, from the files ``match`` wrote, the saved sample and its
  codes, the company passages eligible for projection onto the presidential reference map, the
  units of that map, and the earlier check of the codes by a second reader.
- ``record``: ``record.json``, with the SHA-256 of every input and output.

Side effects: ``match`` reads ``$REAP_DATA/case3_rebuild/table/passages.parquet`` and forks worker
processes; every step writes ``results/chapter2_case3_vocabulary_check/`` (ids, counts and
shares; no text).
Seed: position 99 of ``seeds/analysis_seed_manifest_v2.json`` (resampling of documents, and of
companies for the change between two terms).

Exports: ``get_term_pattern``, ``get_needles``, ``get_outside_terms``, ``get_how_found``,
``get_upper_bound``, ``get_weighted_interval``, ``get_matchers``, ``get_lists_matching``,
``get_coded``, ``get_rows_of_passages``, ``get_term_table``, ``get_term_cell_table``,
``get_nothing_found_table``, ``get_how_found_table``, ``get_environmental_nothing_found``,
``get_outside_list_table``, ``get_change_table``, ``get_eligible_table``,
``get_reference_table``,
``get_two_reader_table``, ``main``.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_env_lexicon_pilot as lex  # noqa: E402
from case3_rebuild import candidates as cd  # noqa: E402
from chapter2_additions import reference as rf  # noqa: E402
from label_discovery import passages as lp  # noqa: E402
from source_combinations import records as rc  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CP = REPO / "results/corporate_presidential"
FLOOR = CP / "env_coding/floor"
OUT = REPO / "results/chapter2_case3_vocabulary_check"
TERMS_IN = OUT / "inputs/terms_from_other_studies.csv"
LISTS = CP / "env_lexicon/pilot/lists"
SAMPLE = FLOOR / "sample_ids.csv"
CODES = FLOOR / "codes.csv"
DOCUMENTS = FLOOR / "documents.csv"
FRAME = FLOOR / "frame_selected_documents.csv"
SEED_MANIFEST = REPO / "seeds/analysis_seed_manifest_v2.json"
ELIGIBLE = REPO / "results/chapter2_case3_by_source/eligible_passages_voted.csv.gz"
REFERENCE = CP / "case3_rebuild/speech_map" / rf.NAME / "sample.csv"
CHECK_SAMPLE = CP / "env_coding/tranche1/checks/check_sample_ids.csv"
CHECK_SECOND_READER = CP / "env_coding/tranche1/checks/codes_sol.csv"
PASSAGE_TABLE = "case3_rebuild/table/passages.parquet"  # under $REAP_DATA: holds the text
STATUS = "results/corporate_presidential/case3_rebuild/benchmark/STATUS.md"

TERM_COUNTS = "term_counts_in_sampled_documents.csv"
SAMPLED_FLAGS = "sampled_passages_matched.csv.gz"
DOCUMENT_COUNTS = "documents_and_outside_lists.csv.gz"
TERM_TABLE = "outside_terms_and_our_lists.csv"
TERM_CELLS = "outside_terms_by_source_and_term.csv"
NOTHING_FOUND = "passages_nothing_found.csv"
ENV_NOTHING_FOUND = "environmental_passages_nothing_found.csv"
HOW_FOUND = "how_passages_were_found.csv"
OUTSIDE_LISTS = "outside_lists_by_source_and_term.csv"
OUTSIDE_LIST_CHANGES = "outside_lists_change_same_companies.csv"
ELIGIBLE_BY_WAY = "eligible_company_passages_by_how_found.csv"
REFERENCE_BY_WAY = "presidential_reference_units_by_how_found.csv"
TWO_READERS = "two_readers_on_passages_nothing_found.csv"

SEED_POSITION = 99
RESAMPLES = 2000
LEVEL = 0.95
WORKERS = 10
PARTS = ["calls", "reports", "pres_speech", "pres_written"]
PART_NAMES = {
    "calls": "Earnings calls",
    "reports": "Sustainability reports",
    "pres_speech": "Presidential speech",
    "pres_written": "Presidential written documents",
}
TERMS = ["obama", "trump_1", "biden", "trump_2"]
COMPANY_PARTS = ["calls", "reports"]
GROUPS = {
    "calls_prepared": "calls",
    "calls_answers": "calls",
    "calls_questions": "calls",
    "reports": "reports",
    "pres_speech": "pres_speech",
    "pres_written": "pres_written",
}
# The four vocabulary lists of the pilot, by file stem, under the plain names used in the tables.
FOUR_LISTS = {
    "claude_knowledge_inline": "list_from_knowledge_1",
    "claude_backwards_inline": "list_from_passages_1",
    "gpt_knowledge_gpt-6.2-sol_high_20261122T230618": "list_from_knowledge_2",
    "gpt_backwards_gpt-6.2-sol_high_20261122T230602": "list_from_passages_2",
}
EARLIER_LISTS = {
    "kw": "first_keyword_list",
    "wide_ce": "wider_list",
    "wide_env": "other_environment_list",
}
LIST_COLUMNS = [*FOUR_LISTS.values(), *EARLIER_LISTS.values()]
# How a passage was found; the six ways are exclusive and cover every passage.
WAYS = [
    "four lists and an earlier list",
    "four lists only",
    "four lists and next to a keyword match",
    "an earlier list only",
    "next to a keyword match only",
    "nothing",
]
NOTHING = "nothing"
FOUND_SUFFIX = " | found"  # column of a document's passages with a term of a list that were found
ALL_TERMS = "all terms"
ALL_SOURCES = "all sources"
READINGS = [
    "not in the sampled documents",
    "every passage with the term was found",
    "some passages with the term were not found",
]
REDUCED_NOTE = "printed in reduced form"
# Lists whose terms are printed in a reduced form, with small words left out.
REDUCED_FORM = "bigram"
SMALL_WORDS = (
    "a an the of in to for and or our its their on at by with from that this these those is are "
    "was were be as we us it"
).split()
TERM_COLUMNS = [
    "term",
    "list",
    "kind",
    "source",
    "text_studied",
    "period_studied",
    "where_in_source",
    "note",
]


def get_term_pattern(term: str, reduced: bool) -> str:
    """The regular expression that finds one outside term in a passage. Pure.

    ``term`` is the term as printed in its source; ``reduced`` says that the source prints it in
    a reduced form with small words left out. The rules are those of the module docstring.
    Raises ValueError for an empty term.
    """
    text = term.strip()
    if not text:
        raise ValueError("an outside term is empty")
    letters = re.sub(r"[^A-Za-z]", "", text)
    acronym = 2 <= len(letters) <= 6 and letters.isupper()
    gap = r"[\s\-,]+"
    if reduced:
        gap = rf"(?:[\s\-,]+(?:{'|'.join(SMALL_WORDS)})){{0,3}}[\s\-,]+"
    tokens = re.findall(r"\(([^)]*)\)|([^\s\-()]+)", text.replace("&", " & ").replace("°", " ° "))
    words = [w.strip(",") for _, w in tokens if w.strip(",")]
    body, seen = "", 0
    for inside, word in tokens:
        core = word.strip(",")
        if core:
            seen += 1
            if core == "&":
                piece = "(?:&|and)"
            elif core == "°":
                piece = "°"
            elif reduced:
                piece = re.escape(core) + r"\w*"
                if len(core) > 3 and core[-1] == "e":
                    piece = re.escape(core[:-1]) + r"(?:e\w*|ing|ed)"
                if len(core) > 3 and core[-1] == "y":
                    piece = re.escape(core[:-1]) + r"(?:y\w*|ies|ied)"
            elif seen == len(words) and not acronym and core[-1].isalpha():
                piece = re.escape(core) + "(?:e?s)?"
            else:
                piece = re.escape(core)
            if not body:
                body = piece
            elif "°" in (core, words[seen - 2]):
                body += r"\s?" + piece
            else:
                body += gap + piece
        elif inside in ("s", "es"):
            body += f"(?:{inside})?"
        elif inside.strip():
            inner = [re.escape(x.strip(",")) for x in re.split(r"[\s\-]+", inside) if x.strip(",")]
            body += "(?:" + gap + r"\(?" + gap.join(inner) + r"\)?" + ")?"
    start, end = r"(?<!\w)", "" if reduced else r"(?!\w)"
    return f"(?-i:{start}{body}{end})" if acronym else f"(?i:{start}{body}{end})"


def get_needles(term: str, reduced: bool) -> tuple[list[str], bool]:
    """Strings that every passage containing the term must hold, and whether case matters. Pure.

    Used to skip passages before the regular expression runs. Output: the needles (lower case
    unless case matters) and a flag that is true for an acronym.
    """
    text = term.strip()
    letters = re.sub(r"[^A-Za-z]", "", text)
    acronym = 2 <= len(letters) <= 6 and letters.isupper()
    plain = re.sub(r"\([^)]*\)", " ", text)
    words = [w.strip(",") for w in re.split(r"[\s\-&°]+", plain) if w.strip(",")]
    if reduced:
        words = [w[:-1] if len(w) > 3 and w[-1] in "ey" else w for w in words]
    return (words if acronym else [w.lower() for w in words]), acronym


def get_outside_terms(path: Path = TERMS_IN) -> pd.DataFrame:
    """The outside terms, one row per term of each source, with the pattern that finds each.

    Reads the file. Adds ``row`` (1 for the first term), ``reduced``, ``pattern`` and
    ``outside_list`` (source and list, the key of a list). Raises ValueError if a column is
    missing or a term is empty.
    """
    terms = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in TERM_COLUMNS if c not in terms.columns]
    if missing:
        raise ValueError(f"the outside term list lacks the columns {missing}")
    reduced = [REDUCED_FORM in name for name in terms["list"]]
    patterns = [get_term_pattern(t, r) for t, r in zip(terms["term"], reduced)]
    short = [s.split(" (")[0].split(",")[0] for s in terms["source"]]
    keys = [f"{s}: {name}" for s, name in zip(short, terms["list"])]
    return terms.assign(
        row=np.arange(1, len(terms) + 1), reduced=reduced, pattern=patterns, outside_list=keys
    )


def get_how_found(four: np.ndarray, earlier: np.ndarray, routed: np.ndarray) -> np.ndarray:
    """The way each passage was found, one of ``WAYS``. Pure.

    ``four``: one of the four lists matched; ``earlier``: one of the three earlier lists
    matched; ``routed``: the passage table carried a route (an earlier list, or a place next
    to a passage that the first keyword list matched). Raises ValueError if an earlier list
    matched a passage without a route.
    """
    if bool((earlier & ~routed).any()):
        raise ValueError("an earlier list matched a passage that has no route")
    near = routed & ~earlier
    way = np.full(len(four), NOTHING, dtype=object)
    way[four & earlier] = WAYS[0]
    way[four & ~earlier & ~near] = WAYS[1]
    way[four & near] = WAYS[2]
    way[~four & earlier] = WAYS[3]
    way[~four & near] = WAYS[4]
    return way


def get_upper_bound(found: int, n: int, level: float = LEVEL) -> float:
    """One-sided upper bound of a share from ``found`` in ``n`` independent draws (exact
    binomial, Clopper-Pearson). Pure. Raises ValueError when ``n`` is zero."""
    from scipy.stats import beta

    if n <= 0:
        raise ValueError("no draw to bound")
    if found >= n:
        return 1.0
    return float(beta.ppf(level, found + 1, n - found))


def get_weighted_interval(
    numerator: np.ndarray,
    denominator: np.ndarray,
    groups: np.ndarray,
    seed: int,
    resamples: int = RESAMPLES,
    level: float = LEVEL,
) -> tuple[float, float, float]:
    """A ratio of two weighted sums and its interval from resampling whole groups. Pure.

    ``numerator`` and ``denominator`` hold one weighted value per row; ``groups`` names the
    document of each row. Output: the ratio, and the percentile interval over ``resamples``
    draws of the documents with replacement. A draw whose denominator is zero is drawn again.
    Raises ValueError when the denominator is zero.
    """
    total = float(denominator.sum())
    if total <= 0:
        raise ValueError("there is nothing to take a share of")
    codes, _ = pd.factorize(groups)
    k = int(codes.max()) + 1
    num = np.bincount(codes, weights=numerator, minlength=k)
    den = np.bincount(codes, weights=denominator, minlength=k)
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    done = 0
    while done < resamples:
        pick = rng.integers(0, k, size=(resamples - done, k))
        d = den[pick].sum(axis=1)
        ok = d > 0
        got = int(ok.sum())
        draws[done : done + got] = num[pick].sum(axis=1)[ok] / d[ok]
        done += got
    tail = (1 - level) / 2
    low, high = np.quantile(draws, [tail, 1 - tail])
    return float(numerator.sum()) / total, float(low), float(high)


_TEXTS: list[str] = []
_LOWER: list[str] = []


def _text(frame: pd.DataFrame, column: str) -> np.ndarray:
    """One column as an array of strings."""
    return frame[column].to_numpy().astype(str)


def _flag(frame: pd.DataFrame, column: str) -> np.ndarray:
    """One column as an array of true and false."""
    return frame[column].to_numpy().astype(bool)


def _number(frame: pd.DataFrame, column: str) -> np.ndarray:
    """One column as an array of numbers."""
    return frame[column].to_numpy().astype(float)


def _where(frame: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    """The rows of a frame where ``mask`` holds, as a new frame."""
    return pd.DataFrame(frame.loc[mask]).reset_index(drop=True)


def _get_term_hits(job: tuple[str, list[str], bool]) -> np.ndarray:
    """Indices of the passages that contain one outside term. Reads the module's texts."""
    pattern, needles, cased = job
    rx = re.compile(pattern)
    pool = _TEXTS if cased else _LOWER
    return np.array(
        [i for i, t in enumerate(pool) if all(n in t for n in needles) and rx.search(_TEXTS[i])],
        dtype=np.int64,
    )


def _get_list_hits(job: tuple[dict[str, Any], int, int]) -> np.ndarray:
    """Whether one of our lists matches each passage of a slice. Reads the module's texts."""
    spec, start, stop = job
    rx = re.compile(spec["simple"]) if spec["simple"] else None
    pairs = [(re.compile(a), re.compile(b)) for a, b in spec["pairs"]]
    out = np.zeros(stop - start, dtype=bool)
    for j, t in enumerate(_TEXTS[start:stop]):
        hit = bool(rx and rx.search(t))
        if not hit:
            hit = any(a.search(t) and b.search(t) for a, b in pairs)
        out[j] = hit
    return out


def _get_frame(data: Path) -> pd.DataFrame:
    """The passages of the sampled documents, with their text. Reads the local passage table
    and the committed list of sampled documents. Raises ValueError if a sampled document has no
    passage."""
    import pyarrow.parquet as pq

    docs = pd.read_csv(DOCUMENTS)
    parents = sorted(set(_text(docs, "parent").tolist()))
    cols = ["id", "group", "parent", "term", "year", "route", "kw", "wide_ce", "wide_env", "text"]
    table = pq.read_table(data / PASSAGE_TABLE, columns=cols, filters=[("parent", "in", parents)])
    p = pd.DataFrame(table.to_pandas())
    p = _where(p, np.isin(_text(p, "group"), list(GROUPS)))
    info = pd.DataFrame(docs[["parent", "part", "owner", "doc_p"]])
    p = pd.DataFrame(p.merge(info, on="parent", validate="many_to_one"))
    if set(parents) - set(_text(p, "parent").tolist()):
        raise ValueError("a sampled document has no passage in the local passage table")
    return p


def _write(frame: pd.DataFrame, name: str) -> Path:
    """Write one table atomically. Side effect: writes a file under ``OUT``."""
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + ".tmp")
    packed: Any = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
    frame.to_csv(tmp, index=False, compression=packed)
    tmp.replace(OUT / name)
    return OUT / name


def _check_against_the_draw(
    part: np.ndarray, term: np.ndarray, ids: np.ndarray, found: np.ndarray
) -> np.ndarray:
    """Stop unless the passages found now are those the draw found. Reads two committed files.

    Checks, for every source and presidential term, the number of passages of the sampled
    documents and the number found; and for every sampled passage, whether it was found.
    Output: the position of each sampled passage among the passages of the sampled documents.
    """
    saved = pd.read_csv(FRAME)
    cells = set(zip(_text(saved, "part").tolist(), _text(saved, "term").tolist()))
    if cells != set(zip(part.tolist(), term.tolist())):
        raise SystemExit("the sources and terms of the sampled documents differ from the draw")
    for r in saved.to_dict("records"):
        here = (part == r["part"]) & (term == r["term"])
        if int(here.sum()) != int(r["passages"]):
            raise SystemExit(
                "the sampled documents hold a different number of passages than the draw"
            )
        if int(found[here].sum()) != int(r["matched"]):
            raise SystemExit(
                "the lists find a different number of passages than they did in the draw"
            )
    sample = pd.read_csv(SAMPLE)
    at = {i: n for n, i in enumerate(ids.tolist())}
    sampled_ids = _text(sample, "id").tolist()
    if any(i not in at for i in sampled_ids):
        raise SystemExit("a sampled passage is missing from the sampled documents")
    rows = np.array([at[i] for i in sampled_ids], dtype=np.int64)
    if bool((found[rows] != _flag(sample, "matched")).any()):
        raise SystemExit("a sampled passage is found now and was not in the draw, or the reverse")
    return rows


def run_match() -> list[Path]:
    """Find the outside terms and our lists in the sampled documents. Side effects: reads the
    local passage table, forks worker processes, writes three committed files (no text).
    Stops if the result does not reproduce the saved draw."""
    global _TEXTS, _LOWER
    if "REAP_DATA" not in os.environ:
        raise SystemExit("REAP_DATA is not set; the text of the passages is local")
    data = Path(os.environ["REAP_DATA"]).expanduser()
    terms = get_outside_terms()
    p = _get_frame(data)
    _TEXTS = [str(t) for t in p["text"].fillna("").tolist()]
    _LOWER = [t.lower() for t in _TEXTS]
    n = len(p)

    lists = lex.get_lists(sorted(LISTS.glob("*.json")))
    if sorted(lists) != sorted(FOUR_LISTS):
        raise SystemExit("the vocabulary lists on disk are not the four of the draw")
    size = 2000
    slices = [(a, min(a + size, n)) for a in range(0, n, size)]
    reduced = _flag(terms, "reduced").tolist()
    jobs = [
        (pattern, *get_needles(term, r))
        for term, r, pattern in zip(
            _text(terms, "term").tolist(), reduced, _text(terms, "pattern").tolist()
        )
    ]
    flags: dict[str, np.ndarray] = {}
    with mp.get_context("fork").Pool(WORKERS) as pool:
        hits = pool.map(_get_term_hits, jobs, chunksize=4)
        for stem, name in FOUR_LISTS.items():
            spec = lex.get_spec(lex.get_list_terms(lists[stem]))
            parts = pool.map(_get_list_hits, [(spec, a, b) for a, b in slices], chunksize=1)
            flags[name] = np.concatenate(parts)
    four = np.logical_or.reduce(list(flags.values()))
    routed = _text(p, "route") != "no_route"
    found = routed | four
    part, term, ids = _text(p, "part"), _text(p, "term"), _text(p, "id")
    rows = _check_against_the_draw(part, term, ids, found)

    for col, name in EARLIER_LISTS.items():
        flags[name] = _flag(p, col)
    earlier = np.logical_or.reduce([flags[name] for name in EARLIER_LISTS.values()])
    measured = {"found": found, "four_lists": four, **{c: flags[c] for c in LIST_COLUMNS}}
    cell = np.array([PARTS.index(a) * len(TERMS) + TERMS.index(b) for a, b in zip(part, term)])
    n_cells = len(PARTS) * len(TERMS)
    counts: list[dict[str, Any]] = []
    for row, idx in zip(terms["row"].tolist(), hits):
        passages = np.bincount(cell[idx], minlength=n_cells)
        sums = {
            c: np.bincount(cell[idx], weights=v[idx].astype(float), minlength=n_cells)
            for c, v in measured.items()
        }
        for k in np.flatnonzero(passages).tolist():
            rec: dict[str, Any] = {
                "row": int(row),
                "part": PARTS[k // len(TERMS)],
                "term": TERMS[k % len(TERMS)],
                "passages": int(passages[k]),
            }
            rec.update({c: int(v[k]) for c, v in sums.items()})
            counts.append(rec)
    out = [_write(pd.DataFrame(counts), TERM_COUNTS)]

    in_passage: dict[int, list[int]] = {}
    for row, idx in zip(terms["row"].tolist(), hits):
        for i in idx.tolist():
            in_passage.setdefault(i, []).append(int(row))
    sampled: dict[str, Any] = {"id": ids[rows]}
    for name in LIST_COLUMNS:
        sampled[name] = flags[name][rows].astype(int)
    sampled["outside_rows"] = [
        ";".join(str(r) for r in in_passage.get(i, [])) for i in rows.tolist()
    ]
    out.append(_write(pd.DataFrame(sampled), SAMPLED_FLAGS))

    way = get_how_found(four, earlier, routed)
    names, doc = np.unique(_text(p, "parent"), return_inverse=True)
    per_doc: dict[str, np.ndarray] = {
        "passages": np.bincount(doc, minlength=len(names)),
        "found": np.bincount(doc, weights=found.astype(float), minlength=len(names)).astype(int),
    }
    for w in WAYS:
        per_doc[w] = np.bincount(
            doc, weights=(way == w).astype(float), minlength=len(names)
        ).astype(int)
    keys = _text(terms, "outside_list").tolist()
    for key in dict.fromkeys(keys):
        has = np.zeros(n, dtype=bool)
        for idx, k in zip(hits, keys):
            if k == key:
                has[idx] = True
        per_doc[key] = np.bincount(doc, weights=has.astype(float), minlength=len(names)).astype(int)
        per_doc[key + FOUND_SUFFIX] = np.bincount(
            doc, weights=(has & found).astype(float), minlength=len(names)
        ).astype(int)
    counted = pd.DataFrame({"parent": names, **per_doc})
    info = pd.DataFrame(pd.read_csv(DOCUMENTS)[["parent", "part", "owner", "term", "doc_p"]])
    docs = pd.DataFrame(info.merge(counted, on="parent", validate="one_to_one"))
    if len(docs) != len(info):
        raise SystemExit("a sampled document has no passage")
    out.append(_write(docs, DOCUMENT_COUNTS))
    return out


Matcher = tuple[re.Pattern[str] | None, list[tuple[re.Pattern[str], re.Pattern[str]]]]


def get_matchers(lists: dict[str, lex.TermList]) -> dict[str, Matcher]:
    """The four vocabulary lists compiled for matching, under their plain names. Pure.

    ``lists``: the lists by file stem. A matcher is the pattern of every plain term and the
    pairs of patterns of every proximity rule, as the draw matched them.
    """
    out: dict[str, Matcher] = {}
    for stem, name in FOUR_LISTS.items():
        spec = lex.get_spec(lex.get_list_terms(lists[stem]))
        simple = re.compile(spec["simple"]) if spec["simple"] else None
        out[name] = (simple, [(re.compile(a), re.compile(b)) for a, b in spec["pairs"]])
    return out


def get_lists_matching(text: str, matchers: dict[str, Matcher]) -> str:
    """The names of our lists that match a text, joined by '; ' (empty when none does). Pure.

    ``matchers``: ``get_matchers``. The three earlier lists are matched with the patterns of
    the scripts that built the passage table.
    """
    names = []
    for name, (simple, pairs) in matchers.items():
        if (simple and simple.search(text)) or any(
            a.search(text) and b.search(text) for a, b in pairs
        ):
            names.append(name)
    if lp.get_keyword_matches(text):
        names.append(EARLIER_LISTS["kw"])
    wide = cd.get_wide_matches(text)
    if any(w[0] in "ce" for w in wide):
        names.append(EARLIER_LISTS["wide_ce"])
    if any(w[0] == "o" for w in wide):
        names.append(EARLIER_LISTS["wide_env"])
    return "; ".join(names)


def get_coded(repo: Path = REPO) -> pd.DataFrame:
    """The saved sample with its codes, the flags that ``match`` wrote, the way each passage
    was found (``way``) and its weight. Reads committed files. Raises ValueError if the files
    do not hold the same passages, or if the flags do not reproduce which passages were found."""
    out = repo / OUT.relative_to(REPO)
    sample = pd.read_csv(repo / SAMPLE.relative_to(REPO))
    codes = pd.DataFrame(
        pd.read_csv(repo / CODES.relative_to(REPO))[["id", "environmental", "subtopics"]]
    )
    flags = pd.read_csv(out / SAMPLED_FLAGS, dtype={"outside_rows": str}, keep_default_na=False)
    if not (len(sample) == len(codes) == len(flags)):
        raise ValueError("the sample, its codes and its flags differ in length")
    d = pd.DataFrame(sample.merge(codes, on="id", validate="one_to_one"))
    d = pd.DataFrame(d.merge(flags, on="id", validate="one_to_one"))
    if len(d) != len(sample):
        raise ValueError("the sample, its codes and its flags hold different passages")
    four = np.logical_or.reduce([_flag(d, c) for c in FOUR_LISTS.values()])
    earlier = np.logical_or.reduce([_flag(d, c) for c in EARLIER_LISTS.values()])
    routed = _text(d, "route") != "no_route"
    if bool(((routed | four) != _flag(d, "matched")).any()):
        raise ValueError("the flags do not reproduce which sampled passages were found")
    way = get_how_found(four, earlier, routed)
    return d.assign(four_lists=four, way=way, weight=1.0 / _number(d, "incl_p"))


def get_rows_of_passages(coded: pd.DataFrame) -> list[list[int]]:
    """For each sampled passage, the rows of the outside terms it contains. Pure."""
    return [
        [int(r) for r in rows.split(";") if r] for rows in _text(coded, "outside_rows").tolist()
    ]


def get_term_table(
    terms: pd.DataFrame, counts: pd.DataFrame, coded: pd.DataFrame, on_a_list: list[str]
) -> pd.DataFrame:
    """One row per outside term: where it occurs in the sampled documents, how much of that our
    lists found, and how the codebook coded the sampled passages that contain it. Pure.

    ``terms``: ``get_outside_terms``; ``counts``: the counts by term, source and presidential
    term that ``match`` wrote; ``coded``: ``get_coded``; ``on_a_list``: for each term, the
    lists that match its wording as printed.
    """
    measures = ["passages", "found", "four_lists", *LIST_COLUMNS]
    n_rows = len(terms)
    row_of = (_number(counts, "row") - 1).astype(int)
    total = {m: np.bincount(row_of, weights=_number(counts, m), minlength=n_rows) for m in measures}
    part_of = _text(counts, "part")
    by_part = {
        part: np.bincount(
            row_of[part_of == part],
            weights=_number(counts, "passages")[part_of == part],
            minlength=n_rows,
        )
        for part in PARTS
    }
    env, missed = _flag(coded, "environmental"), ~_flag(coded, "matched")
    sampled = np.zeros((4, n_rows), dtype=int)
    for i, rows in enumerate(get_rows_of_passages(coded)):
        for r in rows:
            sampled[0, r - 1] += 1
            sampled[1, r - 1] += int(env[i])
            sampled[2, r - 1] += int(missed[i])
            sampled[3, r - 1] += int(env[i] and missed[i])
    out = []
    for i, r in enumerate(terms.to_dict("records")):
        rec: dict[str, Any] = {"row": int(r["row"])}
        rec.update({c: r[c] for c in TERM_COLUMNS[:4]})
        n = int(total["passages"][i])
        found = int(total["found"][i])
        if n == 0:
            rec["reading"] = READINGS[0]
        elif found == n:
            rec["reading"] = READINGS[1]
        else:
            rec["reading"] = READINGS[2]
        rec.update(passages=n, found=found, nothing_found=n - found)
        rec.update({part: int(by_part[part][i]) for part in PARTS})
        rec.update({m: int(total[m][i]) for m in ["four_lists", *LIST_COLUMNS]})
        rec.update(
            sampled=int(sampled[0, i]),
            coded_environmental=int(sampled[1, i]),
            nothing_found_sampled=int(sampled[2, i]),
            nothing_found_coded_environmental=int(sampled[3, i]),
        )
        rec["on_a_list_as_printed"] = REDUCED_NOTE if r["reduced"] else (on_a_list[i] or "none")
        rec["pattern"] = r["pattern"]
        out.append(rec)
    return pd.DataFrame(out)


def get_term_cell_table(
    terms: pd.DataFrame, counts: pd.DataFrame, coded: pd.DataFrame, docs: pd.DataFrame
) -> pd.DataFrame:
    """One row per outside term, source and presidential term in which the term occurs: the
    passages with the term in the sampled documents, per 1,000 passages of those documents,
    and the sampled passages with the term and how the codebook coded them. Pure.

    ``terms``: ``get_outside_terms``; ``counts``: the counts that ``match`` wrote; ``coded``:
    ``get_coded``; ``docs``: the counts by document that ``match`` wrote. Counts are not
    weighted: they describe the sampled documents.
    """
    d_part, d_term, d_passages = _text(docs, "part"), _text(docs, "term"), _number(docs, "passages")
    size = {
        (a, b): float(d_passages[(d_part == a) & (d_term == b)].sum()) for a in PARTS for b in TERMS
    }
    env, missed = _flag(coded, "environmental"), ~_flag(coded, "matched")
    c_part, c_term = _text(coded, "part").tolist(), _text(coded, "term").tolist()
    sampled: dict[tuple[int, str, str], list[int]] = {}
    for i, rows in enumerate(get_rows_of_passages(coded)):
        for r in rows:
            cell = sampled.setdefault((r, c_part[i], c_term[i]), [0, 0, 0, 0])
            cell[0] += 1
            cell[1] += int(env[i])
            cell[2] += int(missed[i])
            cell[3] += int(env[i] and missed[i])
    name = dict(zip(terms["row"].tolist(), _text(terms, "term").tolist()))
    key = dict(zip(terms["row"].tolist(), _text(terms, "outside_list").tolist()))
    out = []
    for r in counts.to_dict("records"):
        row, part, term = int(r["row"]), str(r["part"]), str(r["term"])
        got = sampled.get((row, part, term), [0, 0, 0, 0])
        out.append(
            {
                "row": row,
                "term": name[row],
                "outside_list": key[row],
                "part": part,
                "presidential_term": term,
                "passages": int(r["passages"]),
                "found": int(r["found"]),
                "per_1000_passages": round(1000 * int(r["passages"]) / size[(part, term)], 3),
                "sampled": got[0],
                "coded_environmental": got[1],
                "nothing_found_sampled": got[2],
                "nothing_found_coded_environmental": got[3],
            }
        )
    table = pd.DataFrame(out)
    place = np.array(
        [
            PARTS.index(a) * len(TERMS) + TERMS.index(b)
            for a, b in zip(_text(table, "part"), _text(table, "presidential_term"))
        ]
    )
    order = np.argsort(_number(table, "row") * 100 + place, kind="stable")
    return pd.DataFrame(table.iloc[order]).reset_index(drop=True)


def get_nothing_found_table(coded: pd.DataFrame, docs: pd.DataFrame) -> pd.DataFrame:
    """By source and presidential term: the passages that nothing found, and how many of the
    sampled ones the codebook coded environmental. Pure.

    ``coded``: ``get_coded``; ``docs``: the counts by document that ``match`` wrote. The share
    of all passages weights each document by the inverse of its recorded probability of being
    sampled. The upper bound treats the sampled passages that nothing found as independent
    draws.
    """
    d_part, d_term = _text(docs, "part"), _text(docs, "term")
    d_weight = 1.0 / _number(docs, "doc_p")
    d_passages, d_nothing = _number(docs, "passages"), _number(docs, NOTHING)
    c_part, c_term = _text(coded, "part"), _text(coded, "term")
    env, missed = _flag(coded, "environmental"), ~_flag(coded, "matched")
    weight = _number(coded, "weight")
    out = []
    for part in PARTS:
        for term in [*TERMS, ALL_TERMS]:
            dm = (d_part == part) & ((d_term == term) | (term == ALL_TERMS))
            cm = (c_part == part) & ((c_term == term) | (term == ALL_TERMS))
            share = float((d_weight * d_nothing)[dm].sum() / (d_weight * d_passages)[dm].sum())
            n, k = int((cm & missed).sum()), int((cm & missed & env).sum())
            upper = get_upper_bound(k, n)
            out.append(
                {
                    "part": part,
                    "term": term,
                    "documents": int(dm.sum()),
                    "passages": int(d_passages[dm].sum()),
                    "nothing_found": int(d_nothing[dm].sum()),
                    "nothing_found_share_of_all_passages": round(share, 5),
                    "nothing_found_sampled": n,
                    "coded_environmental": k,
                    "environmental_rate": round(k / n, 5),
                    "environmental_rate_upper95": round(upper, 5),
                    "points_of_all_passages": round(100 * share * k / n, 3),
                    "points_of_all_passages_upper95": round(100 * share * upper, 3),
                    "environmental_sampled": int((cm & env).sum()),
                    "share_of_environmental_passages_nothing_found": round(
                        float(weight[cm & env & missed].sum() / weight[cm & env].sum()), 5
                    ),
                }
            )
    return pd.DataFrame(out)


def get_how_found_table(coded: pd.DataFrame, docs: pd.DataFrame) -> pd.DataFrame:
    """By source: the passages of the sampled documents by the way they were found, and the
    sampled and environmental passages of each way. Pure. ``coded``: ``get_coded``; ``docs``:
    the counts by document that ``match`` wrote."""
    d_part, c_part = _text(docs, "part"), _text(coded, "part")
    way, env, weight = _text(coded, "way"), _flag(coded, "environmental"), _number(coded, "weight")
    out = []
    for part in [*PARTS, ALL_SOURCES]:
        dm = (d_part == part) | (part == ALL_SOURCES)
        cm = (c_part == part) | (part == ALL_SOURCES)
        passages = float(_number(docs, "passages")[dm].sum())
        env_total = float(weight[cm & env].sum())
        for w in WAYS:
            n = float(_number(docs, w)[dm].sum())
            here = cm & (way == w)
            out.append(
                {
                    "part": part,
                    "found_by": w,
                    "passages": int(n),
                    "share_of_passages": round(n / passages, 5),
                    "sampled": int(here.sum()),
                    "coded_environmental": int((here & env).sum()),
                    "share_of_environmental_passages": round(
                        float(weight[here & env].sum()) / env_total, 5
                    ),
                }
            )
    return pd.DataFrame(out)


def get_environmental_nothing_found(coded: pd.DataFrame, terms: pd.DataFrame) -> pd.DataFrame:
    """The sampled passages that nothing found and that the codebook coded environmental, with
    the outside terms each contains. Pure. No text."""
    name = dict(zip(terms["row"].tolist(), _text(terms, "term").tolist()))
    keep = ~_flag(coded, "matched") & _flag(coded, "environmental")
    rows = get_rows_of_passages(coded)
    words = [
        "; ".join(dict.fromkeys(name[r] for r in rows[i])) for i in np.flatnonzero(keep).tolist()
    ]
    d = _where(coded, keep)
    out = pd.DataFrame(d[["id", "part", "term", "year", "subtopics"]]).assign(outside_terms=words)
    order = np.array(
        [
            PARTS.index(a) * len(TERMS) + TERMS.index(b)
            for a, b in zip(_text(out, "part"), _text(out, "term"))
        ]
    )
    return pd.DataFrame(out.iloc[np.argsort(order, kind="stable")]).reset_index(drop=True)


def get_outside_list_table(
    terms: pd.DataFrame, coded: pd.DataFrame, docs: pd.DataFrame, seed: int
) -> pd.DataFrame:
    """By outside list, source and presidential term: the share of all passages that contain a
    term of the list, how much of it our lists found, the share of the sampled passages with
    such a term that the codebook coded environmental, and the sampled passages with such a
    term that nothing found. Pure.

    Shares of all passages weight each document by the inverse of its recorded probability of
    being sampled; the share coded environmental weights each sampled passage by the inverse of
    its inclusion probability. Intervals: percentiles over ``RESAMPLES`` draws of whole
    documents with replacement (one stream of random numbers from ``seed``, cells in the order
    of the output).
    """
    key_of = dict(zip(terms["row"].tolist(), _text(terms, "outside_list").tolist()))
    keys = list(dict.fromkeys(_text(terms, "outside_list").tolist()))
    n_terms = {
        k: len({t for t, kk in zip(_text(terms, "term").tolist(), key_of.values()) if kk == k})
        for k in keys
    }
    rows = get_rows_of_passages(coded)
    d_part, d_term, d_parent = _text(docs, "part"), _text(docs, "term"), _text(docs, "parent")
    d_weight, d_passages = 1.0 / _number(docs, "doc_p"), _number(docs, "passages")
    c_part, c_term, c_parent = _text(coded, "part"), _text(coded, "term"), _text(coded, "parent")
    env, weight = _flag(coded, "environmental").astype(float), _number(coded, "weight")
    missed = ~_flag(coded, "matched")
    rng = np.random.default_rng(seed)
    out = []
    for key in keys:
        has = np.array([any(key_of[r] == key for r in rs) for rs in rows])
        with_term, found = _number(docs, key), _number(docs, key + FOUND_SUFFIX)
        for part in PARTS:
            for term in TERMS:
                dm = (d_part == part) & (d_term == term)
                share, low, high = get_weighted_interval(
                    (d_weight * with_term)[dm],
                    (d_weight * d_passages)[dm],
                    d_parent[dm],
                    int(rng.integers(0, 2**31)),
                )
                cm = (c_part == part) & (c_term == term) & has
                rec: dict[str, Any] = {
                    "outside_list": key,
                    "terms": n_terms[key],
                    "part": part,
                    "term": term,
                    "documents": int(dm.sum()),
                    "passages_with_a_term": int(with_term[dm].sum()),
                    "share_of_all_passages": round(share, 5),
                    "lo95": round(low, 5),
                    "hi95": round(high, 5),
                    "found": int(found[dm].sum()),
                    "sampled": int(cm.sum()),
                    "coded_environmental": int(env[cm].sum()),
                    "nothing_found_sampled": int((cm & missed).sum()),
                    "nothing_found_coded_environmental": int(env[cm & missed].sum()),
                }
                coded_share = (np.nan, np.nan, np.nan)
                if bool(cm.any()):
                    coded_share = get_weighted_interval(
                        (weight * env)[cm], weight[cm], c_parent[cm], int(rng.integers(0, 2**31))
                    )
                rec.update(
                    share_coded_environmental=round(coded_share[0], 5),
                    env_lo95=round(coded_share[1], 5),
                    env_hi95=round(coded_share[2], 5),
                )
                out.append(rec)
    return pd.DataFrame(out)


def get_change_table(terms: pd.DataFrame, docs: pd.DataFrame, seed: int) -> pd.DataFrame:
    """By outside list, company source and pair of consecutive presidential terms: among the
    companies with a sampled document in both terms, the share of all passages that contain a
    term of the list in each term, and the change between them. Pure.

    ``terms``: ``get_outside_terms``; ``docs``: the counts by document that ``match`` wrote.
    Shares weight each document by the inverse of its recorded probability of being sampled.
    Interval of the change: percentiles over ``RESAMPLES`` draws of whole companies with
    replacement, each company drawn with its documents of both terms (one stream of random
    numbers from ``seed``, cells in the order of the output). This compares the same set of
    companies in two terms; it does not measure the change within each company. Raises
    ValueError if no company has a document in both terms.
    """
    keys = list(dict.fromkeys(_text(terms, "outside_list").tolist()))
    part, term, owner = _text(docs, "part"), _text(docs, "term"), _text(docs, "owner")
    weight, passages = 1.0 / _number(docs, "doc_p"), _number(docs, "passages")
    rng = np.random.default_rng([seed, 1])
    out = []
    for source in COMPANY_PARTS:
        for a, b in zip(TERMS[:-1], TERMS[1:]):
            first, second = (part == source) & (term == a), (part == source) & (term == b)
            both = sorted(set(owner[first].tolist()) & set(owner[second].tolist()))
            if not both:
                raise ValueError(f"no company has a document in both {a} and {b}")
            at = {name: i for i, name in enumerate(both)}
            total = np.zeros((2, len(both)))
            for j, mask in enumerate((first, second)):
                keep = mask & np.isin(owner, both)
                np.add.at(
                    total[j], [at[o] for o in owner[keep].tolist()], (weight * passages)[keep]
                )
            pick = rng.integers(0, len(both), size=(RESAMPLES, len(both)))
            for key in keys:
                count = np.zeros((2, len(both)))
                with_term = weight * _number(docs, key)
                for j, mask in enumerate((first, second)):
                    keep = mask & np.isin(owner, both)
                    np.add.at(count[j], [at[o] for o in owner[keep].tolist()], with_term[keep])
                share = count.sum(axis=1) / total.sum(axis=1)
                draws = count[1][pick].sum(axis=1) / total[1][pick].sum(axis=1)
                draws = draws - count[0][pick].sum(axis=1) / total[0][pick].sum(axis=1)
                tail = (1 - LEVEL) / 2
                low, high = np.quantile(draws, [tail, 1 - tail])
                out.append(
                    {
                        "outside_list": key,
                        "part": source,
                        "from_term": a,
                        "to_term": b,
                        "companies_in_both_terms": len(both),
                        "share_from": round(float(share[0]), 5),
                        "share_to": round(float(share[1]), 5),
                        "change": round(float(share[1] - share[0]), 5),
                        "lo95": round(float(low), 5),
                        "hi95": round(float(high), 5),
                    }
                )
    return pd.DataFrame(out)


def get_eligible_table(coded: pd.DataFrame, voted: pd.DataFrame) -> pd.DataFrame:
    """The company passages eligible for projection onto the presidential reference map, by
    source and the way each was found, with those that the screening step projected. Pure.

    ``coded``: ``get_coded``; ``voted``: one row per eligible passage with its source and
    whether it was projected (``passes``). Raises ValueError if an eligible passage is not in
    the coded sample.
    """
    way_of = dict(zip(_text(coded, "id").tolist(), _text(coded, "way").tolist()))
    ids = _text(voted, "id").tolist()
    if any(i not in way_of for i in ids):
        raise ValueError("an eligible passage is missing from the coded sample")
    way = np.array([way_of[i] for i in ids])
    source, passes = _text(voted, "source"), _flag(voted, "passes")
    out = []
    for name in sorted(set(source.tolist())):
        for w in WAYS:
            here = (source == name) & (way == w)
            out.append(
                {
                    "source": name,
                    "found_by": w,
                    "eligible": int(here.sum()),
                    "projected": int((here & passes).sum()),
                }
            )
    return pd.DataFrame(out)


def get_reference_table(coded: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """The presidential units of the reference map by kind of text and the way each was found.
    Pure.

    ``coded``: ``get_coded``; ``units``: one row per reference unit with its id and ``group``
    (speech or written). Raises ValueError if a unit is not in the coded sample.
    """
    way_of = dict(zip(_text(coded, "id").tolist(), _text(coded, "way").tolist()))
    ids = _text(units, "id").tolist()
    if any(i not in way_of for i in ids):
        raise ValueError("a reference unit is missing from the coded sample")
    way, group = np.array([way_of[i] for i in ids]), _text(units, "group")
    out = []
    for name in sorted(set(group.tolist())):
        for w in WAYS:
            out.append(
                {"group": name, "found_by": w, "units": int(((group == name) & (way == w)).sum())}
            )
    return pd.DataFrame(out)


def get_two_reader_table(
    check: pd.DataFrame, first: pd.DataFrame, second: pd.DataFrame
) -> pd.DataFrame:
    """By source: the passages that nothing found in the earlier check of the codes, and how
    many of them each of two readers coded environmental. Pure.

    ``check``: the passages of the check with ``part`` and ``matched``; ``first``: the codes
    of the reader that coded the whole sample; ``second``: the codes of the second reader of
    the check. Raises ValueError if a checked passage lacks a code from either reader.
    """
    a = dict(zip(_text(first, "id").tolist(), _flag(first, "environmental").tolist()))
    b = dict(zip(_text(second, "id").tolist(), _flag(second, "environmental").tolist()))
    ids = _text(check, "id").tolist()
    if any(i not in a or i not in b for i in ids):
        raise ValueError("a checked passage lacks a code from one of the two readers")
    one, two = np.array([a[i] for i in ids]), np.array([b[i] for i in ids])
    part, missed = _text(check, "part"), ~_flag(check, "matched")
    out = []
    for name in [*PARTS, ALL_SOURCES]:
        here = missed & ((part == name) | (name == ALL_SOURCES))
        out.append(
            {
                "part": name,
                "passages_nothing_found_checked": int(here.sum()),
                "environmental_first_reader": int((here & one).sum()),
                "environmental_second_reader": int((here & two).sum()),
                "environmental_both_readers": int((here & one & two).sum()),
            }
        )
    return pd.DataFrame(out)


def run_tables() -> list[Path]:
    """Write the comparison tables. Side effects: reads committed files, writes ten tables."""
    terms = get_outside_terms()
    counts = pd.read_csv(OUT / TERM_COUNTS)
    docs = pd.read_csv(OUT / DOCUMENT_COUNTS)
    coded = get_coded()
    matchers = get_matchers(lex.get_lists(sorted(LISTS.glob("*.json"))))
    on_a_list = [get_lists_matching(t, matchers) for t in _text(terms, "term").tolist()]
    seed = rf.get_research_seeds(REPO)[SEED_POSITION]
    return [
        _write(get_term_table(terms, counts, coded, on_a_list), TERM_TABLE),
        _write(get_term_cell_table(terms, counts, coded, docs), TERM_CELLS),
        _write(get_nothing_found_table(coded, docs), NOTHING_FOUND),
        _write(get_environmental_nothing_found(coded, terms), ENV_NOTHING_FOUND),
        _write(get_how_found_table(coded, docs), HOW_FOUND),
        _write(get_outside_list_table(terms, coded, docs, seed), OUTSIDE_LISTS),
        _write(get_change_table(terms, docs, seed), OUTSIDE_LIST_CHANGES),
        _write(get_eligible_table(coded, pd.read_csv(ELIGIBLE)), ELIGIBLE_BY_WAY),
        _write(get_reference_table(coded, pd.read_csv(REFERENCE)), REFERENCE_BY_WAY),
        _write(
            get_two_reader_table(
                pd.read_csv(CHECK_SAMPLE), pd.read_csv(CODES), pd.read_csv(CHECK_SECOND_READER)
            ),
            TWO_READERS,
        ),
    ]


def set_record() -> Path:
    """The record file of the folder. Side effect: writes record.json (hashes every input and
    output)."""
    data = Path(os.environ["REAP_DATA"]).expanduser() if "REAP_DATA" in os.environ else None
    commit, dirty = rc.get_code_state(REPO)
    seeds = rf.get_research_seeds(REPO)
    outputs = [
        rc.get_file_ref("table", path, REPO, None)
        for path in sorted(OUT.glob("*"))
        if path.is_file() and path.name not in ("record.json", "README.md")
    ]
    committed = [TERMS_IN, SAMPLE, CODES, DOCUMENTS, FRAME, ELIGIBLE, REFERENCE]
    committed += [CHECK_SAMPLE, CHECK_SECOND_READER, SEED_MANIFEST]
    committed += sorted(LISTS.glob("*.json"))
    inputs = [rc.get_file_ref("input", path, REPO, None) for path in committed]
    if data is not None and (data / PASSAGE_TABLE).exists():
        inputs.append(rc.get_file_ref("local passage table", data / PASSAGE_TABLE, REPO, data))
    record = rc.StepRecord(
        step="chapter2_case3_vocabulary_check",
        citability=f"final for Chapter 2; see {STATUS}",
        script="scripts/get_chapter2_case3_vocabulary_check.py",
        code_commit=commit,
        code_dirty=dirty,
        inputs=inputs,
        outputs=outputs,
        seeds={
            "manifest": "seeds/analysis_seed_manifest_v2.json",
            "positions": {"resampling of documents": SEED_POSITION},
            "values": {"resampling of documents": seeds[SEED_POSITION]},
        },
        parameters={
            "resamples_of_documents": RESAMPLES,
            "interval_level": LEVEL,
            "small_words_allowed_inside_a_reduced_bigram": SMALL_WORDS,
            "first_keyword_list": lp.KEYWORD_LIST_ID,
            "wider_and_other_environment_lists": cd.WIDE_LIST_ID,
            "four_vocabulary_lists": FOUR_LISTS,
        },
        environment=rc.get_versions(),
        created_at_utc=rc.get_now(),
        notes=[
            "Text matching and tabulation of saved codes: no model was run, no sample drawn, no "
            "map fitted.",
            "The match step reads the text of the sampled documents from the local passage "
            "table, which is not committed, and stops unless it reproduces the saved draw: the "
            "number of passages found in every source and term, and whether each sampled "
            "passage was found.",
            f"Status of the case's numbers: {STATUS}.",
        ],
    )
    return rc.set_record(OUT, record)


def main() -> None:
    """Command line; see the module docstring."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    steps = {"match": run_match, "tables": run_tables, "record": lambda: [set_record()]}
    ap.add_argument("which", choices=["all", *steps])
    which = ap.parse_args().which
    for name in steps if which == "all" else [which]:
        for path in steps[name]():
            print(path.relative_to(REPO))


if __name__ == "__main__":
    main()
