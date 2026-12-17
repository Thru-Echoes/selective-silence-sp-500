"""Exploratory probes over the four corners. EXPLORATORY, not citable.

- Cross-reference ("hinge") counts: regular-expression families for policy
  instruments and political actors (looked for in all corners) and for
  companies, industries and markets.
- Embedding map: a stratified sample per corner, e5-large-v2 embeddings,
  grouped-CV linear probes for owner and mode, corner centroid cosines,
  10-nearest-neighbour corner mix, k-means on raw and corner-centred
  embeddings with corner composition and over-represented words, and
  whether a company's calls sit nearer its own reports than others'.
- Centring null: keyword-family overlap of presidential-corporate pairs that
  share a cluster, against label permutations.

Exports: ``POLICY_PATTERNS``, ``MARKET_PATTERNS``, ``get_families``,
``get_hinge_summary``, ``get_group``, ``get_hash``, ``get_map_sample``,
``get_probe_auc``, ``get_corner_centred``, ``get_mixed_count``,
``get_top_words``, ``get_cross_owner_overlap``, ``get_map_probe``,
``get_centring_null``, ``MapProbe``, ``ClusterRow``.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from typing import Any, Iterable

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from source_combinations.corners import CORNERS

POLICY_PATTERNS: dict[str, str] = {
    "ira": r"\binflation reduction act\b|\bthe ira\b|\bira\b(?=[ ,.'s])",
    "infrastructure_law": (
        r"\binfrastructure (?:bill|law|act|investment and jobs act)\b|\biija\b|\bbipartisan infrastructure\b"
    ),
    "chips": r"\bchips (?:act|and science)\b",
    "paris": r"\bparis (?:climate )?(?:agreement|accord)\b",
    "clean_power_plan": r"\bclean power plan\b|\baffordable clean energy rule\b",
    "executive_order": r"\bexecutive orders?\b",
    "tariffs": r"\btariffs?\b|\bsection 232\b|\bsection 301\b|\bduties\b",
    "tax_credits": r"\b(?:45[qvxyz]|48e?|45x|itc|ptc)\b|\btax credits?\b",
    "administration": r"\b(?:the|this|new|current|biden|trump|obama) administration\b|\bwhite house\b",
    "president_named": r"\bpresident (?:obama|trump|biden)\b",
    "epa_rule": r"\bepa\b|\benvironmental protection agency\b",
    "sec_climate_rule": r"\bsec(?:'s)? climate\b|\bclimate disclosure rule\b|\bsb ?253\b|\bcsrd\b",
    "election_politics": (
        r"\belection\b|\bcongress\b|\blegislation\b|\bpolicy uncertainty\b|\bregulatory uncertainty\b"
    ),
    "big_bill_2025": r"\bone big beautiful bill\b|\bobbba?\b|\breconciliation bill\b",
    "energy_dominance": r"\benergy dominance\b|\benergy independence\b|\bdrill,? baby\b",
    "lng_export_pause": r"\blng (?:export )?pause\b|\bexport (?:approvals?|permits?) pause\b",
    "permitting": r"\bpermitting reform\b|\bpermitting\b",
}
MARKET_PATTERNS: dict[str, str] = {
    "companies_generic": r"\bcompanies\b|\bcorporations?\b|\bbusinesses\b|\bindustry\b|\bprivate sector\b",
    "ceos": r"\bceos?\b|\bexecutives\b|\bbusiness leaders\b",
    "utilities": r"\butilit(?:y|ies)\b",
    "automakers": (
        r"\bautomakers?\b|\bauto (?:industry|companies|workers)\b|\bgeneral motors\b|\bford\b"
        r"|\bstellantis\b|\btesla\b"
    ),
    "oil_companies": r"\boil companies\b|\boil and gas (?:companies|industry)\b|\bexxon\w*\b|\bchevron\b|\bbig oil\b",
    "investors_markets": r"\binvestors?\b|\bwall street\b|\bstock market\b|\bshareholders?\b",
    "prices_consumers": r"\bgas prices?\b|\benergy prices?\b|\belectricity (?:prices|bills|costs)\b|\bat the pump\b",
    "jobs_workers": r"\bjobs\b|\bworkers\b|\bunions?\b|\bibew\b|\buaw\b",
}
_POLICY = {k: re.compile(v, re.I) for k, v in POLICY_PATTERNS.items()}
_MARKET = {k: re.compile(v, re.I) for k, v in MARKET_PATTERNS.items()}
_STOP = frozenset(
    "the of and to a in that is we for it our this on are with as be have by at will from "
    "an or not was you they but more their which has its all can i so been were also these "
    "there what about would one if do us who into than other our them very just new over "
    "those he his said percent year years going think know well really get our".split()
)
_WORD = re.compile(r"[a-z][a-z'-]{2,}")


class ClusterRow(BaseModel):
    """One k-means cluster of the map probe."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    variant: str = Field(..., description="'raw' or 'centred' (each corner's mean subtracted).")
    k: int = Field(..., description="Number of clusters.")
    cluster: int = Field(..., description="Cluster index.")
    n: int = Field(..., description="Passages in the cluster.")
    PS: int = Field(..., description="Presidential spoken passages in the cluster.")
    PW: int = Field(..., description="Presidential written passages in the cluster.")
    CS: int = Field(..., description="Call passages in the cluster.")
    CW: int = Field(..., description="Report passages in the cluster.")
    owners_mixed: bool = Field(..., description="Both owners hold more than 15% of the cluster.")
    top_words: str = Field(..., description="Most over-represented words, comma separated.")


class MapProbe(BaseModel):
    """Results of the embedding-map probe."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_per_corner: dict[str, int] = Field(..., description="Sampled passages per corner.")
    probe_auc: dict[str, float] = Field(..., description="Grouped 5-fold CV AUC of a logistic probe.")
    centroid_cosine: dict[str, float] = Field(..., description="Cosine between corner mean embeddings.")
    knn10_mix: dict[str, dict[str, float]] = Field(
        ..., description="Share of each corner's 10 nearest other-document neighbours by corner."
    )
    company_calls_vs_reports: dict[str, float] = Field(
        ..., description="Cosine of a company's call centroid to its own vs other companies' report centroids."
    )
    mixed_owner_clusters_by_seed: dict[str, list[int]] = Field(
        ..., description="Clusters mixing owners, per variant and K, one count per k-means seed."
    )
    kmeans_seeds: list[int] = Field(..., description="k-means seeds (manifest rr-analysis-v1).")
    clusters: list[ClusterRow] = Field(..., description="Clusters at the first k-means seed.")


def get_families(text: str, table: dict[str, re.Pattern[str]]) -> list[str]:
    """Names of the pattern families matching ``text``. Pure."""
    return [k for k, p in table.items() if p.search(text)]


def get_hinge_summary(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Share of passages per corner, and per corner and term, matching each family. Pure.

    ``rows`` carry 'corner', 'term' and 'text'. Returns totals, per-corner
    shares, per corner-term shares of every family, and the share with any
    policy or any market family.
    """
    totals: Counter[str] = Counter()
    by_corner: dict[str, Counter[str]] = defaultdict(Counter)
    by_term: dict[str, Counter[str]] = defaultdict(Counter)
    term_tot: Counter[str] = Counter()
    for r in rows:
        c, key = r["corner"], f"{r['corner']}|{r['term']}"
        fp, fm = get_families(r["text"], _POLICY), get_families(r["text"], _MARKET)
        totals[c] += 1
        term_tot[key] += 1
        for f in fp:
            by_corner[c]["policy:" + f] += 1
            by_term[key]["policy:" + f] += 1
        for f in fm:
            by_corner[c]["market:" + f] += 1
            by_term[key]["market:" + f] += 1
        by_term[key]["any_policy"] += bool(fp)
        by_term[key]["any_market"] += bool(fm)
    return {
        "totals": dict(totals),
        "share_by_corner": {
            c: {k: round(v / totals[c], 4) for k, v in sorted(by_corner[c].items(), key=lambda x: -x[1])}
            for c in sorted(totals)
        },
        "share_by_corner_term": {
            k: {"n": term_tot[k]} | {f: round(v / term_tot[k], 4) for f, v in sorted(by_term[k].items())}
            for k in sorted(term_tot)
        },
    }


def get_hash(salt: str, key: str) -> float:
    """Position of ``key`` in [0, 1) from SHA-256 of ``salt:key``. Pure."""
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:8], 16) / 2**32


def get_group(passage_id: str) -> str:
    """Document key of a passage id (drops turn, page and passage parts). Pure."""
    g = re.sub(r"\|(?:t\d+\|)?p\d+$", "", passage_id)
    return re.sub(r"\|pg\d+$", "", g)


def get_map_sample(df: pd.DataFrame, n: int, salt: str) -> pd.DataFrame:
    """Up to ``n`` passages of at least 40 words per corner, in salted-hash order. Pure.

    Round-robin over strata (PS: term; PW: genre and term; CS: company and
    turn type; CW: company and report year); one passage per call or report.
    """
    df = df.assign(h=df["id"].map(lambda s: get_hash(salt, s)), group=df["id"].map(get_group))
    keys = {"PS": ["term"], "PW": ["genre", "term"], "CS": ["owner", "stratum"], "CW": ["owner", "term"]}
    out = []
    for c in CORNERS:
        sub = pd.DataFrame(df.loc[(df["corner"] == c) & (df["n_words"] >= 40)]).sort_values(by="h")
        if c in ("CS", "CW"):
            sub = sub.drop_duplicates("group", keep="first")
        sub = sub.assign(rk=sub.groupby(keys[c]).cumcount()).sort_values(by=["rk", "h"])
        out.append(sub.head(n))
    return pd.concat(out, ignore_index=True)


def get_probe_auc(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    """Grouped 5-fold CV AUC of a logistic-regression probe (folds never split a document). Pure."""
    scores = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(x, y, groups):
        clf = LogisticRegression(max_iter=2000).fit(x[tr], y[tr])
        scores[te] = clf.predict_proba(x[te])[:, 1]
    return float(roc_auc_score(y, scores))


def get_corner_centred(x: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Embeddings with each corner's mean subtracted, re-normalized to unit length. Pure."""
    xc = x.copy()
    for c in np.unique(corners):
        m = corners == c
        xc[m] -= xc[m].mean(0)
    return xc / np.linalg.norm(xc, axis=1, keepdims=True)


def get_kmeans_labels(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    """k-means labels (10 starts) at an explicit seed. Pure."""
    kmeans: Any = KMeans  # the installed stubs type n_init as a string only
    return np.asarray(kmeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x))


def get_mixed_count(labels: np.ndarray, corners: np.ndarray, floor: float = 0.15) -> int:
    """Clusters in which both owners hold more than ``floor`` of the members. Pure."""
    n = 0
    for c in np.unique(labels):
        members = corners[labels == c]
        p = np.isin(members, ["PS", "PW"]).mean()
        if p > floor and (1 - p) > floor:
            n += 1
    return n


def get_top_words(texts: list[str], background: Counter[str], n_background: int, n: int = 10) -> list[str]:
    """Words most over-represented in ``texts`` against document frequencies ``background``. Pure.

    Score: log((df_in + 1) / (len(texts) + 2)) - log((df_bg + 1) / (n_background + 2)), over
    words in at least max(3, 5%) of ``texts``.
    """
    c: Counter[str] = Counter()
    for t in texts:
        c.update(w for w in set(_WORD.findall(t.lower())) if w not in _STOP)
    floor = max(3, 0.05 * len(texts))
    scores = {
        w: np.log((k + 1) / (len(texts) + 2)) - np.log((background[w] + 1) / (n_background + 2))
        for w, k in c.items()
        if k >= floor
    }
    return [w for w, _ in sorted(scores.items(), key=lambda x: -x[1])[:n]]


def _get_cos(u: np.ndarray, v: np.ndarray) -> float:
    return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))


def get_map_probe(s: pd.DataFrame, x: np.ndarray, kmeans_seeds: list[int]) -> MapProbe:
    """All map-probe measures for sample ``s`` (with text) and its embeddings ``x``. Pure."""
    corner = s["corner"].to_numpy()
    groups = s["group"].to_numpy()
    owner = np.array([c[0] == "P" for c in corner]).astype(int)
    mode = np.array([c[1] == "S" for c in corner]).astype(int)
    auc = {
        "owner_all": get_probe_auc(x, owner, groups),
        "mode_all": get_probe_auc(x, mode, groups),
        "owner_within_spoken": get_probe_auc(x[mode == 1], owner[mode == 1], groups[mode == 1]),
        "owner_within_written": get_probe_auc(x[mode == 0], owner[mode == 0], groups[mode == 0]),
        "mode_within_presidential": get_probe_auc(x[owner == 1], mode[owner == 1], groups[owner == 1]),
        "mode_within_corporate": get_probe_auc(x[owner == 0], mode[owner == 0], groups[owner == 0]),
    }
    cent = {c: x[corner == c].mean(0) for c in CORNERS}
    centroid = {f"{a}-{b}": _get_cos(cent[a], cent[b]) for i, a in enumerate(CORNERS) for b in CORNERS[i + 1 :]}
    sim = x @ x.T
    sim[groups[:, None] == groups[None, :]] = -1  # excludes self and same-document passages
    nn = np.argsort(-sim, axis=1)[:, :10]
    mix = {c: Counter(corner[nn[corner == c]].ravel().tolist()) for c in CORNERS}
    knn = {c: {d: round(mix[c][d] / (10 * int((corner == c).sum())), 3) for d in CORNERS} for c in CORNERS}
    owners = s["owner"].to_numpy()
    common = sorted(set(owners[corner == "CS"]) & set(owners[corner == "CW"]))
    rep = {o: x[(corner == "CW") & (owners == o)].mean(0) for o in common}
    own, other = [], []
    for o in common:
        a = x[(corner == "CS") & (owners == o)].mean(0)
        own.append(_get_cos(a, rep[o]))
        other.append(float(np.mean([_get_cos(a, rep[p]) for p in common if p != o])))
    own_a, oth_a = np.array(own), np.array(other)
    texts = s["text"].tolist()
    bg: Counter[str] = Counter()
    for t in texts:
        bg.update(set(_WORD.findall(t.lower())))
    mixed: dict[str, list[int]] = {}
    clusters: list[ClusterRow] = []
    for variant, xv in (("raw", x), ("centred", get_corner_centred(x, corner))):
        for k in (8, 16):
            labs = [get_kmeans_labels(xv, k, ks) for ks in kmeans_seeds]
            mixed[f"{variant}_K{k}"] = [get_mixed_count(lb, corner) for lb in labs]
            lab = labs[0]
            for cl in range(k):
                m = lab == cl
                comp = Counter(corner[m].tolist())
                p_share = (comp["PS"] + comp["PW"]) / m.sum()
                clusters.append(
                    ClusterRow(
                        variant=variant,
                        k=k,
                        cluster=cl,
                        n=int(m.sum()),
                        PS=comp["PS"],
                        PW=comp["PW"],
                        CS=comp["CS"],
                        CW=comp["CW"],
                        owners_mixed=bool(0.15 < p_share < 0.85),
                        top_words=", ".join(get_top_words([t for t, f in zip(texts, m) if f], bg, len(texts))),
                    )
                )
    return MapProbe(
        n_per_corner={c: int((corner == c).sum()) for c in CORNERS},
        probe_auc=auc,
        centroid_cosine=centroid,
        knn10_mix=knn,
        company_calls_vs_reports={
            "companies": float(len(common)),
            "mean_cos_own_report": float(own_a.mean()),
            "mean_cos_other_reports": float(oth_a.mean()),
            "share_own_higher": float((own_a > oth_a).mean()),
        },
        mixed_owner_clusters_by_seed=mixed,
        kmeans_seeds=list(kmeans_seeds),
        clusters=clusters,
    )


def get_cross_owner_overlap(labels: np.ndarray, owner: np.ndarray, keywords: list[frozenset[str]]) -> float:
    """Mean keyword-family Jaccard over presidential-corporate pairs that share a cluster. Pure.

    ``owner`` holds 'P' or 'C' per passage. Returns NaN when no cluster holds both owners.
    """
    total, n = 0.0, 0
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        p = [i for i in idx if owner[i] == "P"]
        q = [i for i in idx if owner[i] == "C"]
        for i in p:
            for j in q:
                union = keywords[i] | keywords[j]
                total += len(keywords[i] & keywords[j]) / len(union) if union else 0.0
                n += 1
    return total / n if n else float("nan")


def get_centring_null(
    s: pd.DataFrame, x: np.ndarray, kmeans_seeds: list[int], permutation_seed: int, n_perm: int = 200
) -> dict[str, Any]:
    """Cross-owner keyword overlap in raw and corner-centred clusters against permutations. Pure.

    Permutations shuffle cluster labels (same cluster sizes); their order comes
    from one generator seeded with ``permutation_seed``.
    """
    corner = s["corner"].to_numpy()
    owner = np.array([c[0] for c in corner])
    kw = [frozenset(str(k).split(";")) for k in s["keywords"]]
    rng = np.random.default_rng(permutation_seed)
    res: dict[str, Any] = {}
    for variant, xv in (("raw", x), ("centred", get_corner_centred(x, corner))):
        for k in (8, 16):
            obs, null_mean, z = [], [], []
            for ks in kmeans_seeds:
                lab = get_kmeans_labels(xv, k, ks)
                o = get_cross_owner_overlap(lab, owner, kw)
                nulls = np.array([get_cross_owner_overlap(rng.permutation(lab), owner, kw) for _ in range(n_perm)])
                obs.append(round(o, 4))
                null_mean.append(round(float(nulls.mean()), 4))
                z.append(round(float((o - nulls.mean()) / nulls.std()), 1))
            res[f"{variant}_K{k}"] = {"observed": obs, "null_mean": null_mean, "z_vs_null": z}
    res["all_cross_owner_pairs"] = round(get_cross_owner_overlap(np.zeros(len(s), int), owner, kw), 4)
    res["n_permutations"] = n_perm
    return res


def get_random_rotation(dim: int, seed: int) -> np.ndarray:
    """A uniformly random orthogonal matrix (QR of a Gaussian matrix, sign-fixed). Pure."""
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(dim, dim)))
    return q * np.sign(np.diag(r))


def get_rotation_null(
    s: pd.DataFrame, x: np.ndarray, kmeans_seeds: list[int], rotation_seeds: list[int]
) -> dict[str, Any]:
    """Cross-owner keyword overlap after centring and rotating each corner independently. Pure.

    Rotating each centred corner by its own random orthogonal matrix keeps every
    corner's internal geometry and destroys directions the corners share. If
    mixed clusters still pair presidential and corporate passages that share
    keywords above the permutation level, the overlap is not coming from shared
    semantic directions; if it falls to that level, it was. One rotation set
    per k-means seed; ``rotation_seeds`` holds one seed per corner.
    """
    corner = s["corner"].to_numpy()
    owner = np.array([c[0] for c in corner])
    kw = [frozenset(str(k).split(";")) for k in s["keywords"]]
    xc = get_corner_centred(x, corner)
    xr = xc.copy()
    for c, rs in zip(CORNERS, rotation_seeds):
        m = corner == c
        xr[m] = xc[m] @ get_random_rotation(x.shape[1], rs)
    res: dict[str, Any] = {"rotation_seeds": dict(zip(CORNERS, rotation_seeds))}
    for k in (8, 16):
        obs, mixed = [], []
        for ks in kmeans_seeds:
            lab = get_kmeans_labels(xr, k, ks)
            obs.append(round(get_cross_owner_overlap(lab, owner, kw), 4))
            mixed.append(get_mixed_count(lab, corner))
        res[f"rotated_K{k}"] = {"observed": obs, "mixed_owner_clusters": mixed}
    return res
