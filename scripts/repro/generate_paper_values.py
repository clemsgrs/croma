"""Emit a LaTeX macro file of derived per-benchmark scalars cited inline in the paper.

Inline prose numbers (the pooled-CRoMa span, counts of confounder-dominant models,
the best lower-tail mean, ...) were historically hand-typed, which let them drift
from the auto-generated result tables (e.g. a span upper bound truncated 0.195->0.19
while ``generate_results_table.py`` rounded the same value to 0.20). This script
derives those scalars from the same ``metrics.csv`` the tables are built from and
writes them as ``\\newcommand`` macros, so the prose can cite ``\\CamelyonCromaSpan``
instead of a literal. Run it whenever the faithful metrics are regenerated.

Scale safety (see the ratio-vs-margin provenance hazard): CRoMa is stored as the
signed margin in ``(-1, 1)`` in the canonical dirs, but some older dirs hold the raw
ratio ``d_OS / d_SO`` in ``(0, inf)``. Each benchmark's scale is auto-detected and a
ratio column is transformed to the margin via ``(r - 1) / (r + 1)`` before any
statistic is computed, so the emitted values are always on the paper's margin scale.

Usage:
  python scripts/repro/generate_paper_values.py
  python scripts/repro/generate_paper_values.py --out paper/generated_values.tex
  python scripts/repro/generate_paper_values.py --scale ratio   # force-transform inputs
"""

import argparse
import math
import re
import sys
from pathlib import Path

import pandas as pd

from _paper_tables import (
    CaptionClaimError,
    bare_num as _apd_bare,
    ci_bracket as _ci,
    croma_as_margin,
    detect_croma_scale as _detect_scale,
    num_math as _num,
    pct_round as _pct,
    to_margin as _to_margin,
)
from paper_manifest import TABLES, by_prefix
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "bench"))  # noqa: E402  (plotting.style lives with the benchmark plot library)
from plotting.style import published_models  # noqa: E402

# Which run backs each macro family is the manifest's business, not this script's. It used
# to be two lists here (a median-k one and a k-star "faithful" one behind a USE_MEDIAN_K
# flag) plus a third in reproduce_faithful.py, and they disagreed: the tables were rendered
# from k-star while these macros were computed from median-k. See ADR-0010.
BENCHMARKS: list[tuple[str, str]] = [(t.prefix, t.metrics_rel) for t in TABLES]

# SS-shell (local-entanglement) scalars for concern 6. Sourced from the typed-neighbour
# -rank experiment summary, which carries per-model CRoMa, SS-shell exit depth, and the
# fixed-k SS-pocket prevalence (fraction with no typed neighbour among the k nearest).
SS_SHELL_SUMMARY = (
    "Camelyon",
    f"{by_prefix('Camelyon').studies_rel}/typed_neighbor_rank_summary.csv",
)
SS_POCKET_K = 10  # reference neighbourhood for the prevalence quoted in prose

# Downstream-validation scalars. Correlations are reported per benchmark only; PCaBiop
# is descriptive because its slide-encoder panel is small.
APD_CORRELATION_CSV = "output/studies/apd/apd_correlation.csv"
APD_STUDY_CSV = "output/studies/apd/apd.csv"
APD_TARGET_MACRO = {
    "nipd_id": "NipdId",
    "nipd_ood": "NipdOod",
    "apd_id": "ApdId",
    "apd_ood": "ApdOod",
}
APD_METRIC_MACRO = {"croma": "Croma", "ri": "Ri", "mari": "Mari"}
APD_SCOPE_MACRO = {
    "camelyon": "Camelyon",
    "tcga_4x4": "Tcga",
    "tolkach": "Tolkach",
    "pcabiop": "Pcabiop",
}
APD_RANGE_BENCHMARKS = list(APD_SCOPE_MACRO)
#: The tile benchmarks whose headline rho(CRoMa, nIPD_ID) the text quotes with a CI.
APD_CI_SCOPES = ["camelyon", "tcga_4x4", "tolkach"]

# Confounder-probe collapse. `confounder_knn_bacc` is an operating-point scalar the pipeline
# already computes: how decodable the confounder is from the frozen representation. Its rank
# correlation with each reported statistic establishes that every *pooled* robustness score
# -- RI, MaRI, the CRoMa median, and F(0) -- is a near-monotone transform of confounder
# decodability, while LTM escapes wherever the tail decouples from the median. Computed on
# the three headline PathoROB benchmarks; the natural-image control is excluded, since it is
# a floor rather than a ranked competitor.
PROBE_BENCHMARKS = ["Camelyon", "Tolkach", "TcgaFourByFour"]
PROBE_POOLED_TARGETS = [("ri", "Ri"), ("mari", "Mari"), ("croma", "Croma"), ("f0", "FZero")]
PROBE_TAIL_TARGET = ("croma_ltm_alpha", "Ltm")

# The probe-saturation example: two models whose confounder decodability is indistinguishable
# at the ceiling, yet whose CRoMa medians are far apart. Prose names both models, so their
# identity is pinned here rather than derived (e.g. as "the top two by confounder bacc",
# which would silently re-point at a different pair on a re-run).
SATURATION_PAIR = ("Camelyon", "Hibou-B", "Hibou-L")

# The pretraining-provenance exception (Sec 3.4): the TCGA-only encoder that leads both
# TCGA-containing benchmarks. Same pinning rule as SATURATION_PAIR -- prose names the model
# and its twin, so both are fixed here and every ordinal claim the paragraph makes is
# asserted below rather than assumed.
#
# The twin is the encoder nearest to `model` in probe space once the two k-NN accuracies are
# differenced: the TCGA analogue of the Camelyon saturation pair, showing that the pooled
# probes rank-predict CRoMa without setting its scale. It is derived, not pinned, and
# emitted as \ProvenanceTwinModel: a pinned name went stale twice as the panel grew (the
# run moved from 8 medical centres to PathoROB's 4, then Mettle joined nearer than
# CONCHv1.5). The wide-margin claim is still asserted against whichever encoder it is.
PROVENANCE_PREFIX = "TcgaFourByFour"
PROVENANCE_MODEL = "Midnight-12k"
PROVENANCE_TOP_BIO_DEPTH = 5
PROVENANCE_MIN_FOLD = 2.0  # the twin's CRoMa must be at least this many times smaller
MODEL_METADATA_CSV = Path(__file__).resolve().parent.parent / "bench" / "model_metadata.csv"


_CARDINALS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
              "ten", "eleven", "twelve"]


def _cardinal(n: int) -> str:
    """Small counts spelled out; larger ones stay numerals. ``0`` becomes ``none``."""
    return _CARDINALS[n] if n < len(_CARDINALS) else str(n)


def _span(lo: float, hi: float, decimals: int = 2) -> str:
    r"""Closed interval ``$[lo, hi]$`` for a min--max span or value range in prose.

    Mirrors ``ci_bracket`` (the bracketed CI idiom the tables use) so spans and confidence
    intervals share one look, but routes each endpoint through ``bare_num`` so a ``-0.00``
    boundary (e.g. Prostate's CRoMa max) prints as ``0.00`` rather than a spurious minus.
    Correlation ranges read as ``$\rho\in$[lo, hi]`` / ``$|\rho|$ in [lo, hi]`` in prose.

    Two distinct endpoints that round to the same number gain a decimal, so a narrow range
    (the slide panel's centre accuracy, 0.987 to 0.995) does not print as ``[0.99, 0.99]``.
    """
    if lo != hi:
        while decimals < 4 and _apd_bare(lo, decimals) == _apd_bare(hi, decimals):
            decimals += 1
    return rf"$[{_apd_bare(lo, decimals)}, {_apd_bare(hi, decimals)}]$"


def benchmark_macros(
    prefix: str, df: pd.DataFrame, scale_override: str
) -> tuple[list[str], str]:
    """Render the macro bundle for one persisted benchmark metrics frame."""
    raw = df["croma"].astype(float)
    scale = scale_override if scale_override != "auto" else _detect_scale(raw)
    croma = _to_margin(raw, scale)
    ltm = df["croma_ltm_alpha"].astype(float) if "croma_ltm_alpha" in df else None

    lo, hi = float(croma.min()), float(croma.max())
    # The confounder-dominant *count* is a cross-model statistic and prose already prints it
    # over ``\...RankedNModels``, so it must be counted over the ranked panel too. It matched
    # only because the control happens to be biology-dominant on every benchmark; the day it
    # is not, "7 of 20" would silently become a numerator out of 21. Span/min/max stay over
    # the full panel, where the control is a reported floor rather than a competitor.
    from plotting.style import CONTROL_MODEL as _control

    ranked_df = df[df["model"] != _control]
    ranked_croma = croma[df["model"] != _control]
    n_negative = int((ranked_croma < 0.0).sum())
    # Each scalar: (macro-suffix, body). Add a line here to expose a new value.
    specs = [
        ("CromaSpan", _span(lo, hi)),
        ("CromaMin", _num(lo)),
        ("CromaMax", _num(hi)),
        ("CromaConfounderDominant", str(n_negative)),
        # Spelled out, for prose that must read naturally when the count is zero ("and none
        # on Tolkach-ESCA", not "and 0 on Tolkach-ESCA"). Same guarded number either way.
        ("CromaConfounderDominantWord", _cardinal(n_negative)),
        ("NModels", str(int(len(croma)))),
    ]
    if ltm is not None:
        specs.append(("CromaLtmMax", _num(float(ltm.max()))))  # best (least-negative) tail

    # Confounder-/biology-kNN balanced-accuracy range: prose cites how near-perfectly decodable
    # each signal is for *every* model (e.g. Camelyon confounder "[0.92, 1.00]"), an
    # operating-point diagnostic. Computed over the ranked panel, like every other cross-model
    # statistic here:
    # the natural-image control is the bio-kNN floor on all four tile benchmarks (and the
    # confounder floor on Camelyon/Tolkach), so including it would report the control's number
    # as the panel minimum for prose that reads "across all encoders". It is a reported floor,
    # not a competitor, so it is excluded here as from the counts, correlations and support range.
    if "confounder_knn_bacc" in ranked_df:
        cb = ranked_df["confounder_knn_bacc"].astype(float)
        specs.append(("ConfBaccRange", _span(float(cb.min()), float(cb.max()))))
        # The endpoints at the tables' three decimals, for prose that sits beside a table.
        specs.append(("ConfBaccMin", _num(float(cb.min()), decimals=3)))
        specs.append(("ConfBaccMax", _num(float(cb.max()), decimals=3)))
    if "bio_knn_bacc" in ranked_df:
        bb = ranked_df["bio_knn_bacc"].astype(float)
        specs.append(("BioBaccRange", _span(float(bb.min()), float(bb.max()))))
        specs.append(("BioBaccMin", _num(float(bb.min()), decimals=3)))
        specs.append(("BioBaccMax", _num(float(bb.max()), decimals=3)))

    # Cross-metric rank agreement. These were once emitted by the bootstrap block, which made
    # three macros the live results section cites hostage to an optional experiment artifact:
    # when the bootstrap summary is absent the generator warns and skips, and the paper stops
    # compiling. They are plain Spearman rhos between columns of this very frame -- only their
    # CIs ever needed the bootstrap -- so they belong here, where the source always exists.
    # Cross-model correlations exclude the natural-image control (see plotstyle.CONTROL_MODEL).
    if {"ri", "mari"} <= set(df.columns):
        from plotting.style import CONTROL_MODEL
        from scipy.stats import spearmanr

        ranked = df[df["model"] != CONTROL_MODEL]
        ranked_croma = _to_margin(ranked["croma"].astype(float), scale)
        for suffix, left, right in [
            ("CromaVsRiRho", ranked_croma, ranked["ri"]),
            ("CromaVsMariRho", ranked_croma, ranked["mari"]),
            ("RiVsMariRho", ranked["ri"], ranked["mari"]),
        ]:
            # Table S8 distinguishes near-perfect rank agreement from identical ranks.
            decimals = 3 if suffix == "RiVsMariRho" and prefix in PROBE_BENCHMARKS else 2
            specs.append((suffix, _num(float(spearmanr(left, right).statistic), decimals=decimals)))
        delta = (ranked["mari"].astype(float) - ranked["ri"].astype(float)).abs().max()
        specs.append(("MariRiMaxAbsDelta", _num(float(delta))))
        specs.append(("RankedNModels", str(int(len(ranked)))))
        # Support range over the ranked panel. The control is excluded here and not merely for
        # consistency: it has by far the thinnest structure of either kind, so few of its
        # anchors are SS-dominated and its support is an outlier (Camelyon 68% against a
        # pathology panel of 10--46%). Including it would blunt the very point the range makes.
        if "support" in ranked.columns:
            support = ranked["support"].astype(float)
            specs.append(
                ("SupportRange", rf"$[{support.min() * 100:.0f}, {support.max() * 100:.0f}]\%$")
            )

    # Leader bundle: the model with the highest (least-negative) CRoMa. Lets prose cite the
    # leader's own scalars (name, CRoMa, biological k-NN accuracy, support) without drift.
    leader = df.loc[croma.idxmax()]
    specs.append(("BestModel", str(leader["model"])))
    specs.append(("BestCroma", _num(hi)))  # == CromaMax, named for prose readability
    if "bio_knn_bacc" in df:
        specs.append(("BestBioBacc", _num(float(leader["bio_knn_bacc"]), decimals=3)))
    if "support" in df:
        support = float(leader["support"])
        specs.append(("BestSupport", rf"{support * 100:.1f}\%"))

    lines = [rf"\newcommand{{\{prefix}{suffix}}}{{{body}}}" for suffix, body in specs]
    return lines, scale


def _ss_shell_macros(prefix: str, df: pd.DataFrame) -> list[str]:
    """SS-shell local-entanglement scalars (concern 6) from the typed-rank summary.

    Quotes the prevalence at the highest-CRoMa (leader) and least-entangled models to
    make the "even CRoMa leaders are locally SS-saturated" point, plus the rank
    correlations that establish "related, not redundant" rather than independence.
    """
    from scipy.stats import spearmanr

    from plotting.style import CONTROL_MODEL

    pocket_col = f"ss_pocket_frac_k{SS_POCKET_K}"
    # Ranked panel: the leader claim and both rank correlations compare models, so the
    # natural-image control -- a floor, not a competitor -- is excluded (see CONTEXT.md).
    sub = df[df["croma"].notna() & (df["model"] != CONTROL_MODEL)].copy()
    leader = sub.loc[sub["croma"].idxmax()]
    least = sub.loc[sub[pocket_col].idxmin()]
    depth_rho, _ = spearmanr(sub["croma"], sub["ss_depth_med"])
    pocket_rho, _ = spearmanr(sub["croma"], sub[pocket_col])
    specs = [
        ("SsPocketK", str(SS_POCKET_K)),
        ("SsLeaderModel", str(leader["model"])),
        ("SsLeaderPocketFrac", _pct(float(leader[pocket_col]))),
        ("SsLeastPocketFrac", _pct(float(least[pocket_col]))),
        ("SsDepthCromaRho", _num(float(depth_rho))),
        ("SsPocketCromaRho", _num(float(pocket_rho))),
    ]
    return [rf"\newcommand{{\{prefix}{suffix}}}{{{body}}}" for suffix, body in specs]


def _pvalue(pvalue: float, floor: float = 0.01) -> str:
    """Math-mode p-value; anything under ``floor`` is reported as an inequality."""
    return rf"${{<}}{floor:g}$" if pvalue < floor else f"${pvalue:.2f}$"


def _frac_negative(results_dir: Path, model: str) -> float:
    """F(0): the confounder-dominant fraction, read off a model's per-sample CRoMa.

    The distribution is found through the run's layout (``results_dir`` plus the registry
    ``model`` name), not through the row's recorded ``croma_samples_path``, which names the
    checkout that ran the benchmark. Closed boundary (an exact zero is confounder-dominant)
    over the defined occurrences only -- the definition ``CRoMaResult.f0`` computes inside
    the library.
    """
    import numpy as np

    import layout

    path = layout.sample_distribution_path(results_dir, "croma", model)
    values = pd.Series(np.load(path).astype(float))
    margin = _to_margin(values, _detect_scale(values))
    defined = margin[np.isfinite(margin)]
    return float((defined <= 0.0).mean())


def _probe_macros(
    prefix: str, df: pd.DataFrame, results_dir: Path
) -> tuple[list[str], list[float]]:
    """Rank correlations between confounder decodability and each robustness statistic.

    ``results_dir`` is the directory of the ``metrics.csv`` that ``df`` was read from; each
    model's F(0) is read from the distribution stored there. Returns the macro lines plus
    the |rho| of the *pooled* targets, so ``build`` can quote a single across-benchmark
    range for them.
    """
    from plotting.style import CONTROL_MODEL, registry_model_name
    from scipy.stats import spearmanr

    df = df[df["model"] != CONTROL_MODEL].copy()
    # ``df`` carries published names; the run stored each distribution under its registry name.
    df["f0"] = [_frac_negative(results_dir, registry_model_name(m)) for m in df["model"]]
    probe = df["confounder_knn_bacc"].astype(float)

    lines, pooled = [], []
    for column, suffix in [*PROBE_POOLED_TARGETS, PROBE_TAIL_TARGET]:
        rho, pvalue = spearmanr(probe, df[column].astype(float))
        lines.append(rf"\newcommand{{\{prefix}Probe{suffix}Rho}}{{{_num(float(rho), decimals=2)}}}")
        if (column, suffix) == PROBE_TAIL_TARGET:
            lines.append(rf"\newcommand{{\{prefix}Probe{suffix}P}}{{{_pvalue(float(pvalue))}}}")
        else:
            pooled.append(abs(float(rho)))

    # The biological probe, for contrast: it explains far less of the CRoMa spread than the
    # confounder probe does, which is what licenses "not explained by biological accuracy".
    bio_rho, _ = spearmanr(df["bio_knn_bacc"].astype(float), df["croma"].astype(float))
    lines.append(rf"\newcommand{{\{prefix}BioProbeCromaRho}}{{{_num(float(bio_rho), decimals=2)}}}")
    lines.append(rf"\newcommand{{\{prefix}ProbeNModels}}{{{len(df)}}}")

    sat_prefix, low, high = SATURATION_PAIR
    if prefix == sat_prefix and {low, high} <= set(df["model"]):
        pair = df.set_index("model").loc[[low, high]]
        bacc_gap = float(pair["confounder_knn_bacc"].diff().iloc[-1])
        croma_gap = float(pair["croma"].diff().iloc[-1])
        lines += [
            rf"\newcommand{{\{prefix}SaturationBaccGap}}{{{_num(abs(bacc_gap), decimals=4)}}}",
            rf"\newcommand{{\{prefix}SaturationCromaGap}}{{{_num(abs(croma_gap))}}}",
            rf"\newcommand{{\{prefix}SaturationCromaLow}}{{{_num(float(pair.loc[low, 'croma']))}}}",
            rf"\newcommand{{\{prefix}SaturationCromaHigh}}{{{_num(float(pair.loc[high, 'croma']))}}}",
        ]
    return lines, pooled


def _provenance_macros(df: pd.DataFrame) -> list[str]:
    """Scalars for the pretraining-provenance paragraph (Sec 3.4), with its claims asserted.

    The paragraph argues that neither pooled probe explains ``PROVENANCE_MODEL``'s lead: it
    has the panel's *best* biology (so the margin is not bought by surrendering class
    separation) yet is *not* the least centre-decodable encoder (so it is not bought by
    invariance alone). Its declared robustness-targeted fine-tune may improve centre
    invariance without invalidating that parent-model argument. What distinguishes the
    leader is the joint position, and the twin shows the probes fix a ranking but not a scale.

    Every one of those is an ordinal claim over a frame that moves whenever the benchmark is
    re-run, so each is checked here. The previous hand-typed version asserted the exact
    opposite ("the lowest biological accuracy among the leading encoders", "the least
    decodable of all 16") and nothing caught it.
    """
    from plotting.style import CONTROL_MODEL

    d = df[df["model"] != CONTROL_MODEL].copy()
    d["croma"] = croma_as_margin(d["croma"])
    d["gap"] = d["bio_knn_bacc"].astype(float) - d["confounder_knn_bacc"].astype(float)
    d = d.set_index("model")

    model = PROVENANCE_MODEL
    metadata = pd.read_csv(MODEL_METADATA_CSV, keep_default_na=False, na_values=[])
    fine_tunes = metadata[
        (metadata["parent_model"] == model)
        & (metadata["variant_role"] == "robustness-finetune")
    ]["model"].tolist()
    if len(fine_tunes) != 1:
        raise CaptionClaimError(
            f"Sec 3.4 expects one robustness-targeted child of {model} in "
            f"{MODEL_METADATA_CSV}; got {fine_tunes}."
        )
    fine_tune = str(fine_tunes[0])
    if model not in d.index:
        raise CaptionClaimError(f"Sec 3.4 names {model!r}, absent from the ranked panel.")
    others = d.drop(index=model)

    if d["croma"].idxmax() != model:
        raise CaptionClaimError(
            f"Sec 3.4 calls {model} the benchmark's CRoMa leader; it is {d['croma'].idxmax()}."
        )
    if d["bio_knn_bacc"].idxmax() != model:
        raise CaptionClaimError(
            f"Sec 3.4 claims {model} has the panel's highest biological k-NN accuracy; "
            f"{d['bio_knn_bacc'].idxmax()} does."
        )
    least_conf = d["confounder_knn_bacc"].idxmin()
    if least_conf == model:
        raise CaptionClaimError(
            f"Sec 3.4 argues {model}'s lead is not bought by centre-invariance alone, which "
            "rests on it NOT being the least centre-decodable encoder. It now is."
        )
    top_bio = d["bio_knn_bacc"].nlargest(PROVENANCE_TOP_BIO_DEPTH).index
    top_bio_least_conf = d.loc[top_bio, "confounder_knn_bacc"].idxmin()
    allowed = {model}
    if fine_tune in d.index:
        allowed.add(fine_tune)
    if top_bio_least_conf not in allowed:
        raise CaptionClaimError(
            "Sec 3.4's original 'alone resists centre decoding' guard now treats "
            f"{fine_tune} explicitly as {model}'s "
            "robustness-targeted child; neither family member is now least "
            f"centre-decodable among the top {PROVENANCE_TOP_BIO_DEPTH} biological "
            f"encoders ({top_bio_least_conf} is)."
        )
    twin = str((others["gap"] - d.loc[model, "gap"]).abs().idxmin())
    fold = float(d.loc[model, "croma"] / d.loc[twin, "croma"])
    if fold < PROVENANCE_MIN_FOLD:
        raise CaptionClaimError(
            f"Sec 3.4 rests on {model} out-scoring its probe-space twin {twin} by a wide "
            f"margin; the ratio is now {fold:.2f}x, under {PROVENANCE_MIN_FOLD}x."
        )

    next_bio = others["bio_knn_bacc"].idxmax()
    specs = [
        ("Model", model),
        ("BioBacc", _num(float(d.loc[model, "bio_knn_bacc"]), decimals=3)),
        ("ConfBacc", _num(float(d.loc[model, "confounder_knn_bacc"]), decimals=3)),
        ("Gap", _num(float(d.loc[model, "gap"]), decimals=3)),
        ("LeastConfModel", str(least_conf)),
        ("LeastConfBacc", _num(float(d.loc[least_conf, "confounder_knn_bacc"]), decimals=3)),
        ("TopBioDepth", str(PROVENANCE_TOP_BIO_DEPTH)),
        ("NextBioModel", str(next_bio)),
        ("NextBioBacc", _num(float(d.loc[next_bio, "bio_knn_bacc"]), decimals=3)),
        ("NextBioConfBacc", _num(float(d.loc[next_bio, "confounder_knn_bacc"]), decimals=3)),
        ("TwinModel", twin),
        ("TwinGap", _num(float(d.loc[twin, "gap"]), decimals=3)),
        ("TwinCroma", _num(float(d.loc[twin, "croma"]))),
        ("RunnerUpModel", str(others["croma"].idxmax())),
        ("RunnerUpCroma", _num(float(others["croma"].max()))),
        ("CromaFold", f"${fold:.1f}\\times$"),
    ]
    if fine_tune in d.index:
        specs.extend(
            [
                ("FineTuneModel", fine_tune),
                ("FineTuneParent", model),
                (
                    "FineTuneBioBacc",
                    _num(float(d.loc[fine_tune, "bio_knn_bacc"]), decimals=3),
                ),
                (
                    "FineTuneConfBacc",
                    _num(float(d.loc[fine_tune, "confounder_knn_bacc"]), decimals=3),
                ),
                ("FineTuneCroma", _num(float(d.loc[fine_tune, "croma"]))),
            ]
        )
    return [rf"\newcommand{{\Provenance{suffix}}}{{{body}}}" for suffix, body in specs]


def _provenance_overlap_macros() -> list[str]:
    """The Tolkach-ESCA half of Sec 3.4: within-benchmark localisation to the TCGA cohort.

    Two claims, both asserted: ``PROVENANCE_MODEL`` has the largest TCGA boost, and it still
    leads once the TCGA cohort is dropped -- the sentence that makes the lead "amplified,
    rather than created" by pretraining overlap. The prose used to cite the *whole-benchmark*
    CRoMa (``\\TolkachCromaMax``, $0.58$) for the second claim, which is a different quantity
    from the TCGA-free subset median ($0.60$) it purported to report.

    Note the two runner-ups are different models and must not be conflated: the runner-up by
    boost (how much the TCGA cohort flatters a model) is not the runner-up by subset CRoMa
    (who else is robust once TCGA is gone).
    """
    from _overlap import rows as overlap_rows

    r = overlap_rows(include_control=False).set_index("model")
    model = PROVENANCE_MODEL
    if r["boost"].idxmax() != model:
        raise CaptionClaimError(
            f"Sec 3.4 credits {model} with the largest TCGA boost; {r['boost'].idxmax()} has it."
        )
    if r["rest"].idxmax() != model:
        raise CaptionClaimError(
            f"Sec 3.4 says {model}'s lead survives dropping the TCGA cohort; on the remaining "
            f"three it is now behind {r['rest'].idxmax()}."
        )
    boost_up = r.drop(index=model)["boost"].idxmax()
    rest_up = r.drop(index=model)["rest"].idxmax()
    specs = [
        ("TolkachRest", _num(float(r.loc[model, "rest"]))),
        ("TolkachTcga", _num(float(r.loc[model, "tcga"]))),
        ("TolkachBoost", f"${r.loc[model, 'boost']:.1f}\\times$"),
        ("TolkachBoostRunnerUpModel", str(boost_up)),
        ("TolkachBoostRunnerUp", f"${r.loc[boost_up, 'boost']:.2f}\\times$"),
        ("TolkachRestRunnerUpModel", str(rest_up)),
        ("TolkachRestRunnerUp", _num(float(r.loc[rest_up, "rest"]))),
    ]
    return [rf"\newcommand{{\Provenance{suffix}}}{{{body}}}" for suffix, body in specs]


def _apd_macros(df: pd.DataFrame) -> list[str]:
    """Per-benchmark Spearman cells for nIPD and the APD continuity analysis."""
    from _apd import Apd

    apd = Apd(corr=df)
    lines = [
        rf"\newcommand{{\ApdNModels}}{{{apd.n_models}}}",
        rf"\newcommand{{\PcabiopApdNModels}}{{{apd.n('pcabiop')}}}",
    ]
    for target, t_suffix in APD_TARGET_MACRO.items():
        for metric, m_suffix in APD_METRIC_MACRO.items():
            scoped = (df[(df["target"] == target) & (df["metric"] == metric)]
                      .set_index("scope")["spearman"])
            for scope, s_suffix in APD_SCOPE_MACRO.items():
                if scope not in scoped.index:
                    continue
                macro = f"{t_suffix}{m_suffix}{s_suffix}"
                lines.append(rf"\newcommand{{\{macro}}}{{{_apd_bare(float(scoped[scope]))}}}")
            bench = [float(scoped[b]) for b in APD_RANGE_BENCHMARKS if b in scoped.index]
            if bench:
                lo, hi = _apd_bare(min(bench)), _apd_bare(max(bench))
                lines.append(rf"\newcommand{{\{t_suffix}{m_suffix}Range}}{{$[{lo}, {hi}]$}}")
    return lines


def _apd_ci_macros(df: pd.DataFrame, design: str) -> list[str]:
    """CI bounds of the headline rho(median CRoMa, nIPD_ID) per tile benchmark.

    ``design`` is the interval tab:apd-correlation renders (``generate_apd_floats.CI_DESIGN``),
    so the text quotes the bracket the table shows.
    """
    lo_col, hi_col = ("two_level_lo", "two_level_hi") if design == "two-level" else (
        "ci_lo", "ci_hi")
    rows = df[(df["target"] == "nipd_id") & (df["metric"] == "croma")].set_index("scope")
    lines = [f"% rho(CRoMa, nIPD_ID): 95% {design}-bootstrap CI bounds (tab:apd-correlation)"]
    for scope in APD_CI_SCOPES:
        if scope not in rows.index:
            raise CaptionClaimError(f"no rho(CRoMa, nIPD_ID) row for {scope}")
        lo, hi = float(rows.loc[scope, lo_col]), float(rows.loc[scope, hi_col])
        name = f"NipdIdCroma{APD_SCOPE_MACRO[scope]}"
        lines += [
            rf"\newcommand{{\{name}Ci}}{{$[{_apd_bare(lo)}, {_apd_bare(hi)}]$}}",
            rf"\newcommand{{\{name}CiLo}}{{{_apd_bare(lo)}}}",
            rf"\newcommand{{\{name}CiHi}}{{{_apd_bare(hi)}}}",
        ]
    return lines


def _apd_block(root: Path) -> list[str]:
    """The downstream-validation macros. A missing study output raises: they are cited."""
    from generate_apd_floats import CI_DESIGN

    apd_path, apd_study_path = root / APD_CORRELATION_CSV, root / APD_STUDY_CSV
    for path in (apd_path, apd_study_path):
        if not path.exists():
            raise FileNotFoundError(
                f"missing {path}; run scripts/studies/apd/apd_experiment.py, then "
                "apd_croma_correlation.py"
            )
    corr = pd.read_csv(apd_path)
    return (
        _apd_macros(corr)
        + _apd_ci_macros(corr, CI_DESIGN)
        + _pcabiop_nipd_macros(pd.read_csv(apd_study_path))
    )


def _grade_matched_macros(study) -> list[str]:
    """PCaBiop grade-matched SO pools: per-encoder grade effect and pool medians, and the
    cancer slides per ISUP grade per provider. Numbers only; no verdicts."""
    from _grade_matched import macro_suffix

    lines = []
    for model, row in study.pooled.iterrows():
        suffix = macro_suffix(str(model))
        for column, name in (
            ("delta_grade", "Delta"),
            ("matched_median", "MatchedMedian"),
            ("random_median", "RandomMedian"),
        ):
            lines.append(
                rf"\newcommand{{\GradeMatched{suffix}{name}}}{{{_num(float(row[column]), 3)}}}"
            )
    for provider, by_grade in study.meta["cancer_slides_per_grade"].items():
        for grade, count in by_grade.items():
            lines.append(
                rf"\newcommand{{\GradeMatched{macro_suffix(provider)}"
                rf"Grade{macro_suffix(grade)}Slides}}{{{int(count)}}}"
            )
    return lines


def _nipd_auroc_macros(study) -> list[str]:
    """nIPD from AUROC beside balanced accuracy (tab:nipd-auroc): the agreement rho per
    cohort x regime, and the in-domain rho(CRoMa, nIPD from AUROC) per cohort -- with its
    interval and BH q on the tile cohorts, with its exact p on the descriptive PCaBiop."""
    from _nipd_auroc import SLIDE_COHORT, interval, significance

    lines = [rf"\newcommand{{\NipdAurocNModels}}{{{study.n_ranked}}}"]
    for scope, s_suffix in APD_SCOPE_MACRO.items():
        for regime, r_suffix in (("id", "Id"), ("ood", "Ood")):
            rho = float(study.cell(scope, regime, "nipd_auroc", "nipd_balacc")["rho"])
            lines.append(
                rf"\newcommand{{\NipdAurocAgreement{r_suffix}{s_suffix}}}{{{_apd_bare(rho)}}}"
            )
        row = study.cell(scope, "id", "croma", "nipd_auroc")
        macro = f"NipdAurocIdCroma{s_suffix}"
        lines.append(rf"\newcommand{{\{macro}}}{{{_apd_bare(float(row['rho']))}}}")
        if scope == SLIDE_COHORT:
            lines.append(
                rf"\newcommand{{\{macro}P}}{{{significance('p', float(row['p_value']))}}}"
            )
        else:
            ci = interval(float(row["ci_lo"]), float(row["ci_hi"]))
            lines.append(rf"\newcommand{{\{macro}Ci}}{{{ci}}}")
            lines.append(
                rf"\newcommand{{\{macro}Q}}{{{significance('q', float(row['q_value']))}}}"
            )
    agreement = study.cell("tolkach", "ood", "nipd_auroc", "nipd_balacc")
    lo, hi = (_num(float(agreement[key]), 2) for key in ("ci_lo", "ci_hi"))
    lines.append(rf"\newcommand{{\TolkachOodEndpointAgreementCi}}{{{lo} to {hi}}}")
    held_out = study.reduction.query("dataset == 'tolkach' and regime == 'ood' and not control")
    losses = held_out[["nipd_auroc", "nipd_balacc"]]
    near_zero = losses.abs().le(0.01).all(axis=1).sum()
    lines.append(rf"\newcommand{{\TolkachOodBothWithinOnePct}}{{{near_zero}}}")
    return lines


#: Batch-mixing baselines (tab:silhouette-baselines): rho with in-domain nIPD for CRoMa and
#: each baseline, and the head-to-head differences, each with its CI bounds.
SILHOUETTE_METRIC_MACRO = {"croma": "Croma", "batch_asw": "BatchAsw", "ilisi": "Ilisi"}


def _silhouette_baseline_macros(baselines) -> list[str]:
    """``\\BaselinesNipdId<Metric><Scope>`` and ``\\BaselinesDelta<Baseline><Scope>``, each
    with ``Lo``/``Hi`` bounds, from the study table the float is rendered from. iLISI also
    has ``...IlisiAsReturned<Scope>`` for its rows ranked without the tie at the floor."""
    specs = [("downstream", "BaselinesNipdId", m, "") for m in SILHOUETTE_METRIC_MACRO]
    specs += [("head_to_head", "BaselinesDelta", m, "") for m in ("batch_asw", "ilisi")]
    # iLISI again with its values ranked as returned, without the tie at the floor.
    specs += [
        ("downstream_as_returned", "BaselinesNipdId", "ilisi", "AsReturned"),
        ("head_to_head_as_returned", "BaselinesDelta", "ilisi", "AsReturned"),
    ]
    lines = []
    for dataset in baselines.cohorts:
        scope = APD_SCOPE_MACRO[dataset]
        for kind, family, metric, variant in specs:
            row = baselines.row(dataset, kind, metric)
            name = f"{family}{SILHOUETTE_METRIC_MACRO[metric]}{variant}{scope}"
            for column, suffix in (("estimate", ""), ("ci_lo", "Lo"), ("ci_hi", "Hi")):
                lines.append(rf"\newcommand{{\{name}{suffix}}}{{{_apd_bare(float(row[column]))}}}")
    return lines


def _silhouette_block(root: Path, apd_path: Path) -> list[str]:
    """The batch-mixing baseline macros, from the study artifacts under ``root``.

    Never warns-and-skips: a missing study artifact raises here and fails the build.
    ``apd_path`` is the ``apd_correlation.csv`` the APD macros were read from, so the check
    that CRoMa's row equals tab:apd-correlation's compares exactly the file they came from.
    """
    import generate_silhouette_baselines_table as _silhouette

    inputs = {**_silhouette.paths_under(root), "apd_correlation_csv": apd_path}
    silhouette = _silhouette.load(**inputs)
    silhouette.assert_croma_matches_apd_correlation()
    return _silhouette_baseline_macros(silhouette)


#: The benchmark the slide encoders are scored on.
SLIDE_PANEL_BENCHMARK = "Panda"
#: Macro suffix of each slide encoder, for the PCaBiop values prose quotes by encoder.
SLIDE_MODEL_SUFFIX = {
    "MOOZY": "Moozy",
    "PRISM": "Prism",
    "PRISM2": "PrismTwo",
    "Prov-GigaPath": "ProvGigaPath",
    "TITAN": "Titan",
}
#: Written by ``figures/croma_planview_figure.py`` beside the plane it draws.
PLANVIEW_RADII_REL = f"{by_prefix(SLIDE_PANEL_BENCHMARK).studies_rel}/croma_planview_radii.csv"
PLANVIEW_REMEDY = "run scripts/repro/figures/croma_planview_figure.py"


def _two_significant(value: float) -> str:
    """``value`` (positive) to two significant figures, trailing zero kept: ``0.010``, ``0.80``."""
    rounded = float(f"{value:.2g}")  # round first: 0.00999 is 0.010, not 0.0100
    return f"{rounded:.{max(0, 1 - math.floor(math.log10(rounded)))}f}"


def _slide_encoder_macros(metrics: pd.DataFrame, croma: pd.Series) -> list[str]:
    """PCaBiop median, biological balanced accuracy and lower-tail mean by encoder."""
    if set(croma.index) != set(SLIDE_MODEL_SUFFIX):
        raise CaptionClaimError(
            f"the per-encoder PCaBiop macros expect {sorted(SLIDE_MODEL_SUFFIX)}, "
            f"got {sorted(croma.index)}"
        )
    lines = [
        rf"\newcommand{{\Pcabiop{suffix}Croma}}{{{_num(float(croma[model]))}}}"
        for model, suffix in SLIDE_MODEL_SUFFIX.items()
    ]
    rows = metrics.set_index("model")
    for model, suffix in SLIDE_MODEL_SUFFIX.items():
        for column, metric, decimals in (
            ("bio_knn_bacc", "BioBacc", 3),
            ("croma_ltm_alpha", "Ltm", 2),
        ):
            value = _num(float(rows.loc[model, column]), decimals)
            lines.append(rf"\newcommand{{\Pcabiop{suffix}{metric}}}{{{value}}}")
    return lines


def _planview_macros(radii: pd.DataFrame, croma: pd.Series) -> list[str]:
    """Median typed-distance radii of the PCaBiop plan view (``fig:croma-geometry-planview``).

    ``radii`` is the figure script's table and ``croma`` the run's median margins. A table
    whose margins are not the run's was drawn from other embeddings and raises.
    """
    table = radii.set_index("model")
    if set(table.index) != set(SLIDE_MODEL_SUFFIX):
        raise CaptionClaimError(
            f"{PLANVIEW_RADII_REL} holds {sorted(table.index)}, the slide panel is "
            f"{sorted(SLIDE_MODEL_SUFFIX)}: {PLANVIEW_REMEDY}."
        )
    # Older figure exports used margins recomputed from float64 distances.
    stale = [m for m in table.index if abs(table.loc[m, "median_croma"] - croma[m]) > 1e-4]
    if stale:
        raise CaptionClaimError(
            f"{PLANVIEW_RADII_REL} was drawn from other embeddings than the run for "
            f"{sorted(stale)}: {PLANVIEW_REMEDY}."
        )
    radius = table["median_radius"].astype(float)
    lines = [
        rf"\newcommand{{\PcabiopPlanviewRadius{suffix}}}{{${_two_significant(radius[model])}$}}"
        for model, suffix in SLIDE_MODEL_SUFFIX.items()
    ]
    lines += [
        rf"\newcommand{{\PcabiopPlanviewRadiusMin}}{{${_two_significant(radius.min())}$}}",
        rf"\newcommand{{\PcabiopPlanviewRadiusMinModel}}{{{radius.idxmin()}}}",
        rf"\newcommand{{\PcabiopPlanviewRadiusMax}}{{${_two_significant(radius.max())}$}}",
        rf"\newcommand{{\PcabiopPlanviewRadiusMaxModel}}{{{radius.idxmax()}}}",
        rf"\newcommand{{\PcabiopPlanviewRadiusSpread}}{{${radius.max() / radius.min():.0f}$}}",
    ]
    return lines


def _load_planview_macros(root: Path, croma: pd.Series) -> list[str]:
    path = root / PLANVIEW_RADII_REL
    if not path.exists():
        raise CaptionClaimError(f"missing {path}: {PLANVIEW_REMEDY}.")
    return _planview_macros(pd.read_csv(path), croma)


def _pcabiop_nipd_macros(df: pd.DataFrame) -> list[str]:
    """Model-level PCaBiop/PAR values cited in the external-validation paragraph."""
    rows = df[df["dataset"] == "pcabiop"].set_index("model")
    required = set(SLIDE_MODEL_SUFFIX)
    if set(rows.index) != required:
        raise CaptionClaimError(
            f"PCaBiop nIPD paragraph expects {sorted(required)}, got {sorted(rows.index)}"
        )

    lines = []
    for model, suffix in SLIDE_MODEL_SUFFIX.items():
        for column, metric in (("nipd_id", "NipdId"), ("nipd_ood", "NipdOod")):
            lines.append(
                rf"\newcommand{{\Pcabiop{suffix}{metric}}}"
                rf"{{${_apd_bare(float(rows.loc[model, column]) * 100, 1)}\%$}}"
            )

    prov = rows.loc["Prov-GigaPath"]
    lines.extend(
        [
            rf"\newcommand{{\PcabiopProvGigaPathOodBaseline}}"
            rf"{{{float(prov['ood_baseline']):.3f}}}",
            rf"\newcommand{{\PcabiopProvGigaPathApdOod}}"
            rf"{{${_apd_bare(float(prov['apd_ood']) * 100, 1)}\%$}}",
        ]
    )
    return lines


# The benchmarks the headline "rankings are consistent across datasets" claim ranges over.
# Deliberately ONE benchmark per source cohort. `TcgaTwoByTwo` is omitted, not forgotten:
# it and `TcgaFourByFour` are two views of TCGA, and their CRoMa rankings agree at rho=0.99
# -- far above any genuinely cross-cohort pair (next highest 0.94). Averaging both in would
# let a within-cohort pair masquerade as evidence of cross-cohort transfer and lift the mean
# from 0.90 to 0.92. The claim is about transfer between cohorts, so only cross-cohort pairs
# may enter it.
CROSS_COHORT_BENCHMARKS = ["Camelyon", "Tolkach", "TcgaFourByFour"]


def _rank_frontier_macros(current: "RankPareto") -> list[str]:
    """Name the cross-benchmark mean-rank Pareto frontier the overview figure rings.

    I/O-free so committed tests can exercise it without the git-ignored benchmark tree; it
    reads ``RankPareto.frontier``, the same property that rings the generated figure. An
    empty frontier is a broken input, never a sentence.
    """
    frontier = sorted(current.frontier)
    if not frontier:
        raise CaptionClaimError("the cross-benchmark rank frontier is empty.")
    return [
        rf"\newcommand{{\TileRankFrontierNModels}}{{{len(frontier)}}}",
        rf"\newcommand{{\TileRankFrontierModels}}{{{', '.join(frontier)}}}",
    ]


def _uncertainty_block(study) -> list[str]:
    """The bootstrap-uncertainty macros, naming the live mean-rank frontier's members."""
    import _uncertainty
    from _rank_pareto import load as load_rank_pareto

    return _uncertainty.macros(study, load_rank_pareto().frontier)


def _load_rank_frontier_macros() -> list[str]:
    """Load live benchmark ranks for the canonical local paper build."""
    from _rank_pareto import load as load_rank_pareto

    return _rank_frontier_macros(load_rank_pareto())


def _load_finetune_pair_macros(root: Path) -> list[str]:
    """Fine-tune minus parent differences (supp tab:finetune-pairs).

    Unconditional: ``_finetune_pairs.load`` raises when the study is missing, no longer
    matches the metadata's pairs, or predates a re-run of the inputs it read, so a missing or
    stale input fails the build instead of dropping or staling macros a sentence may cite.
    """
    import _finetune_pairs

    path = root / _finetune_pairs.CSV.relative_to(_finetune_pairs.REPO)
    return _finetune_pairs.macro_lines(_finetune_pairs.load(path, root=root))


def _cross_cohort_macros(
    croma: dict[str, pd.Series], panel_sizes: dict[str, int], uncertainty=None
) -> list[str]:
    """Panel sizes and the cross-cohort CRoMa rank-agreement cited by the abstract and intro.

    Correlations are cross-model, so the natural-image control is excluded; the tile-panel
    count reported alongside them is therefore the ranked panel, not the full 26. With the
    bootstrap-uncertainty study (``_uncertainty.Study``), the encoder-bootstrap CIs of the mean
    and of each pair follow, after checking the study scored the same rhos.
    """
    import itertools

    from plotting.style import CONTROL_MODEL
    from scipy.stats import spearmanr

    present = [b for b in CROSS_COHORT_BENCHMARKS if b in croma]
    if len(present) < 2:
        print("warning: too few cohorts for cross-cohort rho, skipping", file=sys.stderr)
        return []

    shared = sorted(set.intersection(*(set(croma[b].index) for b in present)) - {CONTROL_MODEL})
    by_pair = {
        frozenset((a, b)): float(spearmanr(croma[a][shared], croma[b][shared]).statistic)
        for a, b in itertools.combinations(present, 2)
    }
    rhos = list(by_pair.values())
    mean_rho = sum(rhos) / len(rhos)

    specs = [
        ("CrossCohortRhoMean", _num(mean_rho)),
        ("CrossCohortRhoRange", _span(min(rhos), max(rhos))),
        ("CrossCohortNBenchmarks", str(len(present))),
        ("TileRankedNModels", str(len(shared))),
    ]
    if SLIDE_PANEL_BENCHMARK in panel_sizes:
        specs.append(("SlideNModels", str(panel_sizes[SLIDE_PANEL_BENCHMARK])))

    print(
        f"{'cross-cohort':16s}        -> {len(specs)} macros "
        f"(n={len(shared)}, {len(rhos)} pairs over {present})",
        file=sys.stderr,
    )
    lines = ["% Cross-cohort CRoMa rank agreement + panel sizes (abstract, introduction)"] + [
        rf"\newcommand{{\{suffix}}}{{{body}}}" for suffix, body in specs
    ]
    if uncertainty is not None:
        import _uncertainty

        lines += _uncertainty.cross_cohort_ci_macros(uncertainty, by_pair)
    return lines


def _format_prose_ranges(tex: str) -> str:
    """Format descriptive range macros; leave confidence intervals unchanged."""
    pattern = r'(\\newcommand\{\\[A-Za-z]+(?:Range|Span)\}\{)\$\[(-?\d+(?:\.\d+)?), (-?\d+(?:\.\d+)?)\](\\%)?\$(\})'

    def replace(match: re.Match) -> str:
        prefix, lo, hi, unit, suffix = match.groups()
        separator = ' to ' if lo.startswith('-') or hi.startswith('-') else '--'
        return prefix + f'${lo}$' + separator + f'${hi}{unit or ""}$' + suffix

    return re.sub(pattern, replace, tex)


def build(benchmarks: list[tuple[str, str]], root: Path, scale_override: str) -> str:
    out = [
        "% AUTO-GENERATED by scripts/repro/generate_paper_values.py -- do not edit by hand.",
        "% Re-run after regenerating the faithful metrics; cite e.g. \\CamelyonCromaSpan in prose.",
    ]
    # MaRI versus RI. Unlike the optional study blocks below, this one never warns-and-skips:
    # its scalars are cited inline, and load() raises when the study has not been run.
    import _mari_vs_ri

    out.extend(_mari_vs_ri.macros(_mari_vs_ri.load(root)))
    pooled_probe_rhos: list[float] = []
    croma_by_prefix: dict[str, pd.Series] = {}
    panel_sizes: dict[str, int] = {}
    slide_metrics = None
    for prefix, rel in benchmarks:
        path = root / rel
        if not path.exists():
            print(f"warning: missing {path}, skipping {prefix}", file=sys.stderr)
            continue
        # The runs store registry identities; every macro built from this frame is a
        # published surface, so the restyle happens at the load.
        df = published_models(pd.read_csv(path))
        lines, scale = benchmark_macros(prefix, df, scale_override)
        out.append(f"% {prefix}: {rel} (scale={scale})")
        out.extend(lines)
        print(f"{prefix:16s} scale={scale:6s} -> {len(lines)} macros", file=sys.stderr)

        croma_by_prefix[prefix] = pd.Series(
            _to_margin(df["croma"].astype(float), scale).to_numpy(), index=df["model"]
        )
        panel_sizes[prefix] = len(df)
        if prefix == SLIDE_PANEL_BENCHMARK:
            slide_metrics = df

        if prefix in PROBE_BENCHMARKS:
            probe_lines, pooled = _probe_macros(prefix, df, path.parent)
            pooled_probe_rhos.extend(pooled)
            out.append(f"% {prefix} confounder-probe collapse (Sec 3.3)")
            out.extend(probe_lines)
            print(f"{prefix + ' probe':16s}        -> {len(probe_lines)} macros", file=sys.stderr)

        # Unlike the optional study blocks below, this one never warns-and-skips: its source
        # is the benchmark's own metrics.csv, which we have just read. A missing prefix here
        # means the manifest no longer carries the benchmark Sec 3.4 is written about.
        if prefix == PROVENANCE_PREFIX:
            prov_lines = _provenance_macros(df)
            out.append(f"% {prefix} pretraining-provenance exception (Sec 3.4)")
            out.extend(prov_lines)
            print(f"{'provenance':16s}        -> {len(prov_lines)} macros", file=sys.stderr)

    # Per-encoder slide values cited by name in the manuscript and supplement. A
    # missing run was warned about and skipped above, but with the run present a missing or
    # stale radii table fails the build, since the plan-view caption cites it.
    if slide_metrics is not None:
        slide_croma = croma_by_prefix[SLIDE_PANEL_BENCHMARK]
        out.append("% PCaBiop per-encoder results and plan-view radii (fig:croma-geometry-planview)")
        out.extend(_slide_encoder_macros(slide_metrics, slide_croma))
        out.extend(_load_planview_macros(root, slide_croma))

    if pooled_probe_rhos:
        lo, hi = min(pooled_probe_rhos), max(pooled_probe_rhos)
        out.append("% Across-benchmark |rho| range for the pooled scores vs the confounder probe")
        out.append(rf"\newcommand{{\ProbePooledRhoRange}}{{{_span(lo, hi)}}}")

    # Bootstrap uncertainty (the supplement's tables and the cross-cohort CIs). Like MaRI
    # versus RI above, it never warns-and-skips: _uncertainty.load raises when a study is absent.
    import _uncertainty

    uncertainty = _uncertainty.load(root)
    out.extend(_cross_cohort_macros(croma_by_prefix, panel_sizes, uncertainty))
    out.append("% Cross-benchmark mean-rank Pareto frontier (fig:croma-pareto-rank)")
    out.extend(_load_rank_frontier_macros())
    unc_lines = _uncertainty_block(uncertainty)
    out.extend(unc_lines)
    print(f"{'uncertainty':16s}        -> {len(unc_lines)} macros", file=sys.stderr)

    # Roster-dependent numbers the text quotes: per-benchmark frontiers, counts and leaders,
    # operating k, the control, TCGA-2x2, APD vs nIPD, and the typed-neighbour coverage.
    # Unlike the study blocks below, these never warn and skip -- a missing input raises.
    from _panel_macros import panel_macros
    from generate_distance_variants_table import macros as distance_variant_macros
    from generate_sample_shortcut_floats import macros as sample_shortcut_macros
    from generate_supp_rank_table import macros as typed_neighbour_macros

    out.extend(panel_macros(root))
    out.append("% Typed-neighbour coverage (tab:typed-neighbour-coverage)")
    out.extend(typed_neighbour_macros(root))
    out.append("% Robustness fine-tune vs parent (supp tab:finetune-pairs)")
    out.extend(_load_finetune_pair_macros(root))
    out.extend(sample_shortcut_macros(root))
    # The exposure counts and the drop-exposed sensitivity, from the build that renders
    # tab:exposure-matrix and tab:drop-exposed; a missing input raises here too.
    from _exposure import build as build_exposure

    out.extend(build_exposure(root).macros)
    out.extend(distance_variant_macros(root))

    ss_prefix, ss_rel = SS_SHELL_SUMMARY
    ss_path = root / ss_rel
    if ss_path.exists():
        ss_lines = _ss_shell_macros(ss_prefix, published_models(pd.read_csv(ss_path)))
        out.append(f"% {ss_prefix} SS-shell (concern 6): {ss_rel}")
        out.extend(ss_lines)
        print(f"{ss_prefix + ' SS-shell':16s}        -> {len(ss_lines)} macros", file=sys.stderr)
    else:
        print(f"warning: missing {ss_path}, skipping SS-shell macros", file=sys.stderr)

    from _overlap import PER_SAMPLE as OVERLAP_PER_SAMPLE

    if OVERLAP_PER_SAMPLE.exists():
        ov_lines = _provenance_overlap_macros()
        out.append("% Pretraining-overlap scalars cited by Sec 3.4")
        out.extend(ov_lines)
        print(f"{'provenance/overlap':16s}    -> {len(ov_lines)} macros", file=sys.stderr)
    else:
        print(f"warning: missing {OVERLAP_PER_SAMPLE}, skipping overlap macros", file=sys.stderr)

    # Downstream validation: never skipped, since the headline rho and its CI are cited.
    apd_lines = _apd_block(root)
    out.append(f"% APD downstream validation: {APD_CORRELATION_CSV}")
    out.extend(apd_lines)
    print(f"{'APD validation':16s}        -> {len(apd_lines)} macros", file=sys.stderr)

    # Grade-matched SO pools on PCaBiop. Unlike the blocks above, a missing or stale study
    # fails the build: _grade_matched.load raises rather than letting a macro vanish.
    from _grade_matched import STUDY_REL as GRADE_MATCHED_REL, load as load_grade_matched

    gm_lines = _grade_matched_macros(load_grade_matched(root))
    out.append(f"% Grade-matched SO pools on PCaBiop: {GRADE_MATCHED_REL}")
    out.extend(gm_lines)
    print(f"{'grade-matched':16s}        -> {len(gm_lines)} macros", file=sys.stderr)

    sil_lines = _silhouette_block(root, root / APD_CORRELATION_CSV)
    out.append("% Batch-mixing baselines (tab:silhouette-baselines)")
    out.extend(sil_lines)
    print(f"{'batch-mixing':16s}        -> {len(sil_lines)} macros", file=sys.stderr)

    # nIPD from AUROC beside balanced accuracy. Unlike the blocks above, a missing or stale
    # AUROC cell fails the build: _nipd_auroc.load recomputes from the cells and raises.
    from _nipd_auroc import load as load_nipd_auroc

    auroc_lines = _nipd_auroc_macros(load_nipd_auroc(root))
    out.append("% nIPD from AUROC (tab:nipd-auroc): the cells under output/studies/auc")
    out.extend(auroc_lines)
    print(f"{'nIPD AUROC':16s}        -> {len(auroc_lines)} macros", file=sys.stderr)

    # Low-data shortcut susceptibility (tab:low-data). Never skipped either: a missing or
    # stale probe-reductions study fails the build through _probe_reductions.load.
    from generate_low_data_table import macros as low_data_macros

    low_data_lines = low_data_macros(root)
    out.append("% Low-data rho(CRoMa, nIPD_ID) (tab:low-data): output/studies/probe-reductions")
    out.extend(low_data_lines)
    print(f"{'low data':16s}        -> {len(low_data_lines)} macros", file=sys.stderr)

    # Tail-fraction agreement (tab:alpha-stability). Never skipped: it reads the saved margins
    # the table is built from, so the prose floor cannot drift from the table.
    from generate_tail_fraction_table import macros as tail_fraction_macros

    tail_fraction_lines = tail_fraction_macros(root)
    out.append("% Tail-fraction rank agreement (tab:alpha-stability): saved m=5 margins")
    out.extend(tail_fraction_lines)
    print(f"{'tail fraction':16s}        -> {len(tail_fraction_lines)} macros", file=sys.stderr)

    svm_lines = _slide_vs_meanpool_macros(root)
    if svm_lines:
        out.append("% Slide encoders vs mean-pooling of their tile encoders (tab:slide-vs-meanpool)")
        out.extend(svm_lines)
        print(f"{'slide-vs-meanpool':16s}     -> {len(svm_lines)} macros", file=sys.stderr)

    # Cohort-subsampling stability (scripts/studies/subsampling_stability.py). Skipped until
    # the sweep marks the study complete; once marked, a missing replicate or a full-cohort
    # run that did not reproduce production fails the build instead of dropping macros.
    subsampling_rel = "output/studies/subsampling-stability"
    if (root / subsampling_rel / "complete.json").exists():
        import _subsampling

        sub_lines = _subsampling.macros(_subsampling.load(root / subsampling_rel))
        out.append(f"% Cohort-subsampling stability: {subsampling_rel}")
        out.extend(sub_lines)
        print(f"{'subsampling':16s}        -> {len(sub_lines)} macros", file=sys.stderr)
    else:
        print(
            f"warning: {subsampling_rel} is not complete, skipping subsampling macros",
            file=sys.stderr,
        )
    return _format_prose_ranges("\n".join(out) + "\n")


def _slide_vs_meanpool_macros(root: Path) -> list[str]:
    """Slide-minus-mean-pool paired differences (``tab:slide-vs-meanpool``).

    A study that has not been run is skipped by name, like every study block here. Once it
    has run, every pair the table renders must be in its output: a missing pair raises
    rather than dropping that pair's macros. A declared pair the study recorded as not run
    has no macros.
    """
    import _slide_vs_meanpool as svm

    study_dir = root / svm.STUDY_REL
    if not (study_dir / "differences.csv").exists():
        print(f"warning: missing {study_dir}/differences.csv, skipping slide-vs-meanpool macros",
              file=sys.stderr)
        return []
    return svm.macros(svm.load(study_dir))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Repo root for resolving metrics paths.")
    p.add_argument("--out", type=Path, default=Path("paper/generated_values.tex"))
    p.add_argument("--scale", choices=["auto", "margin", "ratio"], default="auto",
                   help="Input CRoMa scale; 'auto' detects per benchmark (default).")
    args = p.parse_args()

    tex = build(BENCHMARKS, args.root, args.scale)
    args.out.write_text(tex)
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
