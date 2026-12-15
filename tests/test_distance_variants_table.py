"""``tab:distance-variants`` and its macros, rendered from a hand-built study.

The study's outputs are written here by hand -- a ``measures.csv`` with known values, the
``design.json`` it implies and a ``provenance.json`` over both and over two recorded inputs --
so the loader's refusals and the table's numbers can be checked without ``output/``. Excluded
from the sdist with the rest of the paper tooling (ADR-0012).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "scripts" / "repro", ROOT / "scripts" / "studies", ROOT / "scripts" / "bench"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import _distance_variants as dvs  # noqa: E402
import distance_variants as study  # noqa: E402
import generate_distance_variants_table as table  # noqa: E402
from _paper_tables import CaptionClaimError  # noqa: E402

_VARIANTS = ("cosine", "normalised-euclidean", "euclidean", "whitened", "normalised-manhattan")
#: Per benchmark, the median-ranking rho of the four alternatives, and their sign changes.
_RANK_RHO = {
    "pathorob-camelyon": (0.99, 0.95, 0.81, 0.93),
    "pathorob-tcga-2x2": (0.98, 0.97, 0.62, 0.96),
    "pathorob-tcga-4x4": (1.00, 0.90, 0.74, 0.85),
    "pathorob-tolkach-esca": (0.97, 0.88, 0.70, 0.91),
}
_SIGN_CHANGES = {
    "pathorob-camelyon": (0, 1, 3, 2),
    "pathorob-tcga-2x2": (0, 0, 2, 0),
    "pathorob-tcga-4x4": (0, 0, 1, 1),
    "pathorob-tolkach-esca": (0, 2, 4, 1),
}


def _measures() -> pd.DataFrame:
    rows = []
    for benchmark in dvs.BENCHMARK_ORDER:
        names = list(_VARIANTS) + (
            list(dvs.SENSITIVITY) if benchmark == "pathorob-camelyon" else []
        )
        for name in names:
            row = {"benchmark": benchmark, "variant": name, "n_encoders": 26}
            if name != "cosine":
                k = _VARIANTS.index(name) - 1 if name in _VARIANTS else 2
                rho = _RANK_RHO[benchmark][k] - (0.05 if name in dvs.SENSITIVITY else 0.0)
                row.update(
                    rank_rho_median=rho,
                    rank_rho_median_lo=rho - 0.1,
                    rank_rho_median_hi=min(1.0, rho + 0.01),
                    rank_rho_ltm10=rho - 0.2,
                    rank_rho_ltm10_lo=rho - 0.3,
                    rank_rho_ltm10_hi=rho - 0.1,
                    sign_changes=_SIGN_CHANGES[benchmark][k] + (name in dvs.SENSITIVITY),
                    median_abs_delta_f0=0.0125,
                    median_sign_agreement=0.9734,
                )
            if name.startswith("whitened"):
                row.update(dims_median=40.5, dims_min=12, dims_max=80)
            if benchmark in study.NIPD_DATASETS:
                rho_id = 0.95 - 0.05 * _VARIANTS.index(name) if name in _VARIANTS else 0.5
                row.update(
                    rho_nipd_id=rho_id,
                    rho_nipd_id_lo=rho_id - 0.1,
                    rho_nipd_id_hi=rho_id + 0.02,
                    rho_nipd_id_p=0.0001,
                    rho_nipd_ood=0.70,
                    rho_nipd_ood_lo=0.45,
                    rho_nipd_ood_hi=0.90,
                    rho_nipd_ood_p=0.0123,
                )
            rows.append(row)
    return pd.DataFrame(rows)


#: Camelyon's run, as the stale-cell check reads it: two encoders' pooled cosine scores.
_RUN = "runs/camelyon"
_RUN_METRICS = "model,croma,croma_f0,croma_ltm_alpha\nE1,0.25,0.125,-0.375\nE2,-0.0625,0.5,-0.75\n"

#: UNI2-h's largest per-unit deviation from the Tolkach-ESCA run, under SkylakeX.
_TOLKACH_DEVIATION = 1.3573229706853596e-08


def _reproduction(tolkach_deviation: float = _TOLKACH_DEVIATION) -> dict:
    """``provenance.json``'s reproduction block: exact everywhere but Tolkach-ESCA."""
    block = {
        b: {"tolerance": 0.0, "identical": True, "max_deviation": 0.0, "within_tolerance": {}}
        for b in dvs.BENCHMARK_ORDER
    }
    if tolkach_deviation:
        block["pathorob-tolkach-esca"] = {
            "tolerance": 1e-4,
            "identical": False,
            "max_deviation": tolkach_deviation,
            "within_tolerance": {
                "UNI2-h": {
                    "kernel": "SkylakeX",
                    "max_deviation": tolkach_deviation,
                    "n_mismatched": 1,
                }
            },
        }
    else:
        block["pathorob-tolkach-esca"]["tolerance"] = 1e-4
    return block


def _write_study(
    root: Path,
    repo: Path,
    measures: pd.DataFrame | None = None,
    reproduction: dict | None = None,
) -> None:
    measures = _measures() if measures is None else measures
    reproduction = _reproduction() if reproduction is None else reproduction
    root.mkdir(parents=True)
    design = {
        "benchmarks": {
            b: {"variants": [{"name": v} for v in dict.fromkeys(group["variant"])]}
            for b, group in measures.groupby("benchmark", sort=False)
        }
    }
    design["benchmarks"]["pathorob-camelyon"]["results_dir"] = _RUN
    (repo / _RUN).mkdir(parents=True, exist_ok=True)
    (repo / _RUN / "metrics.csv").write_text(_RUN_METRICS)
    (root / study.DESIGN).write_text(json.dumps(design))
    measures.to_csv(root / study.MEASURES, index=False)
    pd.DataFrame(
        {
            "benchmark": ["pathorob-camelyon"] * 2,
            "model": ["E1", "E2"],
            "variant": ["cosine"] * 2,
            "median": [0.25, -0.0625],
            "f0": [0.125, 0.5],
            "ltm10": [-0.375, -0.75],
        }
    ).to_csv(root / study.SUMMARY, index=False)
    (repo / "inputs").mkdir(parents=True, exist_ok=True)
    (repo / "inputs" / "metrics.csv").write_text("model,croma\nE1,0.1\n")
    (repo / "inputs" / "huge.npy").write_text("not re-hashed on every build")
    provenance = {
        "design_sha256": study.sha256(root / study.DESIGN),
        "inputs": {
            "inputs/metrics.csv": study.sha256(repo / "inputs" / "metrics.csv"),
            "embeddings:pathorob-camelyon:E1": "0" * 64,
        },
        "outputs": {name: study.sha256(root / name) for name in (study.SUMMARY, study.MEASURES)},
        "reproduction": reproduction,
    }
    (root / study.PROVENANCE).write_text(json.dumps(provenance))


@pytest.fixture
def data(tmp_path):
    _write_study(tmp_path / "study", tmp_path)
    return dvs.load(tmp_path / "study", repo=tmp_path)


def test_the_table_reports_the_published_alternatives_with_cis(data):
    tex = table.build(data)

    assert r"\label{tab:distance-variants}" in tex
    # Panel a: three alternatives per benchmark; panel b: cosine and the three.
    for name in ("Camelyon", "TCGA-2x2", "TCGA-4x4", "Tolkach-ESCA"):
        assert rf"\multirow{{3}}{{*}}{{{name}}}" in tex
    assert r"\multirow{4}{*}{TCGA-2x2}" not in tex
    for name in ("Camelyon", "TCGA-4x4", "Tolkach-ESCA"):
        assert rf"\multirow{{4}}{{*}}{{{name}}}" in tex
    # Tolkach-ESCA raw Euclidean: values from the explicit fixture, unchanged.
    assert (
        r"& Raw Euclidean & $0.88$ {\scriptsize$[0.78, 0.89]$} & $0.68$ {\scriptsize$[0.58, 0.78]$}"
        r" & $2$ & $0.013$ & $97.3\%$"
    ) in tex
    # TCGA-4x4 normalised Manhattan, after the Euclidean rows.
    manhattan = (
        r"& Normalized Manhattan & $0.85$ {\scriptsize$[0.75, 0.86]$} & $0.65$ "
        r"{\scriptsize$[0.55, 0.75]$} & $1$ & $0.013$ & $97.3\%$"
    )
    assert manhattan in tex
    assert tex.index("{TCGA-4x4} & Normalized Euclidean") < tex.index(manhattan)
    assert (
        r"& Cosine (reference) & $0.95$ {\scriptsize$[0.85, 0.97]$} & ${<}0.001$ "
        r"& $0.70$ {\scriptsize$[0.45, 0.90]$} & $0.012$"
    ) in tex
    assert r"& Normalized Manhattan & $0.75$ {\scriptsize$[0.65, 0.77]$}" in tex
    assert "whiten" not in tex.lower()
    assert "three alternatives" in tex
    assert "Manhattan distance on L2-normalised features" in tex
    assert "$26$ ranked encoders" in tex


def test_the_table_and_macros_rebuild_byte_for_byte(data):
    assert table.build(data) == table.build(data)
    assert table.macro_lines(data) == table.macro_lines(data)


def test_macros_report_only_published_variants(data):
    lines = table.macro_lines(data)

    assert r"\newcommand{\DistanceMinRankRhoNormalizedEuclidean}{0.97}" in lines
    assert r"\newcommand{\DistanceMinRankRhoRawEuclidean}{0.88}" in lines
    assert r"\newcommand{\DistanceMinRankRhoNormalizedManhattan}{0.85}" in lines
    assert r"\newcommand{\DistanceMinTailRankRhoNormalizedManhattan}{0.65}" in lines
    # Sign changes for the three published alternatives: 0+1+2 + 0+0+0 + 0+0+1 + 0+2+1.
    assert r"\newcommand{\DistanceSignChanges}{7}" in lines
    assert r"\newcommand{\DistanceNipdIdRhoCosineCamelyon}{0.95}" in lines
    assert r"\newcommand{\DistanceNipdIdRhoRawEuclideanTolkach}{0.85}" in lines
    for cohort in ("Camelyon", "TcgaFourByFour", "Tolkach"):
        assert rf"\newcommand{{\DistanceNipdIdRhoNormalizedManhattan{cohort}}}{{0.75}}" in lines
    assert not any("Whitened" in line for line in lines)
    assert not any("NipdIdRho" in line and "TcgaTwoByTwo" in line for line in lines)


def _reproduction_note(tex: str) -> str:
    return next(line for line in tex.splitlines() if line.startswith("% The cosine reference"))


def test_the_source_note_states_how_the_cosine_reference_reproduced_each_run(data):
    note = _reproduction_note(table.build(data))

    assert (
        "The cosine reference reproduces the runs' per-sample values exactly on Camelyon, "
        "TCGA-2x2 and TCGA-4x4, and on Tolkach-ESCA only within an absolute tolerance of "
        r"$10^{-4}$ (largest deviation $1.4\times10^{-8}$, for one encoder that no BLAS "
        "kernel reproduces exactly)."
    ) in note
    assert "reproduces each run's per-sample values exactly" not in note


@pytest.mark.parametrize(
    "deviation, sentence",
    [
        (
            2.5e-6,
            r"on Tolkach-ESCA only within an absolute tolerance of $10^{-4}$ (largest "
            r"deviation $2.5\times10^{-6}$, for one encoder that",
        ),
        (0.0, "The cosine reference reproduces every run's per-sample values exactly."),
    ],
    ids=["within-tolerance", "all-exact"],
)
def test_the_reproduction_sentence_renders_from_the_recorded_deviation(
    tmp_path, deviation, sentence
):
    _write_study(tmp_path / "study", tmp_path, reproduction=_reproduction(deviation))

    note = _reproduction_note(table.build(dvs.load(tmp_path / "study", repo=tmp_path)))

    assert sentence in note


def test_macros_carry_each_benchmarks_reproduction_tolerance_and_deviation(data):
    lines = table.macro_lines(data)

    assert r"\newcommand{\DistanceReproductionToleranceTolkach}{$10^{-4}$}" in lines
    assert r"\newcommand{\DistanceReproductionMaxDeviationTolkach}{$1.4\times10^{-8}$}" in lines
    assert r"\newcommand{\DistanceReproductionToleranceCamelyon}{$0$}" in lines
    assert r"\newcommand{\DistanceReproductionMaxDeviationTcgaTwoByTwo}{$0$}" in lines


@pytest.mark.parametrize(
    "edit",
    [
        lambda block: block.pop("pathorob-tolkach-esca"),
        lambda block: block["pathorob-tolkach-esca"].update(tolerance=1e-3),
        lambda block: block["pathorob-tolkach-esca"].update(max_deviation=2e-4),
        lambda block: block["pathorob-camelyon"].update(identical=False, max_deviation=1e-9),
    ],
    ids=["missing", "not-the-studys-tolerance", "above-tolerance", "exact-benchmark-inexact"],
)
def test_a_reproduction_record_the_study_would_not_accept_is_refused(tmp_path, edit):
    reproduction = _reproduction()
    edit(reproduction)
    _write_study(tmp_path / "study", tmp_path, reproduction=reproduction)

    with pytest.raises(CaptionClaimError, match="reproduc"):
        dvs.load(tmp_path / "study", repo=tmp_path)


def test_a_study_that_has_not_been_summarised_fails_the_build(tmp_path):
    with pytest.raises(FileNotFoundError, match="distance_variants.py"):
        dvs.load(tmp_path / "nowhere", repo=tmp_path)


def test_an_output_edited_after_the_study_wrote_it_is_refused(tmp_path):
    _write_study(tmp_path / "study", tmp_path)
    measures = pd.read_csv(tmp_path / "study" / study.MEASURES)
    # A real change of value: a CSV round trip alone may or may not rewrite the bytes,
    # depending on the pandas version, so it cannot be what this test relies on.
    whitened = (measures["benchmark"] == "pathorob-camelyon") & (measures["variant"] == "whitened")
    measures.loc[whitened, "sign_changes"] += 1
    measures.to_csv(tmp_path / "study" / study.MEASURES, index=False)

    with pytest.raises(CaptionClaimError, match="measures.csv"):
        dvs.load(tmp_path / "study", repo=tmp_path)


def test_an_input_that_changed_after_the_summary_is_refused(tmp_path):
    _write_study(tmp_path / "study", tmp_path)
    (tmp_path / "inputs" / "metrics.csv").write_text("model,croma\nE1,0.2\n")

    with pytest.raises(CaptionClaimError, match="metrics.csv"):
        dvs.load(tmp_path / "study", repo=tmp_path)


@pytest.mark.parametrize("variant", ["whitened", "normalised-manhattan"])
def test_a_study_missing_a_variant_is_refused(tmp_path, variant):
    measures = _measures()
    measures = measures[
        ~((measures["benchmark"] == "pathorob-tcga-4x4") & (measures["variant"] == variant))
    ]
    _write_study(tmp_path / "study", tmp_path, measures)

    with pytest.raises(CaptionClaimError, match="pathorob-tcga-4x4"):
        dvs.load(tmp_path / "study", repo=tmp_path)


def test_cells_scored_before_the_run_was_rescored_are_refused(tmp_path):
    _write_study(tmp_path / "study", tmp_path)
    (tmp_path / _RUN / "metrics.csv").write_text(_RUN_METRICS.replace("0.25", "0.2500001"))

    with pytest.raises(CaptionClaimError, match="re-scored"):
        dvs.load(tmp_path / "study", repo=tmp_path)


def test_cells_scored_before_a_rescore_that_moved_only_the_tail_are_refused(tmp_path):
    # Panel a ranks LTM10 too, so a re-score that leaves the median and F(0) alone and
    # moves only the tail must still be caught.
    _write_study(tmp_path / "study", tmp_path)
    (tmp_path / _RUN / "metrics.csv").write_text(_RUN_METRICS.replace("-0.375", "-0.3750001"))

    with pytest.raises(CaptionClaimError, match="ltm10 differs from the run's croma_ltm_alpha"):
        dvs.load(tmp_path / "study", repo=tmp_path)
