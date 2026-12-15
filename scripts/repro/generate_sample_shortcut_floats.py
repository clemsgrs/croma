r"""Render the sample-shortcut floats and macros from ``output/studies/sample-shortcut/``.

Writes ``paper/sections/supp/sample_shortcut.tex``: one table per tile cohort
(``tab:sample-shortcut`` for Camelyon, ``tab:sample-shortcut-tcga4x4``), a short
descriptive table for the PCaBiop slides (``tab:sample-shortcut-pcabiop``), and the
``fig:margin-montage`` float whose PDF ``scripts/repro/figures/margin_montage_figure.py``
renders into ``output/studies/sample-shortcut/plots/pdf/``. :func:`macros` gives the
numbers the text quotes; ``generate_paper_values.py`` calls it unconditionally.

Everything is read through ``_sample_shortcut.load``, which refuses a study whose inputs
changed since it ran and fails on a study that never ran -- nothing here warns and skips.

Usage:
  python scripts/repro/generate_sample_shortcut_floats.py
  python scripts/repro/generate_sample_shortcut_floats.py --out /tmp/sample_shortcut.tex
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

import _sample_shortcut as basis
from _paper_tables import (  # noqa: F401  (CaptionClaimError re-exported)
    CROMA_HEADLINE_M,
    CaptionClaimError,
    bare_num,
    num_math,
    scriptsize_ci,
)
from plotting.style import CONTROL_MODEL

REPO = basis.REPO
OUT = REPO / "paper/sections/supp/sample_shortcut.tex"
LABELS = {
    "camelyon": "tab:sample-shortcut",
    "tcga_4x4": "tab:sample-shortcut-tcga4x4",
    "pcabiop": "tab:sample-shortcut-pcabiop",
}
FIGURE_LABEL = "fig:margin-montage"
FIGURE_PDF = "margin_montage.pdf"
#: Macro family per cohort: the run's own prefix for the tile cohorts, the APD studies'
#: ``Pcabiop`` scope for the slides (the run's ``Panda`` prefix names the benchmark).
MACRO_PREFIX = {"camelyon": "Camelyon", "tcga_4x4": "TcgaFourByFour", "pcabiop": "Pcabiop"}
DASH = "---"


def _ci_cell(row: pd.Series, key: str, *, signed: bool = False) -> str:
    if not bool(row["evaluable"]):
        return DASH
    point = num_math(row[key]) if signed else bare_num(row[key])
    return rf"{point}\,{scriptsize_ci(row[f'{key}_lo'], row[f'{key}_hi'])}"


def _name(row: pd.Series) -> str:
    name = str(row["model"])
    return rf"{name}$^{{\dagger}}$" if row["registry_model"] == CONTROL_MODEL else name


def _row(row: pd.Series) -> str:
    cells = [
        _name(row),
        str(int(row["n_flipped"])),
        _ci_cell(row, "auroc_croma"),
        _ci_cell(row, "auroc_bio"),
        _ci_cell(row, "diff_croma_bio", signed=True),
        num_math(row["rho_drop"]),
        num_math(row["rho_drop_given_margin0"]),
    ]
    return " & ".join(cells) + r" \\"


def _n(value: int) -> str:
    return f"{int(value):,}".replace(",", "{,}")


def _short(result: basis.CohortResult) -> str:
    return result.run.short_name or result.cohort


def _unit(result: basis.CohortResult) -> tuple[str, str]:
    return ("tile", "tiles") if result.cohort in basis.TILE_COHORTS else ("slide", "slides")


def _definitions(result: basis.CohortResult) -> str:
    one, many = _unit(result)
    m = int(CROMA_HEADLINE_M)
    definitions = (
        rf"A held-out {one} is \emph{{flipped}} when the biology probe trained on the balanced "
        rf"split (Cram\'er's $V{{=}}0$) never misclassifies it and the probe trained on the fully "
        rf"confounded split ($V{{=}}1$) misclassifies it in at least half of the replicates that "
        rf"hold it out. AUROCs are for flipped {many} among those the "
        r"balanced probe never misclassifies, with pairs formed only within class $\times$ "
        "centre cells. We report AUROCs for "
        rf"\code{{CRoMa}} ($m{{=}}{m}$) and for a class-only margin that compares "
        "same-class and different-class neighbours drawn from any centre. "
        f"For both metrics, lower margins rank {many} as more likely to flip."
    )
    n_boot = int(result.info["n_boot"])
    if result.cohort in basis.TILE_COHORTS:
        intervals = (
            r"$\Delta$ is the paired AUROC difference between \code{CRoMa} and the class-only "
            r"margin. Brackets are 95\% stratified slide-cluster bootstrap intervals "
            rf"({n_boot} replicates, slides resampled within cells, one draw shared by all "
            r"scores, so differences are paired)."
        )
    else:
        intervals = (
            r"$\Delta$ is the AUROC for \code{CRoMa} minus the AUROC for the class-only margin. "
            rf"Brackets give 95\% bootstrap intervals from ${_n(n_boot)}$ replicates that "
            r"resampled the same slides for both margins within each class $\times$ centre cell."
        )
    dash_note = ""
    if any(not rows["evaluable"].all() for rows in (result.ranked, result.control) if not rows.empty):
        dash_note = (
            f" AUROCs are shown as {DASH} for encoders with fewer than "
            f"{int(result.info['min_flipped'])} flipped {many}."
        )
    return (
        rf"{definitions} {intervals}{dash_note} $\rho_{{\text{{drop}}}}$ and "
        rf"$\rho_{{\text{{drop}}\mid V=0}}$ are the within-cell Spearman correlations of "
        rf"\code{{CRoMa}} with the drop in true-class probe margin from $V{{=}}0$ to $V{{=}}1$, "
        rf"plain and partial given the $V{{=}}0$ margin, over every held-out {one}."
    )


def _ordering(result: basis.CohortResult) -> str:
    if result.control.empty:
        return r"Encoders are ordered by the run's median \code{CRoMa}."
    return (
        r"Encoders are ordered by median \code{CRoMa} for this run. The natural-image "
        r"control ($\dagger$) appears separately and is excluded from all summaries."
    )


def _caption(result: basis.CohortResult) -> str:
    if result.cohort in basis.TILE_COHORTS:
        title = rf"Per-sample \code{{CRoMa}} and shortcut-induced errors on {_short(result)}."
    else:
        title = r"Per-slide \code{CRoMa} and shortcut-induced errors on PCaBiop."
    return rf"\textbf{{{title}}} {_definitions(result)} {_ordering(result)}"


def _table(result: basis.CohortResult) -> list[str]:
    _, many = _unit(result)
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        # Shrink to the text width only when the natural width exceeds it; never enlarge.
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\hline",
        rf"& & \multicolumn{{2}}{{c}}{{within-cell AUROC for flipped {many}}} "
        r"& paired difference & \\",
        r"\cline{3-4}\cline{5-5}",
        rf"Model & flipped & \code{{CRoMa}} & class-only & $\Delta$ class-only "
        r"& $\rho_{\text{drop}}$ & $\rho_{\text{drop}\mid V=0}$ \\",
        r"\hline",
    ]
    lines += [_row(row) for _, row in result.ranked.iterrows()]
    if not result.control.empty:
        lines += [r"\hline", *[_row(row) for _, row in result.control.iterrows()]]
    lines += [
        r"\hline",
        r"\end{tabular}%",
        r"}",
        rf"\caption{{{_caption(result)}}}",
        rf"\label{{{LABELS[result.cohort]}}}",
        r"\end{table}",
    ]
    return lines


def _figure(results: dict[str, basis.CohortResult]) -> list[str]:
    picks = []
    sizes = set()
    for cohort in basis.TILE_COHORTS:
        result = results[cohort]
        choice = basis.montage_choice(result)
        tissue, centre = choice.cell.split(" | ", 1)
        sizes.add(int(result.ranked["evaluable"].astype(bool).sum()))
        picks.append(
            f"On {_short(result)}, {choice.model} (AUROC {bare_num(choice.auroc)}) had "
            f"{choice.n_flipped_in_cell:,} flips among {choice.n_in_cell:,} "
            f"{tissue.replace('_', ' ').lower()} tiles from {centre}."
        )
    roster = "the evaluable pathology encoders"
    position = ""
    if len(sizes) == 1:
        size = sizes.pop()
        rank = (size + 1) // 2
        suffix = "th"
        if not 11 <= rank % 100 <= 13:
            suffix = {1: "st", 2: "nd", 3: "rd"}.get(rank % 10, "th")
        roster = f"the {size} pathology encoders"
        position = f" ({rank}{suffix} of {size})"
    n = "eight" if basis.MONTAGE_TILES == 8 else str(basis.MONTAGE_TILES)
    caption = (
        r"\textbf{The lowest- and highest-\code{CRoMa} tiles of one class $\times$ centre cell.} "
        rf"In each cohort, we ranked {roster} by how well low \code{{CRoMa}} scores identified "
        rf"flipped tiles. To illustrate typical performance on this task, we selected the "
        rf"middle-ranked encoder{position}. For that encoder, we show the class and centre with "
        rf"the most flipped tiles. {' '.join(picks)} Both rows show tiles from this cell that "
        rf"the balanced probe never misclassifies. The top row shows the {n} tiles with the "
        rf"lowest \code{{CRoMa}} and the bottom row the {n} with the highest. Each tile is "
        r"annotated with its "
        r"\code{CRoMa} ($m{=}5$) and whether the fully confounded probe flipped it. "
        rf"Definitions as in Table~\ref{{{LABELS['camelyon']}}}."
    )
    return [
        r"\begin{figure}[!htbp]",
        r"\centering",
        rf"\includegraphics[width=\linewidth]{{{FIGURE_PDF}}}",
        rf"\caption{{{caption}}}",
        rf"\label{{{FIGURE_LABEL}}}",
        r"\end{figure}",
    ]


def load_all(root: Path = REPO) -> dict[str, basis.CohortResult]:
    return {cohort: basis.load(cohort, root) for cohort in basis.COHORTS}


def build(root: Path = REPO) -> str:
    results = load_all(root)
    lines = [
        "% Source data exported by scripts/repro/generate_sample_shortcut_floats.py.",
        f"% PDF rendered under {basis.STUDY_REL}/plots/pdf/{FIGURE_PDF}.",
    ]
    for cohort in basis.COHORTS:
        lines += _table(results[cohort])
    lines += _figure(results)
    return "\n".join(lines) + "\n"


def macros(root: Path = REPO) -> list[str]:
    """The numbers the text quotes, per cohort; a missing or stale study raises."""
    out = ["% Per-sample margins vs shortcut-induced errors (tab:sample-shortcut*)"]
    for cohort, result in load_all(root).items():
        s = basis.summary(result)
        p = f"{MACRO_PREFIX[cohort]}SampleShortcut"
        specs = [
            ("NRanked", str(s["n_ranked"])),
            ("NEvaluable", str(s["n_evaluable"])),
            ("HeldOut", _n(s["n_held_out"])),
            ("NeverHeldOut", _n(s["n_never_held_out"])),
            ("FlippedMedian", _n(round(s["flipped_median"]))),
            ("CromaAurocMedian", bare_num(s["croma_auroc_median"])),
            ("BioAurocMedian", bare_num(s["bio_auroc_median"])),
            ("PurityAurocMedian", bare_num(s["purity_auroc_median"])),
            ("NCiAboveHalf", str(s["n_ci_above_half"])),
            ("NCiBelowHalf", str(s["n_ci_below_half"])),
            ("NAboveBio", str(s["n_above_bio"])),
            ("NBelowBio", str(s["n_below_bio"])),
            ("NAbovePurity", str(s["n_above_purity"])),
            ("NBelowPurity", str(s["n_below_purity"])),
        ]
        out += [rf"\newcommand{{\{p}{name}}}{{{body}}}" for name, body in specs]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else REPO / args.out
    rendered = build()
    if not out.parent.exists():
        print(f"skip   {out} (paper/ absent)", file=sys.stderr)
        return 0
    out.write_text(rendered)
    print(f"wrote  {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
