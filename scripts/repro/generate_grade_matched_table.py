"""Supplementary table ``tab:grade-matched``: do grade-matched SO pools lift PCaBiop margins?

One row per slide encoder compares the median CRoMa for random and grade-matched
cancer pools of equal size, with a percentile range for the random draws and a
one-sided empirical p value. Rows retain the benchmark's full-pool ordering.

Run: python scripts/repro/generate_grade_matched_table.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from _grade_matched import REPO, GradeMatched, load
from _paper_tables import CROMA_HEADLINE_M, num_math

OUT = Path("paper/sections/supp/grade_matched.tex")
DECIMALS = 3


def _random_cell(value: float, lo: float, hi: float) -> str:
    bracket = f"[{num_math(lo, DECIMALS)[1:-1]}, {num_math(hi, DECIMALS)[1:-1]}]"
    return rf"{num_math(value, DECIMALS)}\,{{\scriptsize${bracket}$}}"


def _p_cell(p: float, n_replicates: int) -> str:
    """Empirical p over ``n_replicates``; zero is reported as below one replicate's share."""
    floor = 1.0 / n_replicates
    return rf"$<{floor:g}$" if p < floor else num_math(p, DECIMALS)


def _row(name: str, x: pd.Series, n_replicates: int) -> str:
    cells = [
        name,
        _random_cell(x["random_median"], x["random_median_lo"], x["random_median_hi"]),
        num_math(x["matched_median"], DECIMALS),
        _p_cell(x["p_one_sided"], n_replicates),
    ]
    return " & ".join(cells) + r" \\"


def build(study: GradeMatched) -> str:
    meta = study.meta
    pooled = study.pooled.sort_values("full_median", ascending=False)
    n_replicates = int(meta["n_replicates"])
    n_anchors = int(meta["n_cancer_anchors"])
    per_grade = int(meta["pool_size"])
    m = int(meta["headline_m"])
    if m != int(CROMA_HEADLINE_M):
        raise ValueError(f"the study read CRoMa at m={m}, the paper reports m={CROMA_HEADLINE_M}")

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lccc}",
        r"\hline",
        r" & \multicolumn{2}{c}{Median \code{CRoMa}} & \\",
        r"\cline{2-3}",
        rf"Encoder & Random ({per_grade}) & Grade-matched ({per_grade}) & $p$ \\",
        r"\hline",
    ]
    lines += [_row(name, x, n_replicates) for name, x in pooled.iterrows()]
    caption = (
        r"\caption{\textbf{Effect of grade matching on median \code{CRoMa} in PCaBiop.} "
        rf"We scored the same {n_anchors} prostate biopsies with cancer in both analyses. "
        rf"For each biopsy, we selected {per_grade} cancers from the other centre, either at "
        rf"random or by taking all {per_grade} of the same ISUP grade as the scored biopsy. "
        r"In both analyses, all 250 benign biopsies from its own centre were available for "
        rf"comparison. We report median \code{{CRoMa}} ($m={m}$) across the {n_anchors} "
        rf"scored biopsies. The random column shows the median across {n_replicates} draws, "
        r"with the 2.5th and 97.5th percentiles in brackets. The one-sided $p$ value is the "
        r"fraction of random draws whose median reached or exceeded the grade-matched median.}"
    )
    lines += [
        r"\hline",
        r"\end{tabular}",
        caption,
        r"\label{tab:grade-matched}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO, help="Repo root holding output/.")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.write_text(build(load(args.root)))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
