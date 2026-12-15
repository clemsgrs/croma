"""Distribution archetype: per-sample CRoMa ridgelines beside their lower-tail summaries.

One row per model, ranked by pooled CRoMa (best on top), across three panels that share
the rows:

  a  the per-sample CRoMa distribution as a ridgeline, filled red where the margin is
     confounder-dominant (CRoMa <= 0) and blue where it is biology-dominant, with a tick at
     the median;
  b  F(0), the fraction of samples at or below zero -- the row's ``croma_f0``;
  c  LTM_alpha, the mean of the lowest alpha-fraction -- the row's ``croma_ltm_alpha``.

Panels b and c draw the values the benchmark recorded, never a recomputation from the
arrays, so they are the numbers the results tables print. A row without them draws no bar
or dot; the ridgeline needs only the array.

``_load_croma_sample_rows`` reads and ranks the per-model sample arrays; the ``_draw_*``
functions each render one panel onto a supplied axes; ``plot_croma_sample_distributions``
lays the three out and saves the figure.
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from scipy.stats import gaussian_kde

import layout

from . import style as plotstyle
from .style import (
    COL_DOUBLE,
    CROMA_NEGATIVE_COLOR,
    CROMA_NEGATIVE_FILL,
    CROMA_POSITIVE_COLOR,
    CROMA_POSITIVE_FILL,
    FS_ANNOT,
    FS_LABEL,
    FS_PANEL_TAG,
    FS_TICK,
    LW_SPINE,
    MUTED_TEXT_COLOR,
    SPINE_COLOR,
    TEXT_COLOR,
)

from .base import _color_for_model
from .export import _save_figure

# Per-sample CRoMa is a signed, normalised margin bounded by construction to (-1, 1)
# -- see croma.metrics.croma._compute_sample_croma. Framing every benchmark on the
# full domain keeps the zero-margin boundary at the centre and makes the figure
# comparable across benchmarks, which data-driven limits would not be.
CROMA_DOMAIN = (-1.0, 1.0)
CROMA_TICKS = (-1.0, -0.5, 0.0, 0.5, 1.0)

#: Each ridge is scaled to its own peak, which reaches this fraction of the row pitch.
#: Below 1, no ridge rises into the row above, however narrow its distribution. A shared
#: (area-preserving) scale cannot promise that without flattening every other ridge to a
#: fraction of the tallest; how much mass each model puts at or below zero is panel b's job.
RIDGE_FILL = 0.85

#: Names, bars and dots sit this far above each ridge's baseline, in rows.
_ROW_LIFT = 0.30

# The figure is drawn at COL_DOUBLE and placed at the text width, so every length below is
# in inches at that size. The header and axis bands are fixed in inches rather than in
# figure fractions: a fraction that clears the x-label on a 28-row figure clips it off a
# 5-row one.
_ROW_PITCH_IN = 0.23  # tile rosters: tens of encoders
_ROW_PITCH_SHORT_IN = 0.42  # a handful of rows (the slide-level encoders)
_SHORT_ROSTER = 8
_LABEL_GUTTER_IN = 0.86  # model names, right-aligned against panel a
_PANEL_GAP_IN = 0.27
_TAIL_PANEL_IN = 1.11  # panels b and c
_RIGHT_PAD_IN = 0.05
_HEADER_BAND_IN = 0.34  # panel letters, the colour key and the tail-panel titles
_AXIS_BAND_IN = 0.42  # tick labels and x-labels
_Y_FLOOR = -0.15  # rows below the bottom baseline
_Y_PAD = 0.05  # rows above the top ridge's peak

_HAIRLINE_COLOR = "#dedede"
_TRACK_COLOR = "#efefef"
_STEM_COLOR = "#cfcfcf"
_CONTROL_FILL_NEGATIVE = "#c9ced4"
_CONTROL_FILL_POSITIVE = "#e4e7ea"
_ZERO_DASH = (0, (2.5, 1.5))

_LW_OUTLINE = 0.6
_LW_BASELINE = 0.4
_LW_MEDIAN = 0.9
_BAR_HEIGHT = 0.15  # rows
_DOT_SIZE = 10.0

_MINUS = "−"


def _finite_or_nan(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def _load_croma_sample_rows(
    rows: list[dict], results_dir: Path, models: list[str] | None = None
) -> list[dict]:
    """Load each model's per-sample CRoMa array, ranked by pooled CRoMa (best first).

    ``results_dir`` is the run's results directory, the one ``rows`` were read from. Each
    model's array is found there through ``layout.sample_distribution_path``, never through
    the row's recorded ``croma_samples_path``, which names the checkout that ran the
    benchmark. A row's ``model`` may be its registry or its published name.

    ``models`` optionally restricts the roster to a curated subset, selected by model name
    and order-independent -- the returned rows are always ranked by pooled CRoMa so a subset
    stays a faithful zoom-in of the full ridgeline, best on top. A name in ``models`` with no
    finite CRoMa row is silently skipped, same as any other missing row.

    Each returned row also carries the run's tail summaries for panels b and c -- ``f0``
    (``croma_f0``), ``ltm`` (``croma_ltm_alpha``) and its ``alpha`` (``croma_alpha``) --
    NaN where the row lacks one.

    A model with a finite CRoMa but no distribution on disk raises ``FileNotFoundError``
    naming the model and the expected path. Skipping it would draw a figure that silently
    leaves the model out.
    """
    wanted = set(models) if models is not None else None
    model_data: list[dict] = []
    for row in rows:
        if wanted is not None and str(row["model"]) not in wanted:
            continue
        if not np.isfinite(float(row.get("croma", float("nan")))):
            continue
        path = layout.sample_distribution_path(
            results_dir, "croma", plotstyle.registry_model_name(str(row["model"]))
        )
        if not path.exists():
            raise FileNotFoundError(
                f"{row['model']}: has a finite CRoMa but no per-sample distribution "
                f"at {path}"
            )
        values = np.load(path)
        values = values[np.isfinite(values)]
        if len(values) < 2:
            continue
        model_data.append(
            {
                "model": str(row["model"]),
                "values": values,
                "croma": float(row["croma"]),
                "f0": _finite_or_nan(row.get("croma_f0")),
                "ltm": _finite_or_nan(row.get("croma_ltm_alpha")),
                "alpha": _finite_or_nan(row.get("croma_alpha")),
            }
        )
    return sorted(
        model_data,
        key=lambda d: (float(d["croma"]), str(d["model"])),
        reverse=True,
    )


def _is_control(model: str) -> bool:
    return plotstyle.published_model_name(model) == plotstyle.CONTROL_MODEL


def _row_baselines(n_rows: int) -> np.ndarray:
    """Each row's baseline, in rows: the first (best-ranked) row on top."""
    return np.arange(n_rows - 1, -1, -1, dtype=float)


def _row_axes(ax) -> None:
    """A row panel's chrome: only the bottom axis, no y ticks, no grid."""
    for spine_name in ("top", "right", "left"):
        ax.spines[spine_name].set_visible(False)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_linewidth(LW_SPINE)
    ax.spines["bottom"].set_bounds(*ax.get_xlim())
    ax.grid(False)
    ax.set_yticks([])
    ax.tick_params(axis="y", length=0)
    ax.tick_params(
        axis="x",
        which="both",
        colors=TEXT_COLOR,
        labelsize=FS_TICK,
        width=LW_SPINE,
        direction="out",
        pad=1.6,
    )
    ax.tick_params(axis="x", which="major", length=2.2)
    ax.tick_params(axis="x", which="minor", length=1.3)
    ax.xaxis.labelpad = 2.8
    ax.xaxis.label.set_fontsize(FS_LABEL)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.patch.set_alpha(0.0)


def _tick_label(value: float) -> str:
    text = f"{abs(value):g}"
    return f"{_MINUS}{text}" if value < 0 else text


def _density(values: np.ndarray, x_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, str | None]:
    """The ridge's (x, density, step): a KDE, or a histogram when the KDE is singular."""
    try:
        return x_grid, gaussian_kde(values, bw_method="scott")(x_grid), None
    except Exception:  # noqa: BLE001 - e.g. a constant array has a singular covariance
        counts, edges = np.histogram(values, bins=40, range=CROMA_DOMAIN, density=True)
        return 0.5 * (edges[:-1] + edges[1:]), counts.astype(float), "mid"


def _draw_croma_sample_distributions(ax, model_data: list[dict]) -> None:
    """Panel a: one ridge per model, each scaled to its own peak (``RIDGE_FILL`` rows)."""
    if not model_data:
        ax.set_visible(False)
        return

    x_min, x_max = CROMA_DOMAIN
    x_grid = np.linspace(x_min, x_max, 801)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(_Y_FLOOR, len(model_data) - 1 + RIDGE_FILL + _Y_PAD)
    for x_guide in (-0.5, 0.5):
        ax.axvline(x_guide, color=_HAIRLINE_COLOR, linewidth=0.45, zorder=0)

    for d, base in zip(model_data, _row_baselines(len(model_data))):
        control = _is_control(d["model"])
        x_values, density, step = _density(d["values"], x_grid)
        ridge = base + density * (RIDGE_FILL / max(float(np.max(density)), 1e-12))
        line = _color_for_model(plotstyle.CONTROL_MODEL) if control else SPINE_COLOR
        negative_fill = _CONTROL_FILL_NEGATIVE if control else CROMA_NEGATIVE_FILL
        positive_fill = _CONTROL_FILL_POSITIVE if control else CROMA_POSITIVE_FILL
        # Both halves include x = 0, so the fill has no seam at the boundary.
        for side, fill in ((x_values <= 0, negative_fill), (x_values >= 0, positive_fill)):
            ax.fill_between(
                x_values[side], base, ridge[side], color=fill, linewidth=0.0, step=step,
                zorder=2,
            )
        if step is None:
            ax.plot(x_values, ridge, color=line, linewidth=_LW_OUTLINE, zorder=3)
        else:
            ax.step(x_values, ridge, where=step, color=line, linewidth=_LW_OUTLINE, zorder=3)
        ax.plot([x_min, x_max], [base, base], color=line, linewidth=_LW_BASELINE, zorder=3)

        median = float(np.median(d["values"]))
        ax.plot(
            [median, median],
            [base, float(np.interp(median, x_values, ridge))],
            color=line,
            linewidth=_LW_MEDIAN,
            solid_capstyle="butt",
            zorder=4,
        )
        ax.text(
            -0.025,
            base + _ROW_LIFT,
            plotstyle.published_model_name(d["model"], short=True),
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=FS_TICK,
            color=MUTED_TEXT_COLOR if control else TEXT_COLOR,
            style="italic" if control else "normal",
        )

    ax.axvline(0.0, color=TEXT_COLOR, linewidth=0.5, linestyle=_ZERO_DASH, zorder=5)
    ax.set_xticks(list(CROMA_TICKS))
    ax.set_xticklabels([_tick_label(t) for t in CROMA_TICKS])
    ax.set_xlabel("Per-sample CRoMa")
    _row_axes(ax)


def _draw_croma_f0(ax, model_data: list[dict]) -> None:
    """Panel b: F(0) as a bar on a 0-100% track, with a guide at 50%.

    Past the guide, more than half of a model's samples sit at or below zero, so its
    median is non-positive.
    """
    ax.set_xlim(0.0, 1.0)
    ax.axvline(0.5, color=_HAIRLINE_COLOR, linewidth=0.55, zorder=0)
    for d, base in zip(model_data, _row_baselines(len(model_data))):
        y = base + _ROW_LIFT
        ax.barh(y, 1.0, height=_BAR_HEIGHT, color=_TRACK_COLOR, linewidth=0.0, zorder=1)
        if np.isfinite(d["f0"]):
            color = (
                _color_for_model(plotstyle.CONTROL_MODEL)
                if _is_control(d["model"])
                else CROMA_NEGATIVE_COLOR
            )
            ax.barh(y, d["f0"], height=_BAR_HEIGHT, color=color, linewidth=0.0, zorder=2)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["0", "50", "100"])
    ax.set_xticks([0.25, 0.75], minor=True)
    ax.set_xlabel("$F(0)$ (%)")
    _row_axes(ax)


def _ltm_limits(values: np.ndarray) -> tuple[float, float]:
    """Panel c's x-range: down to the next quarter below the lowest LTM, zero always shown."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return -0.25, 0.1
    lo = min(-0.25, float(np.floor(finite.min() / 0.25) * 0.25))
    hi = max(0.1, float(finite.max()) + 0.05)
    return lo, hi


def _ltm_alpha_percent(model_data: list[dict]) -> int | None:
    """The roster's lower-tail fraction in percent, or None unless every row agrees."""
    alphas = {round(d["alpha"], 6) for d in model_data if np.isfinite(d["alpha"])}
    return int(round(alphas.pop() * 100)) if len(alphas) == 1 else None


def _ltm_labels(model_data: list[dict]) -> tuple[str, str]:
    """Panel c's (title, x-label), named for the roster's alpha when there is one."""
    pct = _ltm_alpha_percent(model_data)
    if pct is None:
        return "Lower-tail mean", "LTM"
    title = "Mean of lowest decile" if pct == 10 else f"Mean of lowest {pct}%"
    return title, f"LTM$_{{{pct}}}$"


def _draw_croma_ltm(ax, model_data: list[dict]) -> None:
    """Panel c: LTM as a dot on a stem from zero, coloured by its sign."""
    ltm = np.array([d["ltm"] for d in model_data], dtype=float)
    lo, hi = _ltm_limits(ltm)
    ax.set_xlim(lo, hi)
    ax.axvline(0.0, color=TEXT_COLOR, linewidth=0.5, linestyle=_ZERO_DASH, zorder=0)
    for d, base, value in zip(model_data, _row_baselines(len(model_data)), ltm):
        if not np.isfinite(value):
            continue
        y = base + _ROW_LIFT
        if _is_control(d["model"]):
            color = _color_for_model(plotstyle.CONTROL_MODEL)
        else:
            color = CROMA_NEGATIVE_COLOR if value <= 0 else CROMA_POSITIVE_COLOR
        ax.plot([0.0, value], [y, y], color=_STEM_COLOR, linewidth=0.6, zorder=1)
        ax.scatter(
            [value], [y], s=_DOT_SIZE, color=color, edgecolors="white", linewidths=0.45,
            zorder=3,
        )
    ticks = np.round(np.arange(-1.0, 1.0001, 0.25), 2)
    shown = [t for t in ticks if lo - 1e-9 <= t <= hi + 1e-9]
    major = [t for t in shown if abs(t * 2 - round(t * 2)) < 1e-9]
    ax.set_xticks(major)
    ax.set_xticklabels([_tick_label(t) for t in major])
    ax.set_xticks([t for t in shown if t not in major], minor=True)
    ax.set_xlabel(_ltm_labels(model_data)[1])
    _row_axes(ax)


def _row_pitch(n_rows: int) -> float:
    return _ROW_PITCH_IN if n_rows > _SHORT_ROSTER else _ROW_PITCH_SHORT_IN


def _ridgeline_figure_height(n_models: int) -> float:
    """Inches: the header band, one row pitch per model, and the axis band."""
    n_rows = max(1, n_models)
    rows_spanned = (n_rows - 1) + RIDGE_FILL + _Y_PAD - _Y_FLOOR
    return _HEADER_BAND_IN + _row_pitch(n_rows) * rows_spanned + _AXIS_BAND_IN


def _ridgeline_bands(fig_height: float) -> dict[str, float]:
    """Figure-fraction positions for the fixed physical header and axis bands."""
    return {
        "top": 1.0 - _HEADER_BAND_IN / fig_height,
        "bottom": _AXIS_BAND_IN / fig_height,
        "header_y": 1.0 - 0.48 * _HEADER_BAND_IN / fig_height,
    }


def _draw_header(fig, bands: dict[str, float], panels: dict[str, float], model_data) -> None:
    """Panel letters, the red/blue key over panel a, and the titles of panels b and c.

    ``panels`` holds each panel's left edge in inches (``a``, ``b``, ``c``) and panel a's
    width (``a_width``).
    """
    width = fig.get_figwidth()
    height = fig.get_figheight()
    y = bands["header_y"]

    def tag(x_in: float, letter: str) -> None:
        fig.text(
            x_in / width, y, letter, fontsize=FS_PANEL_TAG, weight="bold",
            ha="left", va="center", color=TEXT_COLOR,
        )

    def title(x_in: float, text: str, ha: str = "left") -> None:
        fig.text(x_in / width, y, text, fontsize=FS_ANNOT, ha=ha, va="center", color=TEXT_COLOR)

    tag(0.0, "a")
    tag(panels["b"] - 0.02, "b")
    tag(panels["c"] - 0.02, "c")
    title(panels["b"] + 0.13, "Samples with CRoMa ≤ 0")
    title(panels["c"] + 0.13, _ltm_labels(model_data)[0])

    swatch_w, swatch_h, pad = 0.11, 0.08, 0.055
    a_left, a_right = panels["a"], panels["a"] + panels["a_width"]
    for side, fill, edge, text in (
        ("left", CROMA_NEGATIVE_FILL, CROMA_NEGATIVE_COLOR, "CRoMa ≤ 0, confounder-dominant"),
        ("right", CROMA_POSITIVE_FILL, CROMA_POSITIVE_COLOR, "CRoMa > 0, biology-dominant"),
    ):
        x0 = a_left if side == "left" else a_right - swatch_w
        fig.add_artist(
            Rectangle(
                (x0 / width, y - 0.5 * swatch_h / height),
                swatch_w / width,
                swatch_h / height,
                transform=fig.transFigure,
                facecolor=fill,
                edgecolor=edge,
                linewidth=0.5,
            )
        )
        title(x0 + swatch_w + pad if side == "left" else x0 - pad, text, ha=side)


def plot_croma_sample_distributions(
    rows: list[dict],
    out_path: Path,
    models: list[str] | None = None,
    *,
    results_dir: Path,
) -> None:
    """Render the per-sample CRoMa ridgelines and tail panels for ``rows``.

    ``results_dir`` is the run's results directory, where each model's distribution is
    found (see ``_load_croma_sample_rows``). Passing ``models`` restricts the figure to a
    curated subset; the default draws the full roster. The figure is drawn at
    ``COL_DOUBLE`` to be placed at the full text width, and carries no title: the caption
    names it.
    """
    model_data = _load_croma_sample_rows(rows, results_dir, models=models)
    width = COL_DOUBLE
    height = _ridgeline_figure_height(len(model_data))
    bands = _ridgeline_bands(height)

    a_width = (
        width - _LABEL_GUTTER_IN - 2 * _PANEL_GAP_IN - 2 * _TAIL_PANEL_IN - _RIGHT_PAD_IN
    )
    panels = {"a": _LABEL_GUTTER_IN, "a_width": a_width}
    panels["b"] = panels["a"] + a_width + _PANEL_GAP_IN
    panels["c"] = panels["b"] + _TAIL_PANEL_IN + _PANEL_GAP_IN

    fig = plt.figure(figsize=(width, height))
    plot_bottom, plot_height = bands["bottom"], bands["top"] - bands["bottom"]

    def panel(left_in: float, width_in: float, **kwargs):
        rect = [left_in / width, plot_bottom, width_in / width, plot_height]
        return fig.add_axes(rect, **kwargs)

    ax_a = panel(panels["a"], a_width)
    ax_b = panel(panels["b"], _TAIL_PANEL_IN, sharey=ax_a)
    ax_c = panel(panels["c"], _TAIL_PANEL_IN, sharey=ax_a)
    _draw_croma_sample_distributions(ax_a, model_data)
    if model_data:
        _draw_croma_f0(ax_b, model_data)
        _draw_croma_ltm(ax_c, model_data)
        _draw_header(fig, bands, panels, model_data)
    else:
        ax_b.set_visible(False)
        ax_c.set_visible(False)
    _save_figure(fig, out_path=out_path)
