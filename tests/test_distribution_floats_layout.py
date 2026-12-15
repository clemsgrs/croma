"""The per-sample CRoMa distribution floats span the text block and fit the page.

Each figure is drawn to be placed at the full text width, where its type prints at its
intended size. It also gains a row per encoder, so its PDF grows taller as the panel grows:
every float caps the graphic's height as well as its width, keeping its aspect ratio, so a
roster that outgrows the page shrinks to fit instead of overflowing it.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT / "scripts" / "repro"
if str(REPRO) not in sys.path:
    sys.path.insert(0, str(REPRO))

import generate_distribution_floats as gdf  # noqa: E402
from _distributions import CONTROL_MODEL, SUPP_BENCHMARKS  # noqa: E402

_GRAPHIC = re.compile(r"\\includegraphics\[(?P<options>[^]]*)\]")


def _tile_roster() -> SimpleNamespace:
    control = SimpleNamespace(name=CONTROL_MODEL, is_control=True)
    encoder = SimpleNamespace(name="Encoder", is_control=False)
    return SimpleNamespace(models=[encoder, control], by_name={CONTROL_MODEL: control})


def _slide_roster() -> SimpleNamespace:
    encoder = SimpleNamespace(name="Encoder", is_control=False)
    return SimpleNamespace(models=[encoder], by_name={"Encoder": encoder})


def _floats() -> list[str]:
    return [
        gdf.build_figure(_tile_roster()),
        *(gdf.build_supp_figure(entry, _tile_roster()) for entry in SUPP_BENCHMARKS),
        gdf.build_panda_figure(_slide_roster()),
    ]


def test_every_float_spans_the_text_width_and_is_bounded_in_height():
    for tex in _floats():
        (options,) = [m["options"].split(",") for m in _GRAPHIC.finditer(tex)]
        assert r"width=\linewidth" in options
        assert r"height=0.85\textheight" in options
        assert "keepaspectratio" in options


def test_every_caption_describes_all_three_panels_and_cites_its_table():
    """Each caption walks panels a, b and c, then sends the reader to the table of values.

    Panels b and c draw the run's own F(0) and LTM_10; the caption names the encodings and
    points at the results table that prints the numbers, never printing them itself.
    """
    entries = [gdf.CAMELYON, *SUPP_BENCHMARKS, gdf.PANDA]
    for entry, tex in zip(entries, _floats()):
        for panel in (r"\textbf{a},~", r"\textbf{b},~", r"\textbf{c},~"):
            assert panel in tex
        assert rf"Table~\ref{{{entry.label}}}" in tex
