"""Presentation-level provenance contracts for issue #129."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT / "scripts" / "repro"
BENCH = ROOT / "scripts" / "bench"
FIGURES = REPRO / "figures"
for path in (REPRO, BENCH, FIGURES):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import _distributions as distributions  # noqa: E402
import _rank_pareto as rank_pareto  # noqa: E402
import croma_pareto_figure  # noqa: E402
import generate_model_tables as model_tables  # noqa: E402
import generate_pareto_float as pareto_float  # noqa: E402
import generate_rank_pareto_float as rank_pareto_float  # noqa: E402
import generate_results_table as results_table  # noqa: E402
from paper_manifest import by_prefix  # noqa: E402
from plotting import style  # noqa: E402


def _tolkach_distributions() -> distributions.Distributions:
    # As the guarded loader returns them: published spellings (the run stores "RudolfV 2").
    models = [
        distributions.Model(name, 0.2, -0.2, 0.3, False)
        for name in ["RudolfV-2", "RudolfV-2-B", "RudolfV-2-S", "UNI"]
    ]
    models.append(distributions.Model("DINOv2-B", 0.0, -0.4, 0.5, True))
    return distributions.Distributions(tuple(models))


def test_results_table_loads_shared_support_without_deriving_a_complement(
    tmp_path: Path,
) -> None:
    metrics = tmp_path / "metrics.csv"
    pd.DataFrame(
        {
            "model": ["UNI"],
            "croma": [0.2],
            "ri": [0.3],
            "mari": [0.4],
            "support": [0.23],
        }
    ).to_csv(metrics, index=False)
    pd.DataFrame({"model": ["UNI"], "croma_m5": [-0.1]}).to_csv(
        tmp_path / "per_sample_metrics.csv", index=False
    )

    frame = results_table.load_frame(metrics)

    assert frame.loc[0, "support"] == 23.0


def test_tolkach_presentation_marks_possible_institutional_overlap_conservatively() -> None:
    entry = by_prefix("Tolkach")
    dist = _tolkach_distributions()
    metadata = model_tables.load_metadata().set_index("model")
    rudolf = metadata.loc[["RudolfV 2", "RudolfV 2-B", "RudolfV 2-S"]]

    assert entry.exposure_domain == "charite"
    assert rudolf["institutional_domains"].tolist() == ["charite"] * 3
    exposed = distributions.exposed_models(entry, dist)
    assert exposed == frozenset({"RudolfV-2", "RudolfV-2-B", "RudolfV-2-S"})

    ranked = pd.DataFrame({"model": [model.name for model in dist.pathology]})
    assert results_table.benchmark_exposed(entry, ranked) == set(exposed)

    results_caption = results_table.build_caption(
        entry,
        pd.DataFrame(
            {
                "model": [model.name for model in dist.models],
                "croma": [model.median for model in dist.models],
                "k": [11] * len(dist.models),
                "confounder_display_name": ["Medical Center"] * len(dist.models),
            }
        ),
        set(exposed),
        with_ci=False,
    )
    pareto = pareto_float.build_supp_figure(entry, dist)
    for presentation in (results_caption, pareto):
        assert "possible institutional/source-domain overlap" in presentation
        assert "Exact patient or slide overlap is unknown" in presentation
        assert "pretraining leakage" not in presentation
    assert "does not establish leakage" in results_caption


def test_tolkach_table_daggers_each_rudolf_variant(monkeypatch) -> None:
    # As ``load_frame`` returns them: published spellings.
    models = ["RudolfV-2", "RudolfV-2-B", "RudolfV-2-S", "UNI", "DINOv2-B"]
    frame = pd.DataFrame(
        {
            "model": models,
            "bio_knn_bacc": [0.8] * 5,
            "confounder_knn_bacc": [0.6] * 5,
            "ri": [0.2] * 5,
            "mari": [0.3] * 5,
            "delta": [0.1] * 5,
            "croma": [0.2] * 5,
            "croma_frac_neg": [0.1] * 5,
            "croma_ltm_alpha": [-0.2] * 5,
            "support": [100.0] * 5,
            "k": [11] * 5,
            "confounder_display_name": ["Medical Center"] * 5,
        }
    )
    monkeypatch.setattr(results_table, "load_frame", lambda _: frame)

    table = results_table.build_table(by_prefix("Tolkach"), Path("unused.csv"))

    for model in ["RudolfV-2", "RudolfV-2-B", "RudolfV-2-S"]:
        assert f"{model}$^{{\\dagger}}$ &" in table
    assert "UNI$^{\\dagger}$" not in table


def test_tolkach_pareto_renderer_receives_the_rudolf_exposure_set(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[dict[str, object]] = []
    entry = by_prefix("Tolkach")
    dist = _tolkach_distributions()

    monkeypatch.setattr(croma_pareto_figure, "BENCHMARKS", (entry,))
    monkeypatch.setattr(croma_pareto_figure, "REPO", tmp_path)
    monkeypatch.setattr(croma_pareto_figure, "load", lambda *, entry: dist)
    monkeypatch.setattr(croma_pareto_figure, "_ltm_alpha_pct", lambda entry: 10)
    monkeypatch.setattr(
        croma_pareto_figure, "_bio_accuracy", lambda entry: {m.name: 0.9 for m in dist.models}
    )
    monkeypatch.setattr(
        croma_pareto_figure.P,
        "plot_croma_pareto",
        lambda rows, out_png, **kwargs: calls.append(kwargs),
    )
    monkeypatch.setattr(croma_pareto_figure.P, "_pdf_export_path", lambda path: path)

    croma_pareto_figure.main()

    assert calls == [
        {
            "exposed": frozenset({"RudolfV-2", "RudolfV-2-B", "RudolfV-2-S"}),
            "ltm_alpha_pct": 10,
        }
    ]


def test_exposure_is_derived_from_domain_tags_not_the_legacy_tcga_flag(
    tmp_path: Path,
    monkeypatch,
) -> None:
    metadata = pd.DataFrame(
        [
            {
                "model": "Tagged model",
                "tcga_exposed": False,
                "corpus_domains": "tcga",
                "institutional_domains": "",
            },
            {
                "model": "Legacy-only model",
                "tcga_exposed": True,
                "corpus_domains": "",
                "institutional_domains": "",
            },
        ]
    )
    metadata_path = tmp_path / "model_metadata.csv"
    metadata.to_csv(metadata_path, index=False)
    monkeypatch.setattr(distributions, "METADATA", metadata_path)

    exposed = distributions.metadata_exposed_models(
        by_prefix("TcgaFourByFour"), {"Tagged model", "Legacy-only model"}
    )

    assert exposed == frozenset({"Tagged model"})


def test_committed_tcga_domain_tags_cover_every_disclosed_tcga_model() -> None:
    metadata = model_tables.load_metadata()
    tagged = {
        str(row["model"])
        for _, row in metadata.iterrows()
        if "tcga" in str(row["corpus_domains"]).split(";")
    }
    expected = {
        "H0-mini",
        "Midnight-12k",
        "Prost40M",
        "Phikon",
        "Phikon-v2",
        "mSTAR",
        "GPFM",
        "MUSK",
        "GenBio-PathFM",
        "Mascaret",
        "Phaet",
        "MOOZY",
    }

    assert tagged == expected
    assert set(metadata.loc[metadata["tcga_exposed"], "model"]) == expected


def test_metadata_identity_loader_reads_family_tone_and_order(tmp_path: Path) -> None:
    metadata = pd.DataFrame(
        [
            {"model": "Second", "family": "beta", "family_order": 2, "plot_order": 20},
            {"model": "Not plotted", "family": "other", "family_order": 0, "plot_order": ""},
            {"model": "First", "family": "alpha", "family_order": 1, "plot_order": 10},
        ]
    )
    metadata_path = tmp_path / "model_metadata.csv"
    metadata.to_csv(metadata_path, index=False)

    families, tones, order = style._load_model_identity(metadata_path)

    assert families == {"First": "alpha", "Second": "beta"}
    assert tones == {"First": 1, "Second": 2}
    assert order == ["First", "Second"]


def test_machine_readable_families_give_new_models_stable_styles_and_insertion_order() -> None:
    metadata = model_tables.load_metadata().set_index("model")
    expected_identity = {
        "RudolfV 2": ("rudolfv2", 0, 24),
        "RudolfV 2-B": ("rudolfv2", 1, 25),
        "RudolfV 2-S": ("rudolfv2", 2, 26),
        "Mascaret": ("waiv", 0, 27),
        "Phaet": ("waiv", 1, 28),
        "Mettle": ("hoptimus", 3, 29),
        "Mettle-1.5": ("hoptimus", 4, 30),
    }
    actual_identity = {
        model: (
            metadata.loc[model, "family"],
            int(metadata.loc[model, "family_order"]),
            int(metadata.loc[model, "plot_order"]),
        )
        for model in expected_identity
    }
    assert actual_identity == expected_identity

    assert style.CANONICAL_MODEL_ORDER == [
        "Virchow2",
        "Virchow",
        "PRISM",
        "PRISM2",
        "UNI2-h",
        "UNI",
        "CONCHv1.5",
        "CONCH",
        "TITAN",
        "Phikon-v2",
        "Phikon",
        "H-optimus-1",
        "H-optimus-0",
        "H0-mini",
        "Prov-GigaPath",
        "Midnight-12k",
        "Hibou-L",
        "Hibou-B",
        "Prost40M",
        "mSTAR",
        "GPFM",
        "MUSK",
        "GenBio-PathFM",
        "RudolfV 2",
        "RudolfV 2-B",
        "RudolfV 2-S",
        "Mascaret",
        "Phaet",
        "Mettle",
        "Mettle-1.5",
        "DINOv2-B",
    ]
    assert {model: style.MODEL_FAMILY_MAP[model] for model in expected_identity} == {
        "RudolfV 2": "rudolfv2",
        "RudolfV 2-B": "rudolfv2",
        "RudolfV 2-S": "rudolfv2",
        "Mascaret": "waiv",
        "Phaet": "waiv",
        "Mettle": "hoptimus",
        "Mettle-1.5": "hoptimus",
    }
    assert {model: style.MODEL_TONE_INDEX[model] for model in expected_identity} == {
        "RudolfV 2": 0,
        "RudolfV 2-B": 1,
        "RudolfV 2-S": 2,
        "Mascaret": 0,
        "Phaet": 1,
        "Mettle": 3,
        "Mettle-1.5": 4,
    }
    assert len({style.color_for_model(model) for model in ["Mascaret", "Phaet"]}) == 2
    # Mettle-1.5 is the hoptimus family's fifth member: its own tone, not H-optimus-1's
    # (the tone index wraps modulo the family's palette length).
    hoptimus = ["H-optimus-1", "H-optimus-0", "H0-mini", "Mettle", "Mettle-1.5"]
    assert len({style.color_for_model(model) for model in hoptimus}) == 5
    rudolfv2 = ["RudolfV 2", "RudolfV 2-B", "RudolfV 2-S"]
    assert len({style.color_for_model(model) for model in rudolfv2}) == 3
    # The two blue families never share a tone.
    assert len({style.color_for_model(model) for model in hoptimus + rudolfv2}) == 8


def _relative_luminance(hex_colour: str) -> float:
    """WCAG 2 relative luminance of an ``#rrggbb`` colour."""
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def test_every_family_ramp_runs_light_to_dark() -> None:
    """Tones distinguish a family's members by lightness, lightest first. A member added to
    a family retunes its ramp; it is not appended darker than the ramp's last tone."""
    for family, tones in style.FAMILY_PALETTE.items():
        luminance = [_relative_luminance(tone) for tone in tones]
        assert luminance == sorted(luminance, reverse=True), family
        assert len(set(tones)) == len(tones), family


def test_published_names_restyle_the_rudolfv_family_and_mettle_and_nothing_else() -> None:
    """The registry keeps the checkpoint names it embedded under (embedding files, metrics
    rows, extraction records); every reader-facing surface prints the published form: the
    dashed RudolfV-2 family, and Mettle under its authors' new name for the same
    checkpoint. The mapping is data, not code: the ``published_name`` column of
    model_metadata.csv."""
    assert style.PUBLISHED_MODEL_NAMES == {
        "RudolfV 2": "RudolfV-2",
        "RudolfV 2-B": "RudolfV-2-B",
        "RudolfV 2-S": "RudolfV-2-S",
        "Mettle": "Mettle-1 (Pre-release)",
    }


def test_the_short_form_is_printed_only_where_a_call_site_asks_for_it() -> None:
    """``Mettle-1`` is for text drawn inside figures, where the full name does not fit;
    every other surface -- tables, captions, macro bodies, results/ -- keeps the full
    name. A blank ``published_short_name`` falls back to the published name, and that to
    the registry name."""
    assert style.published_model_name("Mettle") == "Mettle-1 (Pre-release)"
    assert style.published_model_name("Mettle", short=True) == "Mettle-1"
    # Either published spelling shortens, so a call site can shorten a published frame.
    assert style.published_model_name("Mettle-1 (Pre-release)", short=True) == "Mettle-1"
    assert style.published_model_name("Mettle-1", short=True) == "Mettle-1"
    assert style.published_model_name("RudolfV 2", short=True) == "RudolfV-2"
    assert style.published_model_name("RudolfV-2-B", short=True) == "RudolfV-2-B"
    assert style.published_model_name("UNI", short=True) == "UNI"
    renamed = style.published_models(pd.DataFrame({"model": ["Mettle", "UNI"]}))
    assert list(renamed["model"]) == ["Mettle-1 (Pre-release)", "UNI"]


def test_the_short_form_resolves_to_the_registry_identity() -> None:
    assert style.registry_model_name("Mettle-1") == "Mettle"
    assert style.registry_model_name("Mettle-1 (Pre-release)") == "Mettle"
    assert style.published_model_name("Mettle-1") == "Mettle-1 (Pre-release)"
    assert style.color_for_model("Mettle-1") == style.color_for_model("Mettle")
    assert style.family_for_model("Mettle-1") == "hoptimus"
    assert style.model_sort_key("Mettle-1") == style.model_sort_key("Mettle")


def test_a_published_name_resolves_to_its_registry_identity_in_the_style_maps() -> None:
    """Frames renamed for publication must keep their family hue, tone and canonical
    position -- otherwise a restyled model silently falls into the 'other' palette."""
    for registry, published in style.PUBLISHED_MODEL_NAMES.items():
        assert style.color_for_model(published) == style.color_for_model(registry)
        assert style.family_for_model(published) == style.family_for_model(registry)
        assert style.model_sort_key(published) == style.model_sort_key(registry)
        assert style.model_sort_key(published) < len(style.CANONICAL_MODEL_ORDER)


def test_published_models_renames_the_name_columns_without_mutating_the_input() -> None:
    frame = pd.DataFrame(
        {"model": ["RudolfV 2", "UNI"], "parent_model": ["", "RudolfV 2-B"], "croma": [0.1, 0.2]}
    )
    out = style.published_models(frame, columns=("model", "parent_model"))
    assert list(out["model"]) == ["RudolfV-2", "UNI"]
    assert list(out["parent_model"]) == ["", "RudolfV-2-B"]
    assert list(frame["model"]) == ["RudolfV 2", "UNI"]
    missing = style.published_models(frame, columns=("model", "absent"))
    assert list(missing["model"]) == ["RudolfV-2", "UNI"]


def test_every_pareto_caption_states_the_biological_accuracy_fill() -> None:
    """Each per-benchmark panel fills its points by biological k-NN balanced accuracy, so
    the caption must say so -- a weak encoder must not read as competitive from the axes."""
    camelyon = distributions.Distributions(
        (
            distributions.Model("UNI", 0.2, -0.2, 0.3, False),
            distributions.Model("GPFM", 0.1, -0.3, 0.4, False),
            distributions.Model("DINOv2-B", 0.0, -0.4, 0.5, True),
        )
    )
    captions = [
        pareto_float.build_figure(camelyon),
        pareto_float.build_supp_figure(by_prefix("Tolkach"), _tolkach_distributions()),
    ]
    for caption in captions:
        assert "biological $k$-NN balanced accuracy" in caption
        assert "colour bar" in caption


def test_rank_pareto_caption_states_the_mean_biological_accuracy_rank_fill() -> None:
    index = pd.Index(["UNI", "GPFM"], name="model")
    panel = rank_pareto.RankPareto(
        medians=pd.DataFrame({"c1": [0.2, 0.1]}, index=index),
        median_ranks=pd.DataFrame({"c1": [1, 2]}, index=index),
        tail_ranks=pd.DataFrame({"c1": [2, 1]}, index=index),
        exposed=frozenset({"GPFM"}),
        adversarial="c1",
        bio_ranks=pd.DataFrame({"c1": [2, 1]}, index=index),
    )

    caption = rank_pareto_float.build(panel)

    assert "better mean rank for biological $k$-NN balanced accuracy" in caption
    assert "colour bar" in caption
