# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `CRoMa.compute` takes `distance="cosine" | "euclidean" | "manhattan"`. The default is
  today's path, bit for bit: rows L2-normalised, then compared by cosine distance.
  `"euclidean"` compares the rows as given, for sensitivity analyses on raw, normalised or
  whitened features; `"manhattan"` compares them as given by `sum_j |x_j - y_j|`, which,
  unlike Euclidean distance on unit vectors, is not a monotone function of cosine distance
  and depends on the coordinate basis. The search, the support rule and the margin are
  shared. RI and MaRI are unchanged. `distance` may also be a callable that returns a
  subset's pairwise distance matrix, computed elsewhere (on a GPU, say); the search then
  reads the neighbours off that matrix instead of computing them.
- Stratified cluster resampling in `croma.metrics.bootstrap`. `bootstrap_pooled_median` and
  `paired_rank_stability` take an optional `strata` (one label per row) and then resample
  clusters within each stratum, so every replicate keeps each stratum's cluster count;
  without it they draw exactly as before. `cluster_bootstrap_draws` exposes the draw.
- `shared_draw_tail_statistics`: each encoder's pooled median, F(0) and LTM₁₀ with
  percentile CIs, the median's rank interval, mean rank and pairwise win probabilities, all
  on one shared draw per replicate, plus paired differences between encoders.
- Correlation inference across encoders: `spearman_inference` and
  `partial_spearman_inference` (ranks residualised on the covariate, Freedman–Lane p),
  each with an encoder-bootstrap CI and a two-sided permutation p (exact for n ≤ 8, else
  10,000 seeded permutations), and `benjamini_hochberg` q values.
- `CorrelationInference.difference_ci`: the paired percentile CI of `rho_a - rho_b` for two
  correlations computed on one encoder draw, e.g. two metrics against the same endpoint.
  `CorrelationInference.draws_sha256` identifies that draw, and `difference_ci` refuses two
  inferences computed on different draws, including draws of the same size from different
  seeds.
- The `repro` extra pins `scib-metrics==0.5.10`, the reference batch-ASW and iLISI that the
  batch-mixing baselines study (`scripts/studies/silhouette_baselines.py`) compares with CRoMa.
  scib-metrics needs Python >= 3.11, so the pin carries that marker and the study needs
  Python >= 3.11; on 3.10 `croma[repro]` still installs, without it.

### Changed

- `croma.nipd` now sets gains from baseline to zero at each sampled confounding level
  after averaging performance over repeats. It linearly interpolates the remaining
  changes and integrates them over Cramér’s V. Its maximum is zero.
  The updated Spearman correlations between median CRoMa and nIPD (ID / OOD) are
  0.95 / 0.88 on Camelyon, 0.91 / 0.91 on TCGA-4×4, 0.92 / 0.86 on Tolkach-ESCA and
  0.70 / 0.90 on PCaBiop. On PCaBiop, TITAN’s nIPD is −0.068 / −0.113 and
  Prov-GigaPath’s is −0.272 / −0.174.

- The exposure matrix now counts data used during pretraining or fine-tuning
  ([#255](https://github.com/clemsgrs/croma/issues/255)). For Mascaret and Phaet,
  exposure to PANDA, PAR and Tolkach-ESCA changed from `not exposed` to
  `undisclosed`. The number of tile encoders with undisclosed exposure rose
  from 11 to 13 for each dataset. Analyses that exclude only encoders with
  documented exposure retained the same encoders.

  Requiring documented exclusion at every training stage reduced the
  Tolkach-ESCA panel from 16 to 14 encoders. With the current nIPD definition,
  Spearman’s ρ between median CRoMa and nIPD fell from 0.91 to 0.88 in domain
  and from 0.90 to 0.87 out of domain. RudolfV-2-S replaced Mascaret alongside
  Midnight-12k on the Pareto frontier. The three highest median CRoMa scores
  were those of Midnight-12k, RudolfV-2-S and CONCH, in that order.

- TITAN and Prov-GigaPath have new slide embeddings on PCaBiop and PCaBiop-ISUP, and every
  slide-level result that reads them is regenerated. Their published embeddings had
  extraction faults:
  - TITAN's PANDA slides, which make up PCaBiop's in-domain cohort and all of PCaBiop-ISUP,
    were encoded from 224 px tiles at the PRISM run's coordinates, while its PAR slides
    used 448 px tiles.
  - Prov-GigaPath's slide encoder ran in training mode, with dropout active. Its tiling also
    differed between the cohorts: the same 224 px grid on PANDA, and 256 px tiles
    centre-cropped to 224 px on PAR.

  Both encoders are now extracted with slide2vec 7.1.4's presets on both cohorts:
  - TITAN: 448 px tiles at 0.5 mpp. One PCaBiop-ISUP slide, `07a14fa5…` (not in
    PCaBiop), got no tiles under the preset's tissue-area filter, so it alone was tiled
    with the filter's reference tile size at 224 px; its tiles are still 448 px at 0.5 mpp.
  - Prov-GigaPath: 224 px tiles at 0.5 mpp, read directly, with grid-index positions
    (`aggregation_revision = 1`) and the slide encoder in eval mode.

  The superseded embeddings are archived under `output/embeddings/_superseded/2026-11-262/`.
  PCaBiop, old → new:

  | Encoder | `k*` | bio / conf kNN | RI | MaRI | Support | Median CRoMa | F(0) | LTM₁₀ |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | TITAN | 9 → 13 | 0.915 / 1.000 → 0.947 / 0.995 | 0.015 → 0.165 | 0.001 → 0.082 | 49.1% → 46.9% | −0.295 → −0.022 | 0.895 → 0.538 | −0.602 → −0.366 |
  | Prov-GigaPath | 13 → 7 | 0.720 / 0.995 → 0.730 / 0.994 | 0.020 → 0.020 | 0.006 → 0.006 | 97.7% → 88.6% | −0.413 → −0.419 | 0.990 → 0.988 | −0.592 → −0.593 |

  RI and MaRI are read at each encoder's own `k*`, so both moves of `k*` shift those two
  columns. CRoMa, F(0) and LTM₁₀ do not depend on `k`. PCaBiop's order by median CRoMa is
  unchanged.

  The embedding correction alone gave the following results on PCaBiop under the
  earlier signed nIPD definition (ID / OOD).
  - TITAN: −0.189 / −0.126 → −0.067 / −0.113.
  - Prov-GigaPath: −0.245 / −0.107 → −0.272 / −0.159.
  - At maximum confounding, TITAN's OOD curve (−0.931 → −0.163) and Prov-GigaPath's
    (−1.161 → −0.859) no longer end at chance.
  - The PCaBiop CRoMa–nIPD association moves from ρ = 0.9 / 0.6 to 0.7 / 0.7. It is still
    descriptive at n = 5.

  On PCaBiop-ISUP, reported in the paper only, both `k*` stay at 1:
  - TITAN: median CRoMa −0.390 → −0.184, F(0) 0.960 → 0.802, LTM₁₀ −0.612 → −0.432.
  - Prov-GigaPath: −0.466 → −0.473, 0.993 → 0.992 and −0.621 → −0.645.

  The embedding correction did not affect MOOZY, PRISM or PRISM2. `results/nipd.json` is republished, with
  publication date 2026-11-23.
- Slide-vs-meanpool study (`scripts/studies/slide_vs_meanpool.py`):
  - TITAN's re-run now reproduces its published slide embeddings on all 1,324 slides
    (cosine ≥ 0.999 on both cohorts), so the published embedding is now TITAN's slide arm.
    No value in the study changed, because the re-run already tiled at 448 px.
  - MOOZY still does not reproduce, and keeps its re-run arms. The caption and
    `provenance.json` (`non_reproduction_cause`) now name the cause:
    - The published embeddings came from slide2vec 4.6.2 and 5.3.0, whose Lunit tile
      transform resized each tile to 248 px, cropped its centre 224 px and used ImageNet
      statistics.
    - The re-run uses slide2vec 7.1.4, which normalises the whole tile with Lunit's own
      statistics.
  - Prov-GigaPath is still not run, but no longer on the grounds that it cannot be
    reproduced. It is now skipped as the costliest re-run of the panel, because of its
    ViT-g tile encoder.
- Mettle-1.5 is now flagged for benchmark selection (`benchmark_selection = pathorob-ri`):
  its authors disclosed that PathoROB RI was one of the metrics used for its checkpoint
  selection. Its rows are shaded yellow on every results page, it carries ‡ in the README
  and in the paper's fine-tune pairs table, its exposure-matrix row names PathoROB RI, and
  `cross_benchmark.csv` publishes `benchmark_selected = True` for it. No value or rank
  changed (ADR-0020).
- Mettle is now published as Mettle-1 (Pre-release), its authors' new name for the same
  checkpoint (`slideflow-labs/mettle-1`). No value changed.
- Mettle-1.5 has its tile-panel identity in `model_metadata.csv`: panel order 27, with the
  DINOv2-B control moved to 28. The PathoROB downstream studies (APD, the probe records,
  the fine-tune pairs) now admit a panel of 27 pathology encoders.
- Adding Mettle-1.5 to the tile panel left every cohort's shared operating point where it
  was: Camelyon `k = 11`, TCGA-4×4 `k = 81`, Tolkach-ESCA `k = 71`, now the lower median
  over 28 encoders. No other encoder's published value changed, nIPD included; their
  aggregate ranks move by at most one place.
- Adding Mettle-1.5 brought each tile cohort’s CRoMa–nIPD association to 27 ranked
  encoders. Under the signed nIPD definition then in use, the ID / OOD correlations were
  Camelyon 0.946 / 0.744 → 0.951 / 0.752, TCGA-4×4 0.904 / 0.885 → 0.904 / 0.897,
  Tolkach-ESCA 0.931 / 0.729 → 0.929 / 0.743. PCaBiop's is unchanged.
- The README's count of the panel, above its results table, is now generated with the
  table. Hand-typed, it still read twenty-six encoders.
- The hoptimus family's colour ramp is retuned from four tones to five for Mettle-1.5. It
  still runs light to dark, now in cobalt blue, held apart from the RudolfV-2 blues, so
  H-optimus-1, H-optimus-0, H0-mini and Mettle-1 change shade in every figure.
- The Pareto panels lay their labels out around what is already drawn. With 27 encoders the
  robust corner is crowded (three frontier rings within one ring's width on Camelyon), and
  bold frontier tags and point labels landed on a neighbour's ring or dot. Labels are now
  measured in the font they are drawn in and placed clear of every point, ring and other
  label. A label pushed away from its point keeps a leader to it. The rank overview no
  longer prints "-0" above rank 1.
- The k-sweep legends print Mettle-1, not the registry name Mettle, as the other figures
  do. So do the τ-sensitivity and typed-neighbour-rank study figures, from their next run.
- The documented rationale for MaRI's automatic `tau` is corrected, in the
  `croma.metrics.tau` module docstring and in "Choosing `tau`" on the metrics page. It used
  to read `exp(-d / tau)` as if each anchor's nearest neighbour sat at distance zero, which
  overstated how sharply the weights grade inside one neighbourhood. Typed neighbours inside
  a fixed `k` lie in a narrow distance band, so within one neighbourhood the weights are
  close to flat at the automatic `tau`, and most of MaRI's departure from RI comes from
  comparing different anchors. The recommendation is unchanged: leave `tau` automatic. No
  computed value changes.

- Six tile encoders (DINOv2-B, H-optimus-0, H-optimus-1, Prov-GigaPath, GPFM and mSTAR)
  are now extracted with their authors' preprocessing recipes, the ones slide2vec uses, in
  place of the transform timm resolved from each checkpoint's hub config. The hub configs
  held timm's defaults or the checkpoint's native resolution: DINOv2-B and GPFM upsampled
  every 256-px tile to 518, H-optimus-0/1 kept the central 224 instead of the whole tile,
  Prov-GigaPath squashed the whole tile instead of taking its central 224, and mSTAR used
  a 224/248 crop with mean/std 0.5 instead of the whole tile with ImageNet statistics. All
  six were re-extracted and re-scored on Camelyon, TCGA-4×4 and Tolkach-ESCA, and their nIPD
  cells re-run. The DINOv2-B Camelyon row now agrees with the FMTF benchmark's slide2vec
  6.3.3 run (median 0.0282 vs 0.0283, F(0) 0.401 vs 0.401, LTM₁₀ −0.1784 vs −0.1784).
  Median CRoMa (m = 5), old → new:

  | Encoder | Camelyon | TCGA-4×4 | Tolkach-ESCA |
  | --- | --- | --- | --- |
  | DINOv2-B | 0.0497 → 0.0282 | 0.0061 → 0.0139 | 0.1754 → 0.1517 |
  | H-optimus-0 | 0.0450 → 0.0520 | 0.0541 → 0.0609 | 0.2318 → 0.2413 |
  | H-optimus-1 | 0.0818 → 0.0699 | 0.0879 → 0.0962 | 0.2600 → 0.2604 |
  | Prov-GigaPath | 0.0087 → 0.0079 | 0.0510 → 0.0472 | 0.1317 → 0.1400 |
  | GPFM | −0.1038 → −0.0540 | 0.0373 → 0.0477 | 0.2406 → 0.2029 |
  | mSTAR | 0.0225 → −0.0390 | 0.0594 → 0.0610 | 0.1869 → 0.1836 |

  mSTAR's Camelyon margin turns negative: its biological kNN accuracy is unchanged
  (0.979 → 0.981) while the centre becomes almost perfectly recoverable (0.984 → 0.999).
  The other encoders' CRoMa is unchanged. F(0), LTM₁₀, RI and MaRI are in `results/`.
- Re-scoring moved two cohorts' shared operating point, the lower median of the per-model
  `k*`: TCGA-4×4 from `k = 71` to `k = 81` (the published 71 already disagreed with a local
  re-run, which resolved 91), and Tolkach-ESCA from `k = 61` to `k = 71`. Every encoder's
  RI and MaRI on those two cohorts moves with it; CRoMa does not depend on `k`. Camelyon
  stays at `k = 11`.
- The published confounder kNN accuracies (`conf_bacc`) predated the shared-support
  benchmark changes and differed from what the current benchmark computes by up to 0.007
  on the tile cohorts and 0.005 on PCaBiop (PRISM 0.992 → 0.987, MOOZY 1.000 → 0.995).
  They are now the current values. No other PCaBiop column changed.
- Adding Mettle to the tile panel left every cohort's shared operating point where it was:
  Camelyon `k = 11`, TCGA-4×4 `k = 81`, Tolkach-ESCA `k = 71`, now the lower median over 27
  encoders. No other encoder's published value changed.
- Each cohort table's caption now states the `k` its k-dependent columns are read at and the
  roster it is the median of. The shared `k` is recomputed over the current panel, so it
  can move when an encoder joins; this file records every move (ADR-0021).
- Every cohort page now shades its tables, including the nIPD tables, by that cohort's own
  source: orange where an encoder's disclosed pretraining or institutional provenance
  overlaps it (GPFM on Camelyon, the TCGA-trained encoders on TCGA-4×4, the RudolfV-2
  family's Charité overlap on Tolkach-ESCA, MOOZY on PCaBiop). Only the aggregate and
  TCGA-4×4 were shaded before. Each cohort CSV gains an `exposed` column, and a legend now
  follows every shaded table.

- The paper dropped the "Beyond counts:" prefix from its title in the arXiv v2 revision;
  it is now *A distributional robustness margin for pathology foundation models*. The
  README, the documentation site and the `preferred-citation` in `CITATION.cff` cite the
  new title, and the suggested BibTeX key follows it (`grisi2026beyond` →
  `grisi2026distributional`).
- `CITATION.cff` records the released package version again (it still said 0.1.0; the
  package is 0.3.0).
- The distribution explorer draws smooth density curves instead of raw histograms: the
  committed 200-bin counts convolved with the manuscript figures' kernel (Gaussian, at
  Scott's bandwidth), so the site's distributions and the paper's ridgelines read as the
  same object. The drag readout still counts the raw bins. In a comparison both curves
  are filled — translucent fills whose overlap reads as the blend of the two hues, with
  the strokes keeping each boundary — and each encoder's name takes its distribution's
  hue. The detail plot gained a `CRoMa` axis title in place of the "samples" corner
  annotation. Every cohort page now mounts
  the explorer pinned to its cohort (`data-cohort`), alongside the aggregate page's
  cross-cohort mount.
- A run's per-sample distributions are found through the output layout
  (`layout.sample_distribution_path`), from the directory of the `metrics.csv` being read,
  not through the path a result row recorded. The paper's F(0) macros and the CRoMa
  ridgeline therefore read existing runs from any checkout, without migration. The
  ridgeline now fails, naming the model and the expected file, when a model with a finite
  CRoMa has no distribution; it used to leave that model out silently. New runs record
  `*_samples_path`, `embedding_path`, `distribution_path` and the cache's `payload_path`
  relative to the repo root (`output/...`) instead of from the checkout that ran them. No
  value or column changed.

### Added

- Mettle (`slideflow-labs/Mettle`), a scanner-robustness fine-tune of H-optimus-0, joins the
  tile panel on Camelyon, TCGA-4×4 and Tolkach-ESCA, with its nIPD cells. Median CRoMa
  (m = 5) 0.204 / 0.114 / 0.367; mean rank 6.3, fifth of 26 ranked encoders.
- Mettle-1.5 (`slideflow-labs/mettle-1.5`), an acquisition-robustness fine-tune of
  H-optimus-0 from Mettle-1's authors, joins the tile panel on Camelyon, TCGA-4×4 and
  Tolkach-ESCA, with its nIPD cells. Median CRoMa (m = 5) 0.277 / 0.149 / 0.426; mean rank
  3.3, second of 27 ranked encoders, and it joins Mascaret on the Pareto frontier. Its rows
  are shaded yellow, like Mettle-1's: its authors disclosed that PathoROB RI was one of the
  metrics used for its checkpoint selection (ADR-0020). Its fine-tuning corpus is
  undisclosed, so no cohort overlap is declared.
- Yellow row shading for encoders whose authors disclosed using PathoROB RI on these
  cohorts during development, e.g. in checkpoint selection, with its legend beneath every
  table that shows it (‡ in the README, which cannot shade). Mettle's authors used
  PathoROB RI as one of several criteria to choose the released checkpoint. Ranks are not
  adjusted (ADR-0020). The fact is the new `benchmark_selection` column of
  `model_metadata.csv`, published as `benchmark_selected` in `cross_benchmark.csv`.

- Link-preview metadata (Open Graph) on every documentation page, via
  `sphinxext-opengraph` in the `docs` extra: sharing a docs URL now renders a title, a
  per-page description and the dataset-montage image instead of a bare link.
- `croma.downstream.probe_sweep_with_predictions` runs the confounder-biased probe sweep
  and keeps every probe's decision margins on each test set, the held-out rows they belong
  to and the chosen regularisation, in a `ProbeSweepRecord`. Its accuracy matrices are
  bit-identical to `probe_sweep_over_test_sets`; recording draws no random numbers.
- `train_rows_per_slide` on every form of the sweep, for a low-data regime: each training
  slide contributes that many of its rows and validation shrinks by the same factor, while
  the slides, the held-out rows and every test set stay the full-tile sweep's. Unset, or
  equal to `rows_per_slide`, the sweep is unchanged to the bit.
- `scripts/studies/apd/probe_records.py` writes one prediction record per cohort, encoder
  and training-tile level under `output/studies/probe-records/`, keyed by tile identity;
  every full-tile record must reproduce its APD cell to within 1e-9.

### Removed

- **BREAKING: RI/MaRI results and benchmark artifacts now use only the positive shared
  support contract.** `RobustnessResult.support` is required; the complementary aggregate
  `undefined_frac` field and the temporary RI-/MaRI-prefixed support and cause columns are
  removed. The benchmark writes one shared `support` plus the three shared cause fractions.
  CRoMa results, caches and raw rows carry no support or aggregate coverage fields because CRoMa
  requires every requested evaluation unit to be scoreable. Caches written with any retired
  schema are stale and recomputed; no compatibility conversion or silent full-support
  default remains.

## [0.3.0] - 2026-08-11

Expands the published robustness panel from 21 to 26 encoders and rebuilds the documentation
site around the per-sample `CRoMa` distribution. Five new tile-encoder families were extracted
across PathoROB and republished with auditable provenance, a fifth whole-slide encoder joined
the slide panel, and the `croma` console script is gone.

### Removed

- **BREAKING: the `croma` console script.** `croma 0.1.0` installed a `croma` command with
  the subcommands `ri`, `mari`, `croma`, `build-embedding-manifest` and `expand-embeddings`;
  it is gone, along with `src/croma/cli.py`, its documentation page and its entry point in
  `pyproject.toml`. The library is used through its Python API, and the CLI was a thin
  argparse wrapper over exactly that API — nothing internal depended on it, and keeping it
  meant maintaining a second public front door that had to be kept in step with the first.
  Every command has a direct replacement: `croma ri`, `croma mari` and `croma croma` are
  `RI.compute`, `MaRI.compute` and `CRoMa.compute` (each takes the `features` array and the
  manifest that the CLI loaded for you with `numpy.load` and
  `croma.metrics.pairs.load_manifest`); `expand-embeddings` is
  `croma.expand_features_to_manifest`; and the deduplicated embedding manifest it consumed
  comes from `croma.alignment.build_embedding_source_manifest`. No metric, default or
  numerical behaviour changed.

### Added

- **Mascaret and Phaet** as tile encoders, served through one shared Waiv backend at immutable
  checkpoint revisions with the released 224 px preprocessing and checkpoint-native output
  normalization.
- **The RudolfV 2 family** — the teacher plus its two distilled students — at immutable
  revisions, with a shared native-square backend that pools the CLS token with the mean of the
  patch tokens after excluding all eight register tokens.
- **PRISM2**, a fifth whole-slide encoder. It tops both slide benchmarks, making the two
  PRISM-family encoders the only biology-dominant slide models, and shows essentially no
  downstream degradation. With five encoders the shared median-*k* no longer collapses, so the
  slide panel's *k*\* exception now rests on composition sensitivity rather than on *n* = 4.
- **`--image-path-map`** for extraction: an access-only mapping that preserves canonical
  manifest identity and resolves a mirror only when embeddings actually need computing.
- **A `:results-value:` documentation role.** Run-derived numbers in prose are computed from
  the committed `results/` at build time, and an unknown function, model or column fails the
  warnings-as-errors build. It immediately caught three drifted hand-typed numbers.

### Changed

- **The public panel is 25 pathology encoders plus the DINOv2-B control**, recomputed end to
  end on Camelyon, TCGA-4×4 and Tolkach-ESCA under the sparse shared-median-*k* protocol. For
  the original 21 models every comparable numeric field moved exactly zero. TCGA-2×2 remains
  local and supplementary rather than a fourth public cohort.
- **Downstream nIPD validation covers the five new encoders**, under the unchanged 20-repeat
  protocol and frozen splits. All 36 expanded-panel tile correlations stay positive and
  significant; no sign or significance-threshold changed.
- **Each cohort cell in the aggregate table reads `CRoMa`/LTM₁₀** rather than the margin
  alone, so the table shows both axes it ranks on. Every published value is unchanged — the
  CSV only gains columns.
- **The documentation site is consolidated around the distribution explorer**, redesigned as
  master–detail: an always-visible overview of all 26 encoders above a detail view with a
  range brush and a compare-with overlay. The three cohort pages fold into one results page
  with stable anchors, and the static ridgeline figures are retired.
- **Model tables, exposure markers and family styling are driven from machine-readable
  provenance**, including parent/fine-tune and teacher/student relationships and a
  conservative Charité/CHA exposure caveat.
- **Embedding publication is crash-safe and identity-checked.** Matrices and provenance
  sidecars form one artifact contract; resume validates checkpoint revision, extraction
  contract, precision, manifest, batch size, dtype and shape; and provenance is folded into
  the embedding fingerprint, so a metric cache cannot reuse a stale matrix. An interrupted
  extraction can no longer be mistaken for a complete one.

### Fixed

- **RI and MaRI tail statistics reached the aggregate CSV as `NaN`.** The benchmark computed
  finite per-sample `median_value`, `q_alpha` and `ltm_alpha` but dropped them when
  serializing summaries and when reading cached payloads.
- **The distribution explorer's range brush never worked.** `pointerdown` triggered a full
  re-render, destroying the SVG that held the pointer capture, so every drag collapsed to a
  single-bin click.
- **A package-only release no longer fails CI.** A test required the committed results
  provenance to name the currently installed version, which compares historical producer
  metadata against the current runtime. The artifact-list and checksum guarantees are
  unchanged.

## [0.2.0] - 2026-08-05

### Added

- **`CRoMaResult.f0` — the confounder-dominant fraction `F(0)`, computed by CRoMa itself.**
  It is the empirical CDF of the per-sample margin at zero: the fraction of *defined*
  evaluation units whose CRoMa is `<= 0`. The inequality is closed, so an exactly contested
  unit counts as confounder-dominant, and the denominator is the defined units only — the
  same distribution `q_alpha` and `ltm_alpha` are read off. Under `all` each defined
  manifest sample contributes once; under `paired_2x2` each defined subset occurrence does,
  so a sample scored in two subsets contributes twice. With nothing defined it is `nan`, and
  `undefined_frac` remains the separate measure of missing support over all units. The value
  is surfaced as `croma_f0` in the benchmark's
  metrics rows, m-sweep rows and cache payloads; a cached m-sweep entry written before this
  column existed is no longer treated as a hit. `scripts/tools/export_results.py` now
  publishes the stored value instead of recomputing it from the per-sample artifact (where
  it used the open `< 0` boundary), and fails on a run that predates the column rather than
  publishing a NaN column. No existing statistic changed.

### Changed

- **BREAKING: the evaluation design `dataset_wide` is now `all`, and it is the default.**
  The name was verbose and assumed the supplied evaluation set is naturally called a
  dataset; the design simply scores every supplied manifest row together, as one
  evaluation scope. `all` and `paired_2x2` are now the only accepted public values, and
  `all` is what every public Python entry point selects when the caller says nothing, and
  `paired_2x2` is the one that has to be asked for. This flips the previous library
  default, which was
  `paired_2x2`: a call that omitted `evaluation_design` and relied on it must now pass
  `evaluation_design="paired_2x2"` explicitly. There is no alias, no warning and no
  migration shim: passing `dataset_wide` raises, naming only `all` and `paired_2x2`.
  `paired_2x2` keeps its occurrence semantics and its subset construction unchanged, and
  the numbers `all` produces are exactly the ones `dataset_wide` produced. Results and
  persisted artifacts record the resolved value as `evaluation_design: "all"`, and because
  the design is part of the benchmark cache key, artifacts cached under `dataset_wide` are
  not reused — they are recomputed. A cached RI/MaRI summary must now name its own
  `evaluation_design` and `evaluation_unit` to be read back at all: a summary that cannot
  say which design produced it cannot be shown to match the one being run, so it is
  recomputed rather than adopted under a guessed default. For the same reason
  `scripts/tools/analyze_results.py` now fails on per-sample rows carrying an unrecognized
  design instead of silently reporting a reading it would have suppressed.

- **BREAKING: the manifest's required `slide_id` column is now `group_id`.** The field
  never meant "slide": it names the *independence group* a sample belongs to — a slide, a
  patient, a specimen, an acquisition — and candidates sharing a query's value are excluded
  before neighbours are selected. `slide_id` made a statistical contract read as a
  pathology-specific one. There is no alias, no deprecation period and no configurable
  group column: a manifest carrying only `slide_id` fails naming the missing `group_id`,
  and a blank or missing `group_id` fails rather than passing as a group of its own. If
  both columns are present only `group_id` has metric semantics. Rename the column in every
  manifest (`csv` header and preparation script), and re-run scoring: `group_id` is part of
  the manifest fingerprint and the embedding-alignment key, so changing a row's value
  invalidates score-dependent cached artifacts. The embedding matrices themselves stay
  reusable — a benchmark maps its rows onto a tileset by tile identity, `(sample_id,
  image_path)`, which this change does not touch — but a deduplicated embedding manifest
  written before the rename no longer matches its manifest and must be re-emitted.
  Per-sample benchmark artifacts now carry a `group_id` column, and
  `scripts/studies/bootstrap_uncertainty.py` reports `n_groups` where it reported
  `n_slides`.

### Added

- **`croma.nipd`**, normalized integrated performance degradation. It divides the
  repeat-mean degradation curve by above-chance baseline skill and integrates it over
  Cramér's \(V\) by the trapezoidal rule. This corrects unequal baseline headroom while
  preventing the density of a benchmark's sampled splits from defining their weight.
  The supplied Cramér's-\(V\) coordinates must span 0 to 1, and mean baseline balanced
  accuracy must exceed chance; there is no additional weak-skill gate. See ADR-0018.
- **`results/`, a tracked publication artifact.** A small set of CSVs, a binned
  distribution payload and a provenance sidecar, written from the benchmark runs by
  `scripts/tools/export_results.py`. The documentation site renders them, and the README's
  results table is a generated region of the file rather than a hand-typed one.
  `output/` is unchanged: still git-ignored, still safe to wipe. See ADR-0016.
- **A results section on the documentation site** — a cross-cohort aggregate with two
  independent rank columns and no combined score, per-cohort pages carrying the full column
  set, and a distribution explorer that counts the samples in any range you drag over.
- **`tests/test_results_export.py`**, which regenerates `results/` from `output/` and fails
  on any difference, so a benchmark re-run that was never republished is caught rather than
  silently leaving stale numbers on a public site. It skips where `output/` is absent.

### Removed

- **`croma.napd`**, the equal-weight average of chance-normalized degradation over sampled
  splits. It is replaced by `croma.nipd`, whose trapezoidal integral targets a uniform
  average over Cramér's \(V\) instead of the empirical density of a benchmark's grid.
  No compatibility alias is retained because the two names denote different estimands.

### Fixed

- **Dark-mode figures.** The page background is now stripped before the dark pass rather
  than after — the strip matched on white, and the dark pass had already recoloured it, so
  every plotted figure sat in a visible grey box. And a colour now inverts when it is
  merely very pale, whatever its hue: nothing legible is drawn that pale, so a pale tint is
  always a background wash.

## [0.1.0] - 2026-07-28

First public release of `croma`, a lean library of robustness metrics for pathology
foundation models: the representation-level metrics (RI, MaRI, and the flagship
cross-confounder margin metric) plus `croma.downstream`, which measures shortcut
susceptibility on a downstream task (the confounder-biased probe protocol and its two
reductions, APD and nAPD).

`croma.downstream` is numpy/sklearn-only and adds no install weight; `torch` remains
confined to the `[repro]` extra. See ADR-0011.

This is the first release under the name `croma`. Everything below describes the
package as you first receive it. The bullets under *Changed* and *Removed* record
decisions taken during pre-release development; they are here because they explain
why the API looks the way it does, not because any released version behaved
differently.

> The project was briefly distributed as `cross-margin` 1.0.0 (March 2026), before the
> metric was renamed and before `tau` was resolved automatically. That name is retired;
> `croma` is the only supported distribution. There is no upgrade path from it, and no
> `cross-margin` code is carried forward.

### Added

- **Public API:** `RI`, `MaRI`, `CRoMa`, `probe_sweep`, `apd`, `napd`,
  `expand_features_to_manifest`, and `__version__`. The metric classes are namespaces of
  classmethods; nothing is instantiated.
- **`croma.downstream.probe_sweep`**, the confounder-biased probe protocol: it trains a
  biology probe on frozen embeddings while a schedule walks the training set from balanced
  to fully confounded, scores each probe on test rows that do not move, and returns the
  `(n_splits, n_iterations)` matrix `apd` and `napd` reduce — untouched, with no reshaping.
  It consumes embeddings and a split assignment only: no model is loaded, no manifest read
  and no output layout referenced, which is the boundary ADR-0011's narrowing of ADR-0002
  rests on. Two further PathoROB functions are vendored verbatim for it under the same
  terms as the APD reduction — the split-mapping helper and the logistic-probe trainer —
  and `tests/fixtures/pathorob_schedule_parity.json` holds the schedules upstream's own
  helper produces, which croma must reproduce exactly. `croma.downstream` also exposes
  `probe_sweep_over_test_sets`, which scores an unseen confounder off the same training
  pass, `pathorob_schedule`, which builds PathoROB's own schedules, and `IN_DOMAIN`, the
  key the sweep's own held-out matrix comes back under; none is promoted to the top level,
  so none carries a stability promise. `probe_sweep_over_test_sets` additionally takes
  `arrange_slides`, replacing the one step of a replicate that decides which slides a split
  trains on and which sit in the held-out tail — for a cohort whose slides cannot be ordered
  freely, such as PathoROB's Tolkach-ESCA and its per-replicate case split. Its default is
  the sweep's own shuffle, so the reference protocol is unchanged; see ADR-0015. The
  protocol is numpy/sklearn only and adds no install weight.
- **`croma.downstream.apd`**, PathoROB's Average Performance Drop, reducing the same
  `(n_splits, n_iterations)` accuracy matrix as `napd` but against raw accuracy and with
  no `chance` argument. It is reported as the *faithful reference*, so its reduction is
  vendored verbatim from PathoROB (BSD 3-Clause, © 2025 BIFOLD Pathomics) rather than
  reimplemented — vendored rather than depended on, because PathoROB is not on PyPI and
  PyPI rejects direct-URL dependencies. The vendored code is frozen: upstream changes
  deliberately do not propagate. `tests/fixtures/pathorob_apd_parity.json` pairs accuracy
  matrices PathoROB published with the APD values PathoROB published for them, and the
  reduction must reproduce them exactly; the fixture is hermetic, so it runs in CI with no
  PathoROB checkout and no skip path. Attribution ships in the distribution as `NOTICE`.
  Note `apd` keeps PathoROB's mean-of-ratios order while `napd` uses ratio-of-means; the
  two are deliberately not aligned. See ADR-0011 and ADR-0014.
- **`croma.downstream.napd`**, the skill-normalized Average Performance Drop, reducing
  an `(n_splits, n_iterations)` matrix of balanced accuracies against an explicit
  `chance = 1 / n_biological_classes`. Skill is accuracy above chance, so the value is
  the share of *learnable* signal the confounder destroys and is comparable across tasks
  with different class counts. It averages the replicate axis before taking the ratio,
  unlike APD — the one deliberate deviation from PathoROB's reduction, recorded in
  `docs/adr/0014-napd-averages-replicates-before-taking-the-ratio.md`. It carries no
  skill floor: every admissible input yields a value.
- **`croma` CLI** with `ri`, `mari`, `croma`, `build-embedding-manifest`, and
  `expand-embeddings` subcommands, each printing a JSON payload to stdout.
- **Documentation site** built with Sphinx and published to GitHub Pages, covering the
  metrics, the manifest and embedding contracts, the two evaluation designs, the CLI,
  and an autodoc API reference. Installable with the new `docs` extra. See
  `docs/adr/0009-docs-are-sphinx-on-github-pages.md`.
- **`RobustnessResult.tau`**, reporting the temperature MaRI actually scored with. `nan`
  on RI, which carries no temperature. `croma mari` additionally reports `tau_source`.
- **Design documentation under version control:** `CONTEXT.md` (glossary and casing map)
  and the architecture decision records in `docs/adr/`, so the reasoning behind the
  numbers and figures in the paper survives in the repository.

### Changed

- **MaRI's `tau` now defaults to automatic, per-dataset selection.** `MaRI.compute` and
  `MaRI.compute_curve` take `tau=None` by default, resolving it to the median typed
  (`SO`/`OS`) neighbour cosine distance at the operating `k`. Previously `tau` defaulted
  to a fixed `0.2`.

  This matters because MaRI weights neighbour evidence by `exp(-d / tau)`, so a
  principled `tau` sits on the scale of the typed-neighbour distances — and that scale is
  a property of each embedding. One fixed `tau` shared across models sharpens the margin
  for some and flattens it for others, which is the distortion MaRI exists to remove. The
  old default was off-scale enough to trip the package's own `warn_tau` check on the
  package's own toy fixture. The benchmark pipeline had always resolved `tau` per model;
  the library default now agrees with it.

  Selecting `tau` this way is not circular: `k` is chosen by biological kNN balanced
  accuracy, which never consults the weighting, so `k` is fixed before `tau` is chosen.
  An explicit `tau` is still honoured, and still warned about when off-scale.
- **The sdist is now an explicit include list** (`src`, `tests`, `docs`, `scripts`, and
  the metadata files) rather than "everything not ignored by git", so untracked scratch
  cannot reach PyPI.
- **Renamed the flagship metric CCMR → CRoMa.** The Cross-Confounder Margin Ratio
  (`CCMR`) is now the Cross-confounder Robustness Margin (`CRoMa`), and the library
  is named after it. This is a **name-only change, not a behaviour change**: the
  computation is identical and no reported value changes. "Ratio" was inaccurate —
  the metric is a signed, normalized margin in `(-1, 1)` (neutral at 0), not a
  ratio in `[0, ∞)` — and the new name shares "Robustness" with RI and MaRI.
  Casing disambiguates the homonym: `croma` (all-lowercase) is always the library,
  `CRoMa` (mixed case) is always the metric. This is a clean break with no `CCMR`
  compatibility shims. See `docs/adr/0001-rename-ccmr-to-croma.md`.
- **Renamed the optional extra `[bench]` → `[repro]`.** The extra that pulls in the
  paper-reproduction stack (data prep, embedding, plotting) is now installed with
  `pip install "croma[repro]"`. This is a name-only change; the dependency set is
  unchanged.
- **Adopted a src layout.** The package now lives under `src/croma/` so that the
  installed wheel — rather than the working tree — is exercised by tests and by
  `import croma`. Only the `croma` package ships in the wheel; `scripts/`, `tests/`,
  and `paper/` are excluded from the distribution.
- **Reset the version to `0.1.0`** for the first public, metrics-only release. The
  public API is the leanest surface: `RI`, `MaRI`, `CRoMa`,
  `expand_features_to_manifest`, and `__version__`.

### Removed

- **`croma.plotstyle` and its bundled typefaces are not part of the package.** The shared
  plot identity now lives with the benchmark plotting library as `plotting.style`
  (`scripts/bench/plotting/`). It was only ever imported from `scripts/` — nothing in the
  metrics library used it, and it was never exported from `croma/__init__.py` — while its
  four Arimo faces accounted for 1.93 MB of a 2.1 MB wheel, paid by every installer for a
  convenience that needs `matplotlib` from the `[repro]` extra to do anything. The wheel is
  now 63 KB, and "depends only on `numpy`, `pandas`, `scikit-learn` and `tqdm`" describes
  what is installed, not just what is imported. Rendering was always driven from `scripts/`,
  so no figure changes. See ADR-0017.

- **Dropped the `prune_ss_oo` and `summarize_by_mean` options** from `RI.compute`,
  `MaRI.compute`, and the benchmark driver (`--prune-ss-oo`, `--summarize-by-mean`),
  together with the code that existed only to serve them. Both were exploratory and
  have been abandoned. Neither was ever used to produce a committed result, so **no
  reported number changes**.
  - `summarize_by_mean` replaced a metric's headline `value` with the mean over the
    whole k-curve and `std` with the spread *across k*, while leaving every other
    column in the same row (tail metrics, `median`, undefined fractions, per-sample
    values) computed at a single `k = k_max`. The row mixed two incompatible
    estimators under one set of column names. `value` is now always the pooled score
    at the operating k, and `std` always the spread across pairs.
  - `prune_ss_oo` restricted neighborhoods to informative (SO/OS) neighbors, which
    drove `undefined_frac` to zero by construction and so destroyed the very
    diagnostics it was meant to sidestep. The SS/OO diagnostic columns
    (`undefined_frac`, `ss_dominated_undefined_frac`, `oo_dominated_undefined_frac`,
    `mixed_undefined_frac`) are **unchanged** and remain fully reported.
  - Both flags silently forced `selected_k = k_max`, overriding the requested k
    operating point. Removing them makes the k protocol (per-model `k-star` or the
    shared `median-k`) the sole determinant of the operating k.
  - Consequently removed: the `results/render_manifest.json` artifact (it carried
    only these two flags) and the four figures that only made sense under them
    (RI/MaRI cumulative-mean k-sweeps and RI/MaRI sample-distribution plots).
    `plot_croma_sample_distributions` is retained.

### Fixed

- **The reproduction study's Tolkach-ESCA case arrangement is deterministic.** It selected
  a replicate's held-out cases by iterating `set(test_cases) & set(cases)`, and slides land
  in the held-out tail in the order they are iterated — so which cases sat outermost
  followed CPython's per-process string hashing. The tail is narrower than the number of
  cases a replicate draws, so this decided the test set's *membership*, not just its order,
  and Tolkach's stored accuracy matrices were never reproducible across processes. The
  intersection is now sorted.

  This is a **study-layer** fix: nothing in the distributed package changes, since
  `scripts/` is not shipped. It is recorded here because it bears on the reproducibility of
  published numbers. The behaviour was inherited verbatim from PathoROB's own driver, so
  sorting is a deliberate divergence from the reference protocol on one of the three
  faithful benchmarks, and **every Tolkach number moves once the sweep is re-run**. The
  committed Tolkach matrices predate the fix and are not regenerated here. See #105.

[Unreleased]: https://github.com/clemsgrs/croma/compare/0.3.0...HEAD
[0.3.0]: https://github.com/clemsgrs/croma/releases/tag/0.3.0
[0.2.0]: https://github.com/clemsgrs/croma/releases/tag/0.2.0
[0.1.0]: https://github.com/clemsgrs/croma/releases/tag/0.1.0
