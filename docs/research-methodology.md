# Research Methodology

## Programmed vs. Emergent Separation

All programmed mechanics are cataloged in [programmed-rules.md](programmed-rules.md) with explicit ablation flags. Group formation, group sizes, specialization, free-riding equilibria, and vertical niche separation are never hardcoded.

## Experimental Controls & Statistical Rigor

- Multi-seed execution (`>= 20` seeds per condition via `multiprocessing.Pool`) with deterministic `SeedSequence` streams.
- Conditions are summarized with sample `mean`, sample standard deviation (`sd`), and percentile bootstrap 95% confidence intervals.
- Baseline comparisons report `diff_vs_baseline`, bootstrap 95% CI of the difference, Cohen's `d` effect size, and Welch's unequal-variance t-test `p_value`.
- 2D vs. 3D comparisons (`exp_f`) match expected encounter fraction analytically (`matched_2d_perception_radius`).
- Every run records a reproducibility manifest (`engine_version`, `obs_version`, `network_version`, `base_config_hash`, seed list).
