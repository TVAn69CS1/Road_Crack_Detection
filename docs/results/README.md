# Saved experiment summaries

These compact tables were generated from the project runs:

- `upstream_validation_comparison.csv`: An/Nguyen option comparison on the 68-image validation split (pre-postprocessing).
- `preprocessing_summary.csv`: mean and median GT crack/background contrast for preprocessing stages.
- `module3_all_summary.csv`: per-image road-marking and initial-mask pixel fractions for the 455-image run.
- `evaluation_summary_validation.csv` / `evaluation_summary_test.csv`: Module 4 aggregated Precision, Recall, F1, IoU, Dice, and Skeleton metrics.
- `runtime_summary_validation.csv` / `runtime_summary_test.csv`: Module 4 stage-by-stage and end-to-end processing time breakdown.
- `ablation_e0_e8_validation.csv` / `ablation_e0_e8_validation.md` / `ablation_e0_e8_test.csv` / `ablation_e0_e8_test.md`: E0–E8 ablation results.
- `ablation_e7_breakdown_validation.csv` / `ablation_e7_breakdown_test.csv`: Step-by-step E7 post-processing breakdown.
- `ablation_e8_marking_validation.csv` / `ablation_e8_marking_test.csv`: Impact of E8 HSV road-marking exclusion on road-marking images.
- `full_pipeline_comparison_validation.csv` / `full_pipeline_comparison_validation.md`: 32-configuration comparison (preprocessing × feature × threshold) with Module 4 post-processing on the validation split.

Full intermediate masks, final masks, overlays, and charts are generated under `results/` by the commands in [`pipeline.md`](../pipeline.md); that output directory is ignored by Git.
