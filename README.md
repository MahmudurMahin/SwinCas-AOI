# SwinCas-AOI

## Contest presentation

[Open the IEEE Seoul Section Student Paper Contest slides](presentation/SwinCas-AOI_Presentation.pdf). The slides report the benchmark results from the submitted contest paper.

## Lab validation

The separate lab validation run evaluated 2,051 DsPCBSD+ validation images. It combined predictions from independently trained Swin and ConvNeXtV2 detectors using weighted boxes fusion. The validation data were also used for checkpoint selection.

- [Comparison results](results/lab_validation/comparison.csv) compare Swin, ConvNeXtV2, and their ensemble.
- [Detailed metrics](results/lab_validation/metrics.json) provide the recorded evaluation results.
- [Evaluation settings](results/lab_validation/evaluation_settings.json) record the settings used for the run.
- [Code and saved configurations](code/lab_validation/) document the training configuration and ensemble evaluation used for this validation run.

The lab results should be interpreted with their own checkpoint and evaluation settings. Exact equivalence to the contest paper's experiment has not been established. AP50:90 and AP50:95 refer to different overlap ranges.

The saved configurations and scripts may reference dataset, checkpoint and output paths from the lab server. Running the experiment elsewhere requires access to the corresponding data and weights and updates to those paths.
