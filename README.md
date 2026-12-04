# SwinCas-AOI

The [contest slides](presentation/SwinCas-AOI_Presentation.pdf) describe our defect detector and the benchmark results reported in the paper.

## Dataset

[Download Data_COCO.zip](https://github.com/MahmudurMahin/SwinCas-AOI/releases/tag/v1.0) from the release page. It contains the training and validation images and their COCO annotations.

## Lab validation

We ran a separate check on 2,051 validation images. We compared Swin and ConvNeXtV2 individually and combined their predictions using weighted boxes fusion (WBF).

- [Training configs and ensemble code](code/lab_validation/)
- [Model comparison](results/lab_validation/comparison.csv)
- [Detailed scores](results/lab_validation/metrics.json) and [evaluation settings](results/lab_validation/evaluation_settings.json)
