# Run the SwinCas-AOI lab validation

This command evaluates two trained checkpoints and their weighted boxes fusion (WBF) ensemble on the DsPCBSD+ validation split. The [recorded lab results](../../results/lab_validation/) are available separately from the contest paper's benchmark results.

1. Download [Data_COCO.zip](https://github.com/MahmudurMahin/SwinCas-AOI/releases/tag/v1.0) and extract it into the repository root. The default layout is `Data_COCO/val2017/` and `Data_COCO/annotations/instances_val2017.json`. If you extract it elsewhere, pass `--data-root` followed by the path to the folder containing `val2017` and `annotations`.
2. Obtain the two checkpoints from the authors or use the copies from the lab archive. The recorded lab run used ConvNeXtV2's `best_coco_bbox_mAP_epoch_36.pth` and Swin's `best_coco_bbox_mAP_epoch_39.pth`. The checkpoint arguments below assume both are under `checkpoints/` in the repository root. The checkpoint files are separate from the dataset ZIP.
3. Use a CUDA-enabled PyTorch environment with MMDetection, MMPretrain, MMCV, MMEngine, OpenCV (`cv2`), NumPy, pycocotools and ensemble-boxes. For the recorded versions, see [evaluation_settings.json](../../results/lab_validation/evaluation_settings.json). The recorded environment used Python packages including PyTorch 1.13.1, torchvision 0.14.1, MMCV 2.1.0, MMEngine 0.10.7, MMDetection 3.3.0 and MMPretrain 1.2.0.
4. From the repository root, run the command below. You may pass absolute checkpoint paths instead of the example paths. Use a new output directory for each run.

```sh
python code/lab_validation/ensemble_wbf.py --conv-checkpoint checkpoints/best_coco_bbox_mAP_epoch_36.pth --swin-checkpoint checkpoints/best_coco_bbox_mAP_epoch_39.pth --output-dir work_dirs/lab_validation
```

The output includes `comparison.csv`, `metrics.json`, prediction files and visualization images. The [recorded settings](../../results/lab_validation/evaluation_settings.json) use repository-relative dataset paths and retain the original annotation checksum. If you retrain the detectors using the supplied configs, run training from the repository root with both `Data_COCO/train2017/` and the training annotations in place. Retraining can produce different checkpoints and scores.
