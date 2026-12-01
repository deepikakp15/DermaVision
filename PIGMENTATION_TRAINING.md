# Experimental pigmentation classifier pipeline

Run preparation, grouped train/validation/test splitting, MobileNetV3-Small
transfer learning, held-out evaluation, and Grad-CAM export as one command from
the project root:

```bash
.venv/bin/python train_pigmentation_pipeline.py
```

The pipeline reads `dataset copy/` and writes only to
`runs/pigmentation_training/`. It does not alter the source dataset, existing
classifier checkpoints, acne detector, DECA/FLAME reconstruction, or viewer.
It uses MPS automatically when available, 224-pixel inputs, batch size 16,
zero data-loader workers, training-only augmentation, validation-macro-F1
checkpoint selection, and early stopping. The first run downloads the official
torchvision MobileNetV3-Small ImageNet initialization (approximately 10 MB) if
it is not cached. It does not fall back to random initialization. If Python's
CA bundle rejects the official download, the pipeline retries through the
system `curl` client and verifies the weight file hash before loading it.

## Resume and stage controls

An interrupted training run can be resumed from its last saved epoch:

```bash
.venv/bin/python train_pigmentation_pipeline.py --resume
```

The deterministic prepared manifest is reused when resuming. If preparation
completed but no epoch checkpoint was saved, `--resume` starts from the
pretrained initialization. Existing checkpoints are not overwritten without
`--resume`. Other completed stages can be skipped when their saved outputs
exist:

```bash
.venv/bin/python train_pigmentation_pipeline.py --skip-preparation
.venv/bin/python train_pigmentation_pipeline.py --skip-training --skip-preparation
.venv/bin/python train_pigmentation_pipeline.py --skip-evaluation --skip-gradcam
```

Use `--help` for seed, device, batch-size, epoch, patience, and output-directory
options. The default split seed is `20261018`.

## Run outputs

The run directory contains a source manifest and class mapping, exact/near
duplicate report, per-class split counts, fixed-seed sample contact sheet,
training history and curves, best and resumable checkpoints, held-out test
metrics and confusion matrix, test predictions, Grad-CAM examples for the
pigmentation and dark-spots classes, inference source, and a run-specific
README.

Predict an image after training:

```bash
.venv/bin/python predict_pigmentation.py /path/to/image.jpg
```

The output includes a named pigmentation score and keeps `dark spots` distinct.

## Dataset and model limits

Folder names provide single image-level category labels. The dataset has no
normal class, no independently verified multi-label condition-presence
annotations, no patient IDs, and no pixel-level masks. Some source images are
facial portraits, others are close-up skin crops or mixed clinical imagery.
The `pigmentation` and `dark spots` classes are semantically overlapping and
near-identical cross-folder examples are excluded and reported rather than
silently relabeled. The extra `pigmentation/_classes.csv` contains
positive-only entries and is not used to create negatives or override folder
labels.

The model score ranks these dataset folders; it is not a calibrated medical
probability or diagnosis. Grad-CAM is an approximate class-attention
visualization, not a segmentation mask, lesion boundary, or proof of
localization. Without pixel annotations and suitably validated facial
localization, neither classifier scores nor Grad-CAM maps justify 3D heatmap
integration.
