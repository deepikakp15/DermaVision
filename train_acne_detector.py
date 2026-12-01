"""Fine-tune YOLO11n on a validated one-class acne dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from prepare_acne_dataset import validate_dataset_yaml


def _training_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _class_names(model: object) -> dict[int, str]:
    names = getattr(model, "names", None)
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict):
        raise RuntimeError("The trained checkpoint does not expose class names.")
    try:
        return {int(class_id): str(name) for class_id, name in names.items()}
    except (TypeError, ValueError) as exc:
        raise RuntimeError("The trained checkpoint has invalid class names.") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="acne_dataset.yaml from prepare_acne_dataset.py.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr0", type=float, default=None, help="Initial learning rate override.")
    parser.add_argument("--device", default="auto", help="auto, mps, or cpu.")
    parser.add_argument("--project", type=Path, default=Path("runs/acne"))
    parser.add_argument("--name", default="yolo11n-acne04")
    parser.add_argument("--weights", default="yolo11n.pt", help="Training initialization only; never used for detector inference.")
    parser.add_argument("--plots", action="store_true", help="Save metric curves, confusion matrices, and prediction plots.")
    parser.add_argument(
        "--skip-test-eval",
        action="store_true",
        help="Skip held-out test evaluation, for smoke runs before training decisions are complete.",
    )
    args = parser.parse_args()
    args.project = args.project.expanduser().resolve()

    if not args.data.is_file():
        parser.error(f"Dataset configuration does not exist: {args.data}")
    if args.epochs < 1 or args.imgsz < 64 or args.batch < 1:
        parser.error("epochs, image size, and batch size must be positive (imgsz at least 64).")

    try:
        counts = validate_dataset_yaml(args.data, preview_count=0, write_previews=False)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(f"Dataset validation failed: {exc}")
    if "test" in counts:
        print(
            "Validated disjoint dataset: "
            f"train={counts['train']['images']}, "
            f"val={counts['val']['images']}, "
            f"held-out test={counts['test']['images']}."
        )
    else:
        print(
            "Validated dataset: "
            f"train={counts['train']['images']}, val={counts['val']['images']}; "
            "no held-out test split is configured."
        )

    try:
        import yaml
        from ultralytics import YOLO
    except ImportError as exc:
        print(
            "Install the optional detector dependencies first: "
            "python -m pip install -r requirements-acne.txt",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc

    dataset_config = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    if not isinstance(dataset_config, dict):
        parser.error("Dataset YAML must contain a mapping.")
    model = YOLO(args.weights)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        **({"lr0": args.lr0} if args.lr0 is not None else {}),
        optimizer="AdamW" if args.lr0 is not None else "auto",
        workers=0,
        cache=False,
        device=_training_device(args.device),
        project=str(args.project),
        name=args.name,
        pretrained=True,
        plots=args.plots,
    )

    trainer = getattr(model, "trainer", None)
    save_dir = getattr(trainer, "save_dir", None)
    if save_dir is None:
        raise RuntimeError("YOLO training finished without reporting its output directory.")
    best_checkpoint = Path(save_dir) / "weights" / "best.pt"
    if not best_checkpoint.is_file():
        raise RuntimeError(f"YOLO training did not produce the expected checkpoint: {best_checkpoint}")

    best_model = YOLO(str(best_checkpoint))
    expected_names = {0: "acne_lesion"}
    if _class_names(best_model) != expected_names:
        raise RuntimeError(
            "The trained checkpoint class mapping is incompatible with the detector loader; "
            "expected exactly {0: 'acne_lesion'}."
        )

    validation_results = best_model.val(
        data=str(args.data.resolve()),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,
        device=_training_device(args.device),
        plots=args.plots,
        project=str(args.project),
        name=f"{args.name}-validation",
    )
    validation_metrics = getattr(validation_results, "results_dict", None)
    if isinstance(validation_metrics, dict):
        validation_metrics_path = Path(save_dir) / "validation_metrics.json"
        validation_metrics_path.write_text(
            json.dumps(
                {key: float(value) for key, value in validation_metrics.items()},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print("Validation metrics:")
        for metric_name, value in validation_metrics.items():
            print(f"  {metric_name}: {value}")

    if "test" in counts and not args.skip_test_eval:
        test_results = best_model.val(
            data=str(args.data.resolve()),
            split="test",
            imgsz=args.imgsz,
            batch=args.batch,
            workers=0,
            device=_training_device(args.device),
            plots=args.plots,
            project=str(args.project),
            name=f"{args.name}-held-out-test",
        )
        metrics = getattr(test_results, "results_dict", None)
        if isinstance(metrics, dict):
            print("Held-out test metrics:")
            for metric_name, value in metrics.items():
                print(f"  {metric_name}: {value}")
            (Path(save_dir) / "held_out_test_metrics.json").write_text(
                json.dumps(
                    {key: float(value) for key, value in metrics.items()},
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
        elif "test" in counts:
            print("Held-out test evaluation skipped as requested.")
        else:
            print("Held-out test evaluation completed.")
    else:
        print("No held-out test split was configured; test evaluation was not run.")

    dataset_root = Path(dataset_config.get("path", args.data.parent))
    if not dataset_root.is_absolute():
        dataset_root = (args.data.parent / dataset_root).resolve()
    validation_dir = Path(dataset_config["val"])
    if not validation_dir.is_absolute():
        validation_dir = dataset_root / validation_dir
    validation_images = sorted(
        path
        for path in validation_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    )[:16]
    if validation_images:
        best_model.predict(
            source=[str(path) for path in validation_images],
            imgsz=args.imgsz,
            conf=0.25,
            batch=args.batch,
            workers=0,
            device=_training_device(args.device),
            save=True,
            project=str(save_dir),
            name="validation-predictions",
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        print(f"Validation prediction examples: {Path(save_dir) / 'validation-predictions'}")
    else:
        print("No validation images were found for saved prediction examples.")

    print("Training finished. Review validation and held-out test results before enabling inference.")
    print(f"Best checkpoint: {best_checkpoint.resolve()}")
    print(f"Example: export ACNE_MODEL_PATH='{best_checkpoint.resolve()}'")


if __name__ == "__main__":
    main()
