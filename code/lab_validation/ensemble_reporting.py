"""Record detections and evaluate them; this module does not train models."""
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path


class EnsembleReport:
    names = ("swin", "convnextv2", "ensemble")

    def __init__(self, annotation_file, image_root, output_dir, classes):
        self.annotation_file = Path(annotation_file)
        self.image_root = Path(image_root).resolve()
        self.output_dir = Path(output_dir)
        self.classes = tuple(classes)
        self.data = json.loads(self.annotation_file.read_text())
        categories = sorted(self.data["categories"], key=lambda c: c["id"])
        if tuple(c["name"] for c in categories) != self.classes:
            raise ValueError("COCO category order differs from the received CLASSES.")
        self.category_ids = [c["id"] for c in categories]
        images = self.data["images"]
        if not images or len({im["id"] for im in images}) != len(images):
            raise ValueError("The evaluation images are empty or have duplicate IDs.")
        self.images = {}
        basenames = set()
        for im in images:
            p = (self.image_root / im["file_name"]).resolve()
            if not p.is_file():
                raise FileNotFoundError(str(p))
            if str(p) in self.images or p.name in basenames:
                raise ValueError("Duplicate evaluation image path or basename.")
            self.images[str(p)] = im
            basenames.add(p.name)
        heatmap_names = {Path(n).stem + "_EigenCAM" + Path(n).suffix for n in basenames}
        if basenames & heatmap_names:
            raise ValueError("Prediction and heatmap filenames would collide.")
        self.image_paths = list(self.images)
        self.streams = {}
        for name in self.names:
            self.streams[name] = (self.output_dir / (name + "_predictions.jsonl")).open("x")
        self.coverage = (self.output_dir / "processed_images.jsonl").open("x")
        self.seen_individual = set()
        self.seen_fused = set()
        self.counts = {name: 0 for name in self.names}
        versions = {}
        for name in ("torch", "torchvision", "mmcv", "mmengine", "mmdet",
                     "mmpretrain", "numpy", "pycocotools", "ensemble-boxes",
                     "numba", "llvmlite"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        self._save("evaluation_settings.json", {
            "annotation_file": str(self.annotation_file),
            "annotation_sha256": hashlib.sha256(self.annotation_file.read_bytes()).hexdigest(),
            "image_root": str(self.image_root), "image_count": len(images),
            "classes": self.classes, "category_ids_in_label_order": self.category_ids,
            "split": "validation; also used for checkpoint selection during training",
            "wbf_input_order": ["convnextv2", "swin"], "wbf_weights": [2, 1],
            "input_confidence_threshold": 0.05, "wbf_iou_threshold": 0.5,
            "wbf_skip_box_threshold": 0.0001,
            "coco_max_detections": [1, 10, 100],
            "protocols": ["AP50:95 (standard COCO)", "AP50:90 (separate additional summary)"],
            "versions": versions,
            "heatmap": "Received EigenCAM function; Swin final-backbone activation only",
        })
        print("Evaluation covers all {} images referenced by the validation JSON.".format(len(images)), flush=True)

    def _save(self, name, value):
        (self.output_dir / name).write_text(json.dumps(value, indent=2, allow_nan=False))

    def check_models(self, conv_model, swin_model):
        for name, model in (("convnextv2", conv_model), ("swin", swin_model)):
            classes = tuple(model.dataset_meta.get("classes", ()))
            if classes != self.classes:
                raise ValueError(name + " checkpoint class order does not match annotations.")

    def _image(self, path):
        return self.images[str(Path(path).resolve())]

    def _write(self, name, image_id, boxes, scores, labels):
        if not (len(boxes) == len(scores) == len(labels)):
            raise ValueError("Mismatched boxes, scores and labels.")
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = map(float, box)
            score = float(score)
            label_value = float(label)
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2, score, label_value)):
                raise ValueError("Non-finite prediction.")
            label_id = int(label_value)
            if label_id != label_value or not 0 <= label_id < len(self.classes):
                raise ValueError("Prediction label is outside the COCO category mapping.")
            if x2 < x1 or y2 < y1 or not 0 <= score <= 1:
                raise ValueError("Invalid box geometry or score.")
            record = {"image_id": image_id, "category_id": self.category_ids[label_id],
                      "bbox": [x1, y1, x2-x1, y2-y1], "score": score}
            self.streams[name].write(json.dumps(record, allow_nan=False) + "\n")
            self.counts[name] += 1

    def record_individual(self, path, width, height, conv, swin):
        im = self._image(path)
        if im["id"] in self.seen_individual:
            raise ValueError("Image processed twice.")
        if (im["width"], im["height"]) != (width, height):
            raise ValueError("Actual image dimensions differ from COCO metadata: " + str(path))
        for name, result in (("convnextv2", conv), ("swin", swin)):
            self._write(name, im["id"], result["bboxes"], result["scores"], result["labels"])
        self.seen_individual.add(im["id"])

    def record_ensemble(self, path, boxes, scores, labels):
        im = self._image(path)
        if im["id"] not in self.seen_individual or im["id"] in self.seen_fused:
            raise ValueError("Invalid ensemble image coverage.")
        self._write("ensemble", im["id"], boxes, scores, labels)
        self.seen_fused.add(im["id"])
        self.coverage.write(json.dumps({"image_id": im["id"], "file_name": im["file_name"]}) + "\n")
        if len(self.seen_fused) % 50 == 0:
            self.coverage.flush()
            for stream in self.streams.values():
                stream.flush()

    def _json_array(self, name):
        source = self.output_dir / (name + "_predictions.jsonl")
        target = self.output_dir / (name + "_predictions.coco.json")
        with source.open() as inp, target.open("x") as out:
            out.write("[")
            first = True
            for line in inp:
                if not first:
                    out.write(",\n")
                out.write(line.strip())
                first = False
            out.write("]\n")
        return target

    def _evaluate(self, gt, name, prediction_file):
        import numpy as np
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        print("\nEvaluating " + name + " on the complete validation set...", flush=True)
        if self.counts[name]:
            dt = gt.loadRes(str(prediction_file))
        else:
            dt = COCO()
            dt.dataset = {"images": self.data["images"], "categories": self.data["categories"],
                          "annotations": []}
            dt.createIndex()
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = sorted(self.seen_fused)
        ev.params.catIds = self.category_ids
        ev.params.iouThrs = np.linspace(0.50, 0.95, 10)
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        precision = ev.eval["precision"]

        def mean_valid(values):
            values = values[values > -1]
            return float(values.mean()) if values.size else None

        common = {"AP50": float(ev.stats[1]), "AP75": float(ev.stats[2])}
        protocols = {}
        for protocol, stop in (("AP50:95", 10), ("AP50:90", 9)):
            a = precision[:stop, :, :, :, -1]
            protocols[protocol] = {"mAP": mean_valid(a[:, :, :, 0]),
                                   "AP_small": mean_valid(a[:, :, :, 1]),
                                   "AP_medium": mean_valid(a[:, :, :, 2]),
                                   "AP_large": mean_valid(a[:, :, :, 3])}
        classwise = {}
        for k, class_name in enumerate(self.classes):
            classwise[class_name] = {
                "AP50": mean_valid(precision[0, :, k, 0, -1]),
                "AP50:95": mean_valid(precision[:, :, k, 0, -1]),
                "AP50:90": mean_valid(precision[:9, :, k, 0, -1]),
            }
        return {"prediction_count": self.counts[name], "common": common,
                "protocols": protocols, "classwise": classwise}

    def finish(self):
        expected = {im["id"] for im in self.data["images"]}
        if self.seen_individual != expected or self.seen_fused != expected:
            raise ValueError("Incomplete image coverage; final metrics will not be written.")
        for stream in self.streams.values():
            stream.close()
        self.coverage.close()
        image_dir = self.output_dir / "images"
        missing = [Path(p).name for p in self.image_paths if not (image_dir / Path(p).name).is_file()]
        if missing:
            raise RuntimeError("Some prediction images were not saved: " + repr(missing[:3]))
        from pycocotools.coco import COCO
        gt = COCO(str(self.annotation_file))
        gt.dataset.setdefault("info", {})
        results = {}
        for name in self.names:
            prediction_file = self._json_array(name)
            results[name] = self._evaluate(gt, name, prediction_file)
            self._save("metrics_partial.json", results)
        self._save("metrics.json", {"status": "complete", "image_count": len(expected),
                                    "score_units": "fractions; multiply by 100 for percent",
                                    "results": results})
        with (self.output_dir / "comparison.csv").open("x", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["model", "AP50_percent", "AP75_percent", "mAP_50_95_percent",
                             "AP_small_50_95_percent", "AP_medium_50_95_percent", "AP_large_50_95_percent",
                             "mAP_50_90_percent", "AP_small_50_90_percent", "AP_medium_50_90_percent", "AP_large_50_90_percent"])
            for name, scores in results.items():
                values = list(scores["common"].values())
                values += list(scores["protocols"]["AP50:95"].values())
                values += list(scores["protocols"]["AP50:90"].values())
                writer.writerow([name] + ["" if x is None else "{:.4f}".format(100*x) for x in values])
        print("\nComplete evaluation saved: " + str(self.output_dir / "comparison.csv"), flush=True)
