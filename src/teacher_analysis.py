"""Validate and analyze saved teacher results without model dependencies."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

EXCLUDED_VAL_INDICES = (896, 956, 1485)
PROBABILITY_COLUMNS = [f"p_{i}" for i in range(8)]
LOGIT_COLUMNS = [f"logit_{i}" for i in range(8)]


def validation_indices():
    return [i for i in range(1712) if i not in EXCLUDED_VAL_INDICES]


def filtered_validation(dataset):
    from torch.utils.data import Subset

    if dataset.split != "val" or len(dataset) != 1712:
        raise ValueError("Expected the original BloodMNIST validation split")
    return Subset(dataset, validation_indices())


def probability_metrics(labels, probabilities):
    labels = np.asarray(labels).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64)
    if p.shape != (len(labels), 8) or set(np.unique(labels)) != set(range(8)):
        raise ValueError("Expected eight classes and one probability vector per label")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0):
        raise ValueError("Invalid probabilities")
    p = p / p.sum(axis=1, keepdims=True)
    predicted = p.argmax(axis=1)
    confidence = p.max(axis=1)
    # Equal-width bins (lower, upper], as in the development analysis.
    bins = np.clip(np.ceil(15 * confidence).astype(int) - 1, 0, 14)
    bin_gaps = np.bincount(bins, weights=(predicted == labels) - confidence, minlength=15)
    true_probability = p[np.arange(len(labels)), labels]
    return {
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "nll": float(-np.log(true_probability.clip(min=np.finfo(float).tiny)).mean()),
        "brier": float(np.square(p - np.eye(8)[labels]).sum(axis=1).mean()),
        "ece": float(np.abs(bin_gaps).sum() / len(labels)),
    }


def selected_teacher_seed(project_root):
    config = json.loads((project_root / "configs" / "teachers.json").read_text(encoding="utf-8"))
    return config["primary_teacher_seed"]


def find_project_root(start: Path) -> Path:
    start = Path(start).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "results" / "teacher_reference.json").is_file():
            return candidate
    raise FileNotFoundError("Open the notebook from the project root or notebooks directory; saved results/teacher_reference.json is required.")


def load_teacher_analysis(results_dir: Path) -> dict:
    results_dir = Path(results_dir)
    report_path = results_dir / "teacher_reference.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing saved report: {report_path}. Pull the results from Git; analysis never downloads data or weights.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    class_map = report["data"]["class_names"]
    if set(class_map) != {str(i) for i in range(8)} or len(set(class_map.values())) != 8:
        raise ValueError("Expected eight distinct class names keyed by labels 0 through 7")
    seeds = [teacher["seed"] for teacher in report["teachers"]]
    if len(set(seeds)) != len(seeds) or report["primary_teacher_seed"] not in seeds:
        raise ValueError("Teacher seeds must be unique and contain the fixed primary teacher")
    selected = selected_teacher_seed(results_dir.parent)
    if selected not in seeds:
        raise ValueError("The configured teacher is missing from the reference predictions")
    bundle = {"report": report, "selected_seed": selected, "class_names": [class_map[str(i)] for i in range(8)], "predictions": {}, "metrics": {}}
    for teacher in report["teachers"]:
        seed = teacher["seed"]
        for split in ("val", "test"):
            path = results_dir / f"teacher_{seed}_{split}_predictions.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing saved predictions: {path}. Analysis does not run inference.")
            frame = pd.read_csv(path)
            columns = ["index", "label", "prediction"] + [f"p_{i}" for i in range(8)]
            if list(frame.columns) != columns or frame.empty:
                raise ValueError(f"Unexpected columns or empty predictions: {path.name}")
            if not np.array_equal(frame["index"].to_numpy(), np.arange(len(frame))):
                raise ValueError(f"Prediction index must be unique and ordered: {path.name}")
            labels = frame[["label", "prediction"]].to_numpy(dtype=float)
            if not np.isfinite(labels).all() or (labels != np.floor(labels)).any() or (labels < 0).any() or (labels > 7).any():
                raise ValueError(f"Invalid class labels: {path.name}")
            truth, predicted = labels.astype(int).T
            if set(np.unique(truth)) != set(range(8)):
                raise ValueError(f"Missing ground-truth class: {path.name}")
            probabilities = frame[[f"p_{i}" for i in range(8)]].to_numpy(dtype=float)
            if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0):
                raise ValueError(f"Invalid probabilities: {path.name}")
            if not np.array_equal(predicted, probabilities.argmax(axis=1)):
                raise ValueError(f"Prediction disagrees with probabilities: {path.name}")
            matrix = confusion_matrix(truth, predicted, labels=np.arange(8))
            computed = {"accuracy": float(accuracy_score(truth, predicted)), "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)), "n_samples": len(frame), "confusion_matrix": matrix, "recall_per_class": matrix.diagonal() / matrix.sum(axis=1)}
            saved = teacher["splits"][split]
            for metric in ("accuracy", "balanced_accuracy", "n_samples"):
                if not np.isclose(computed[metric], saved[metric], atol=1e-12, rtol=0):
                    raise ValueError(f"Saved {metric} disagrees with CSV: {path.name}")
            if not np.array_equal(matrix, saved["confusion_matrix"]) or not np.allclose(computed["recall_per_class"], saved["recall_per_class"], atol=1e-12, rtol=0):
                raise ValueError(f"Saved per-class metrics disagree with CSV: {path.name}")
            bundle["predictions"][(seed, split)] = frame
            bundle["metrics"][(seed, split)] = computed
    return bundle


def teacher_table(bundle: dict) -> pd.DataFrame:
    rows = []
    primary_seed = bundle["selected_seed"]
    for teacher in bundle["report"]["teachers"]:
        seed = teacher["seed"]
        val, test = (bundle["metrics"][(seed, split)] for split in ("val", "test"))
        source = teacher["source_test_balanced_accuracy"]
        rows.append({"Seed": str(seed), "Role": "Fixed KD teacher" if seed == primary_seed else "Reference only", "Validation accuracy (%)": 100 * val["accuracy"], "Validation balanced accuracy (%)": 100 * val["balanced_accuracy"], "Test accuracy (%)": 100 * test["accuracy"], "Test balanced accuracy (%)": 100 * test["balanced_accuracy"], "Source test balanced accuracy (%)": 100 * source, "Source difference (pp)": 100 * (test["balanced_accuracy"] - source)})
    return pd.DataFrame(rows)


def filtered_teacher_table(bundle, results_dir):
    indices = validation_indices()
    seed = bundle["selected_seed"]
    folder = results_dir / "filtered_validation"
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if report["teacher_seed"] != seed or report["n_samples"] != len(indices):
        raise ValueError("Filtered evaluation does not match the configured teacher or split")
    fresh = pd.read_csv(folder / f"teacher_{seed}.csv")
    np.testing.assert_array_equal(fresh["index"], indices)
    logits = fresh[LOGIT_COLUMNS].to_numpy()
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    np.testing.assert_allclose(exp / exp.sum(axis=1, keepdims=True), fresh[PROBABILITY_COLUMNS], atol=1e-12)
    np.testing.assert_array_equal(fresh["prediction"], logits.argmax(1))

    rows = []
    for teacher in bundle["report"]["teachers"]:
        current = teacher["seed"]
        archived = bundle["predictions"][(current, "val")].set_index("index").loc[indices]
        np.testing.assert_array_equal(archived["label"], fresh["label"])
        frame = archived
        if current == seed:
            np.testing.assert_array_equal(archived["prediction"], fresh["prediction"])
            np.testing.assert_allclose(archived[PROBABILITY_COLUMNS], fresh[PROBABILITY_COLUMNS], atol=1e-4)
            frame = fresh
        metrics = probability_metrics(frame["label"], frame[PROBABILITY_COLUMNS])
        if current == seed:
            for key, value in metrics.items():
                np.testing.assert_allclose(value, report["metrics"][f"teacher_{seed}"][key], atol=1e-12)
        rows.append({"Seed": str(current), "Balanced Accuracy (%)": 100 * metrics["balanced_accuracy"],
                     "NLL": metrics["nll"], "Brier": metrics["brier"], "ECE (%)": 100 * metrics["ece"]})
    return pd.DataFrame(rows)


def per_class_table(bundle: dict, seed: int, split: str) -> pd.DataFrame:
    matrix = bundle["metrics"][(seed, split)]["confusion_matrix"]
    support = matrix.sum(axis=1)
    return pd.DataFrame({"Label": np.arange(8), "Class": bundle["class_names"], "Support": support, "Correct": matrix.diagonal(), "Errors": support - matrix.diagonal(), "Recall (%)": 100 * matrix.diagonal() / support})
