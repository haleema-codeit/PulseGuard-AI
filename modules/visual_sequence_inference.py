"""Inference adapter for the verified five-fold visual research model."""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


BINARY_THRESHOLD = 0.2653291329741478
FRAMES_PER_WINDOW = 4
FOLD_COUNT = 5


def _binary_label(score: float, threshold: float) -> str:
    return "FAKE" if score >= threshold else "REAL"


def select_training_sequence(
    crops: list[tuple[int, float, np.ndarray]],
) -> list[tuple[int, float, np.ndarray]]:
    """Match the training dataset's selection and short-sequence padding."""
    if not crops:
        return []
    if len(crops) < FRAMES_PER_WINDOW:
        return crops + [crops[-1]] * (FRAMES_PER_WINDOW - len(crops))
    indices = np.linspace(0, len(crops) - 1, FRAMES_PER_WINDOW).round().astype(int)
    return [crops[index] for index in indices]


def build_frame_assessments(
    records: list[dict[str, Any]],
    windows: list[dict[str, Any]],
    decision_threshold: float = BINARY_THRESHOLD,
) -> list[dict[str, Any]]:
    """Map available temporal-window scores to the decoded frames they cover."""
    available_windows = [
        window
        for window in windows
        if window.get("status") == "available"
    ]
    assessments = []

    for record in records:
        timestamp = float(record["timestamp_sec"])
        frame_index = int(record["frame_index"])
        if not record.get("face_detected", False):
            assessments.append({
                "frame_index": frame_index,
                "timestamp_sec": timestamp,
                "available": False,
                "label": "INCONCLUSIVE",
                "fake_score": None,
                "supporting_windows": [],
                "reason": "No face was tracked in this frame.",
            })
            continue

        support = [
            window
            for window in available_windows
            if window["start_sec"] <= timestamp < window["end_sec"]
        ]
        if not support:
            assessments.append({
                "frame_index": frame_index,
                "timestamp_sec": timestamp,
                "available": False,
                "label": "INCONCLUSIVE",
                "fake_score": None,
                "supporting_windows": [],
                "reason": "No valid visual-model window covers this frame.",
            })
            continue

        score = float(np.mean([window["mean_fake_score"] for window in support]))
        fold_count = min(
            (len(window.get("fold_scores", [])) for window in support),
            default=0,
        )
        frame_fold_std = (
            float(np.std([
                np.mean([
                    window["fold_scores"][fold_index]
                    for window in support
                ])
                for fold_index in range(fold_count)
            ]))
            if fold_count > 1
            else 0.0
        )
        label = _binary_label(score, decision_threshold)
        assessments.append({
            "frame_index": frame_index,
            "timestamp_sec": timestamp,
            "available": True,
            "label": label,
            "fake_score": round(score, 6),
            "fold_score_std": round(frame_fold_std, 6),
            "supporting_windows": [int(window["window"]) for window in support],
            "reason": (
                "Binary label follows the checkpoint threshold despite substantial "
                "fold disagreement; interpret it cautiously."
                if frame_fold_std > 0.15
                else
                "Binary label is derived from overlapping temporal window(s), "
                "not an independent single-frame classifier."
            ),
        })

    return assessments


def _merge_fake_intervals(
    windows: list[dict[str, Any]],
    decision_threshold: float,
) -> list[dict[str, Any]]:
    suspicious = [
        window
        for window in windows
        if window.get("status") == "available"
        and window.get("mean_fake_score", 0.0) >= decision_threshold
    ]
    intervals: list[dict[str, Any]] = []
    for window in suspicious:
        if intervals and window["start_sec"] <= intervals[-1]["end_sec"] + 0.001:
            current = intervals[-1]
            current["end_sec"] = max(current["end_sec"], window["end_sec"])
            current["window_count"] += 1
            current["window_scores"].append(window["mean_fake_score"])
            current["mean_fake_score"] = round(
                float(np.mean(current["window_scores"])), 6
            )
        else:
            intervals.append({
                "start_sec": window["start_sec"],
                "end_sec": window["end_sec"],
                "window_count": 1,
                "window_scores": [window["mean_fake_score"]],
                "mean_fake_score": window["mean_fake_score"],
            })

    for interval in intervals:
        interval["duration_sec"] = round(
            interval["end_sec"] - interval["start_sec"], 3
        )
        del interval["window_scores"]
    return intervals


def summarize_temporal_evidence(
    windows: list[dict[str, Any]],
    decision_threshold: float = BINARY_THRESHOLD,
) -> dict[str, Any]:
    """Aggregate only available model-window scores; maxima are descriptive."""
    available = sorted(
        (window for window in windows if window.get("status") == "available"),
        key=lambda window: int(window["window"]),
    )
    if not available:
        return {
            "window_count": 0,
            "mean_fake_score": None,
            "median_fake_score": None,
            "std_fake_score": None,
            "max_fake_score": None,
            "suspicious_window_count": 0,
            "suspicious_window_percentage": 0.0,
            "window_label_distribution": {"REAL": 0, "FAKE": 0},
            "window_label_consistency": None,
            "consecutive_suspicious_windows": [],
            "max_consecutive_suspicious_windows": 0,
        }

    scores = np.asarray(
        [float(window["mean_fake_score"]) for window in available],
        dtype=np.float64,
    )
    labels = [
        _binary_label(float(score), decision_threshold)
        for score in scores
    ]
    distribution = {
        "REAL": labels.count("REAL"),
        "FAKE": labels.count("FAKE"),
    }
    suspicious = [
        window
        for window in available
        if float(window["mean_fake_score"]) >= decision_threshold
    ]

    runs: list[list[dict[str, Any]]] = []
    current_run: list[dict[str, Any]] = []
    for window in suspicious:
        if current_run:
            previous = current_run[-1]
            is_consecutive = (
                int(window["window"]) == int(previous["window"]) + 1
                and float(window["start_sec"]) <= float(previous["end_sec"]) + 0.001
            )
            if not is_consecutive:
                runs.append(current_run)
                current_run = []
        current_run.append(window)
    if current_run:
        runs.append(current_run)

    consecutive = [
        {
            "start_sec": float(run[0]["start_sec"]),
            "end_sec": float(run[-1]["end_sec"]),
            "window_count": len(run),
            "mean_fake_score": round(
                float(np.mean([window["mean_fake_score"] for window in run])),
                6,
            ),
        }
        for run in runs
    ]
    count = len(available)
    return {
        "window_count": count,
        "mean_fake_score": round(float(np.mean(scores)), 6),
        "median_fake_score": round(float(np.median(scores)), 6),
        "std_fake_score": round(float(np.std(scores)), 6),
        "max_fake_score": round(float(np.max(scores)), 6),
        "suspicious_window_count": len(suspicious),
        "suspicious_window_percentage": round(
            100.0 * len(suspicious) / count, 2
        ),
        "window_label_distribution": distribution,
        "window_label_consistency": round(
            100.0 * max(distribution.values()) / count, 2
        ),
        "consecutive_suspicious_windows": consecutive,
        "max_consecutive_suspicious_windows": max(
            (run["window_count"] for run in consecutive),
            default=0,
        ),
    }


def _resolve_video_verdict(
    mean_fake_score: float,
    temporal_evidence: dict[str, Any],
    decision_warnings: list[str],
    decision_threshold: float,
) -> tuple[str, str]:
    if mean_fake_score >= decision_threshold:
        return (
            "FAKE",
            f"The mean sequence score {mean_fake_score:.3f} meets the existing "
            f"validation-selected {decision_threshold:.3f} threshold.",
        )
    if temporal_evidence["max_consecutive_suspicious_windows"] >= 2:
        return (
            "FAKE",
            "At least two consecutive available windows cross the existing "
            "fake threshold, so repeated temporal evidence supports FAKE.",
        )
    warning_note = (
        " Reliability warnings are shown separately and do not change the "
        "binary threshold decision."
        if decision_warnings
        else ""
    )
    return (
        "REAL",
        f"The mean sequence score {mean_fake_score:.3f} is below the existing "
        f"validation-selected {decision_threshold:.3f} threshold, and no "
        "repeated suspicious-window pattern is present." + warning_note,
    )


def _load_module(name: str, source: Path):
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load research module: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _load_runtime(research_root: str):
    import torch

    root = Path(research_root)
    engine_path = root / "engine.py"
    fold_dir = root / "experiments" / "visual_oof_5fold"
    checkpoint_paths = tuple(
        fold_dir / f"fold_{fold}" / "best_model.pt"
        for fold in range(1, FOLD_COUNT + 1)
    )
    if not engine_path.is_file():
        raise FileNotFoundError(f"Visual research engine not found: {engine_path}")
    missing = [str(path) for path in checkpoint_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required five-fold visual checkpoints are missing: " + ", ".join(missing)
        )

    engine = _load_module("_pulseguard_visual_research_engine", engine_path)
    device = engine.choose_device()
    models = []
    thresholds = []
    model_thresholds = []

    for checkpoint_path in checkpoint_paths:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        state = checkpoint.get("model_state_dict")
        if state is None:
            raise ValueError(f"Checkpoint has no model_state_dict: {checkpoint_path}")

        model = engine.FineTunedEfficientNetBiLSTM()
        model.load_state_dict(state, strict=True)
        model.to(device).eval()

        adaptive = checkpoint.get("adaptive_thresholds") or {}
        if "brightness" not in adaptive or "contrast" not in adaptive:
            raise ValueError(
                f"Checkpoint is missing its trained preprocessing thresholds: {checkpoint_path}"
            )
        thresholds.append({
            "brightness": float(adaptive["brightness"]),
            "contrast": float(adaptive["contrast"]),
        })
        if "threshold" not in checkpoint:
            raise ValueError(
                f"Checkpoint is missing its trained binary threshold: {checkpoint_path}"
            )
        model_thresholds.append(float(checkpoint["threshold"]))
        models.append(model)

    if len(set(model_thresholds)) != 1:
        raise ValueError("The five checkpoints do not share one binary threshold.")
    return (
        torch,
        engine,
        tuple(models),
        tuple(thresholds),
        device,
        checkpoint_paths,
        model_thresholds[0],
    )


def _unavailable(reason: str) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "reason": reason,
        "verdict": "UNAVAILABLE",
        "mean_fake_score": None,
        "temporal_windows": [],
        "frame_assessments": [],
        "suspicious_intervals": [],
        "calibration": (
            "The research model emits uncalibrated fake scores; no calibrated "
            "probability is claimed."
        ),
    }


def analyze_visual_video(
    video_path: str | Path,
    progress=None,
    research_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run the five-fold model on a training-compatible full-video sequence."""
    root = Path(research_root or (Path.home() / "PulseGuard-Multimodal-Research"))
    engine_path = root / "engine.py"
    fold_dir = root / "experiments" / "visual_oof_5fold"
    if not engine_path.is_file():
        return _unavailable(f"Visual research engine not found: {engine_path}")

    checkpoint_paths = [
        fold_dir / f"fold_{fold}" / "best_model.pt"
        for fold in range(1, FOLD_COUNT + 1)
    ]
    missing = [str(path) for path in checkpoint_paths if not path.is_file()]
    if missing:
        return _unavailable(
            "Required five-fold visual checkpoints are missing: " + ", ".join(missing)
        )

    try:
        (
            torch,
            engine,
            models,
            thresholds,
            device,
            checkpoint_paths,
            checkpoint_threshold,
        ) = (
            _load_runtime(str(root.resolve()))
        )
    except ModuleNotFoundError as exc:
        return _unavailable(
            f"Visual inference dependency is missing: {exc.name}. "
            "Install the project's requirements in the active Python environment."
        )

    decision_threshold = BINARY_THRESHOLD
    crops, summary = engine.scan_training_compatible_video(Path(video_path))
    if not crops:
        result = _unavailable(
            "No face crops were detected at the training-compatible video "
            "sampling points."
        )
        result["quality"] = summary
        return result

    crops = sorted(crops, key=lambda item: item[1])
    selected = select_training_sequence(crops)
    duration = float(summary["duration_sec"] or selected[-1][1])
    window_inputs = [{
        "window": 0,
        "start_sec": 0.0,
        "end_sec": duration,
        "accepted_crops": len(crops),
        "selected": selected,
    }]
    window_predictions = []

    scores_by_window = [[] for _ in window_inputs]
    for model, threshold in zip(models, thresholds):
        tensors = []
        for window in window_inputs:
            tensors.append(torch.stack([
                engine.tensor_from_rgb(
                    engine.quality_normalize(
                        crop[2].copy(),
                        threshold["brightness"],
                        threshold["contrast"],
                    )
                )
                for crop in window["selected"]
            ]))

        model_scores = []
        with torch.inference_mode():
            for offset in range(0, len(tensors), 8):
                batch = torch.stack(tensors[offset:offset + 8]).to(device)
                logits = model(batch)
                model_scores.extend(
                    torch.sigmoid(logits).detach().cpu().numpy().astype(float).tolist()
                )

        for index, score in enumerate(model_scores):
            scores_by_window[index].append(float(score))

    for window, fold_scores in zip(window_inputs, scores_by_window):
        score = float(np.mean(fold_scores))
        window_predictions.append({
            "window": window["window"],
            "start_sec": window["start_sec"],
            "end_sec": window["end_sec"],
            "status": "available",
            "accepted_crops": window["accepted_crops"],
            "mean_fake_score": round(score, 6),
            "mean_real_score": round(1.0 - score, 6),
            "label": _binary_label(score, decision_threshold),
            "fold_scores": [round(value, 6) for value in fold_scores],
            "fold_score_std": round(float(np.std(fold_scores)), 6),
            "sampled_frame_indices": [int(crop[0]) for crop in window["selected"]],
            "sampled_timestamps_sec": [
                round(float(crop[1]), 4) for crop in window["selected"]
            ],
        })
    window_predictions.sort(key=lambda item: item["window"])

    available = [
        item for item in window_predictions
        if item["status"] == "available"
    ]
    scores = np.asarray(
        [item["mean_fake_score"] for item in available],
        dtype=np.float64,
    )
    fold_means = np.mean(
        np.asarray([item["fold_scores"] for item in available], dtype=np.float64),
        axis=0,
    )
    fold_std = float(np.std(fold_means))
    frame_assessments = []

    face_ratio = float(summary["face_detection_ratio"])
    duration = float(summary["duration_sec"] or 0.0)
    decision_warnings = []
    if face_ratio < 0.50:
        decision_warnings.append(
            "The classifier's training-sampled frames contain faces in fewer "
            "than half of the sampled positions."
        )
    if duration < 2.0:
        decision_warnings.append(
            "The video is shorter than the research pipeline's 2-second guidance."
        )
    if len(crops) < min(FRAMES_PER_WINDOW, len(summary["sampled_frame_indices"])):
        decision_warnings.append(
            f"Only {len(crops)} of {len(summary['sampled_frame_indices'])} "
            "training-sampled frames had face crops; the last available crop "
            "is repeated to preserve the model's fixed four-frame input."
        )
    if fold_std > 0.15:
        decision_warnings.append(
            f"The five folds disagree substantially (standard deviation {fold_std:.3f})."
        )
    score = float(np.mean(scores))
    temporal_evidence = summarize_temporal_evidence(
        window_predictions,
        decision_threshold,
    )
    verdict, reason = _resolve_video_verdict(
        score,
        temporal_evidence,
        decision_warnings,
        decision_threshold,
    )
    fold_model_label = _binary_label(score, decision_threshold)
    fold_labels = [
        _binary_label(float(value), decision_threshold)
        for value in available[0]["fold_scores"]
    ]
    fold_agreement = sum(
        label == fold_model_label for label in fold_labels
    ) / len(fold_labels)

    fold_dir = root / "experiments" / "visual_oof_5fold"
    oof_metrics_path = fold_dir / "oof_train_metrics.json"
    validation_metrics_path = fold_dir / "validation_ensemble_metrics.json"
    history = {}
    if oof_metrics_path.is_file():
        history["oof_train_metrics"] = json.loads(
            oof_metrics_path.read_text(encoding="utf-8")
        )
    if validation_metrics_path.is_file():
        history["validation_ensemble_metrics"] = json.loads(
            validation_metrics_path.read_text(encoding="utf-8")
        )

    return {
        "status": "available",
        "model": "Five-fold EfficientNet-B0 + BiLSTM",
        "device": str(device),
        "checkpoint_paths": [str(path) for path in checkpoint_paths],
        "quality": summary,
        "verdict": verdict,
        "verdict_reason": reason,
        "decision_warnings": decision_warnings,
        "mean_fake_score": round(score, 6),
        "median_fake_score": round(float(np.median(scores)), 6),
        "std_fake_score": round(float(np.std(scores)), 6),
        "min_fake_score": round(float(np.min(scores)), 6),
        "max_fake_score": round(float(np.max(scores)), 6),
        "fold_score_std": round(fold_std, 6),
        "fold_agreement": round(float(fold_agreement), 4),
        "mean_window_fold_std": round(
            float(np.mean([item["fold_score_std"] for item in available])), 6
        ),
        "suspicious_window_percentage": round(
            100.0 * sum(item["label"] == "FAKE" for item in available) / len(available),
            2,
        ),
        "real_leaning_window_percentage": round(
            100.0 * sum(item["label"] == "REAL" for item in available) / len(available),
            2,
        ),
        "inconclusive_window_percentage": round(
            100.0 * sum(item["label"] == "INCONCLUSIVE" for item in available) / len(available),
            2,
        ),
        "temporal_windows_available": len(available),
        "temporal_windows_unavailable": len(window_predictions) - len(available),
        "window_seconds": round(duration, 3),
        "window_stride_seconds": None,
        "frames_per_window": FRAMES_PER_WINDOW,
        "decision_thresholds": {
            "binary_threshold": decision_threshold,
            "checkpoint_threshold": checkpoint_threshold,
            "selection": "F1 and accuracy maximized on the 1,242-video validation ensemble.",
        },
        "calibration": (
            "Scores are uncalibrated model scores, not calibrated probabilities. "
            "The application threshold was selected on validation predictions; "
            "performance on arbitrary uploads is not guaranteed."
        ),
        "temporal_windows": window_predictions,
        "temporal_evidence": temporal_evidence,
        "suspicious_intervals": _merge_fake_intervals(
            window_predictions,
            decision_threshold,
        ),
        "frame_assessments": frame_assessments,
        "frame_assessment_note": (
            "This checkpoint produces sequence scores, not independent "
            "frame-level predictions."
        ),
        "historical_metrics": history,
        "notes": [
            "Classifier input matches training preprocessing: five uniformly sampled frames, the largest Haar face, a square 1.35x context crop, a 224x224 resize, and JPEG encoding/decoding.",
            "Four crops are selected from the training-compatible samples; the last crop is repeated when fewer than four faces are found, as in the training dataset.",
            "The UI separately analyzes every decodable frame for face tracking and quality.",
            "This model does not provide a frame-localized assessment; selected-frame verdicts are unavailable.",
            "Temporal localization of suspected manipulation is not supported by this checkpoint.",
        ],
    }
