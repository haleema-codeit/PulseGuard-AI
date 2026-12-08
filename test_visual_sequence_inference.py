import cv2
import numpy as np

from modules.forensic_stamp import overlay_authenticity_stamp
from modules.visual_sequence_inference import (
    build_frame_assessments,
    summarize_temporal_evidence,
    select_training_sequence,
    _resolve_video_verdict,
)


def test_full_video_sequence_samples_evenly_across_all_crops():
    crops = [
        (index, float(index), np.zeros((2, 2, 3), dtype=np.uint8))
        for index in range(10)
    ]

    selected = select_training_sequence(crops)

    assert [crop[0] for crop in selected] == [0, 3, 6, 9]


def test_training_sequence_repeats_last_crop_when_fewer_than_four_are_available():
    crops = [
        (index, float(index), np.zeros((2, 2, 3), dtype=np.uint8))
        for index in range(2)
    ]

    selected = select_training_sequence(crops)

    assert [crop[0] for crop in selected] == [0, 1, 1, 1]


def test_frame_assessment_uses_covering_temporal_windows():
    records = [
        {"frame_index": 0, "timestamp_sec": 0.25, "face_detected": True},
        {"frame_index": 1, "timestamp_sec": 0.75, "face_detected": True},
        {"frame_index": 2, "timestamp_sec": 1.25, "face_detected": True},
    ]
    windows = [
        {
            "window": 0,
            "start_sec": 0.0,
            "end_sec": 1.0,
            "status": "available",
            "mean_fake_score": 0.70,
        },
        {
            "window": 1,
            "start_sec": 0.5,
            "end_sec": 1.5,
            "status": "available",
            "mean_fake_score": 0.80,
        },
    ]

    assessments = build_frame_assessments(records, windows)

    assert assessments[0]["label"] == "FAKE"
    assert assessments[0]["supporting_windows"] == [0]
    assert assessments[1]["fake_score"] == 0.75
    assert assessments[1]["supporting_windows"] == [0, 1]
    assert assessments[2]["label"] == "FAKE"
    assert "not an independent" in assessments[1]["reason"]


def test_untracked_or_uncovered_frames_are_inconclusive_and_unavailable():
    records = [
        {"frame_index": 0, "timestamp_sec": 0.25, "face_detected": False},
        {"frame_index": 1, "timestamp_sec": 2.0, "face_detected": True},
    ]
    windows = [{
        "window": 0,
        "start_sec": 0.0,
        "end_sec": 1.0,
        "status": "available",
        "mean_fake_score": 0.10,
    }]

    assessments = build_frame_assessments(records, windows)

    assert [item["label"] for item in assessments] == [
        "INCONCLUSIVE",
        "INCONCLUSIVE",
    ]
    assert all(not item["available"] for item in assessments)
    assert assessments[0]["reason"] == "No face was tracked in this frame."


def test_frame_assessment_keeps_binary_label_and_reports_fold_disagreement():
    records = [
        {"frame_index": 0, "timestamp_sec": 0.25, "face_detected": True},
    ]
    windows = [{
        "window": 0,
        "start_sec": 0.0,
        "end_sec": 1.0,
        "status": "available",
        "mean_fake_score": 0.20,
        "fold_scores": [0.02, 0.05, 0.10, 0.30, 0.53],
    }]

    assessment = build_frame_assessments(records, windows)[0]

    assert assessment["available"]
    assert assessment["label"] == "REAL"
    assert assessment["fake_score"] == 0.2
    assert assessment["fold_score_std"] > 0.15
    assert "interpret it cautiously" in assessment["reason"]


def test_frame_assessment_uses_validation_selected_binary_threshold():
    records = [
        {"frame_index": 0, "timestamp_sec": 0.25, "face_detected": True},
        {"frame_index": 1, "timestamp_sec": 0.75, "face_detected": True},
    ]
    windows = [{
        "window": 0,
        "start_sec": 0.0,
        "end_sec": 1.0,
        "status": "available",
        "mean_fake_score": 0.5,
    }]

    assessments = build_frame_assessments(records, windows)

    assert [item["label"] for item in assessments] == ["FAKE", "FAKE"]
    below_threshold = build_frame_assessments(
        records,
        [{**windows[0], "mean_fake_score": 0.265}],
    )
    assert [item["label"] for item in below_threshold] == ["REAL", "REAL"]


def test_temporal_summary_reports_scores_distribution_and_suspicious_runs():
    windows = [
        {
            "window": index,
            "start_sec": float(index),
            "end_sec": float(index + 2),
            "status": "available",
            "mean_fake_score": score,
        }
        for index, score in enumerate([0.30, 0.31, 0.10, 0.09, 0.10])
    ]

    evidence = summarize_temporal_evidence(windows)

    assert evidence["window_count"] == 5
    assert evidence["mean_fake_score"] == 0.18
    assert evidence["median_fake_score"] == 0.1
    assert evidence["max_fake_score"] == 0.31
    assert evidence["suspicious_window_percentage"] == 40.0
    assert evidence["window_label_distribution"] == {"REAL": 3, "FAKE": 2}
    assert evidence["window_label_consistency"] == 60.0
    assert evidence["max_consecutive_suspicious_windows"] == 2
    assert evidence["consecutive_suspicious_windows"][0]["window_count"] == 2


def test_one_high_window_does_not_override_real_mean_or_become_a_repeated_pattern():
    windows = [
        {
            "window": index,
            "start_sec": float(index),
            "end_sec": float(index + 2),
            "status": "available",
            "mean_fake_score": score,
        }
        for index, score in enumerate([0.50, 0.10, 0.10, 0.10, 0.10])
    ]
    evidence = summarize_temporal_evidence(windows)

    verdict, _ = _resolve_video_verdict(
        evidence["mean_fake_score"],
        evidence,
        [],
        0.2653291329741478,
    )

    assert evidence["max_fake_score"] == 0.5
    assert evidence["max_consecutive_suspicious_windows"] == 1
    assert verdict == "REAL"


def test_repeated_suspicious_windows_conflicting_with_real_mean_are_fake():
    windows = [
        {
            "window": index,
            "start_sec": float(index),
            "end_sec": float(index + 2),
            "status": "available",
            "mean_fake_score": score,
        }
        for index, score in enumerate([0.30, 0.31, 0.10, 0.09, 0.10])
    ]
    evidence = summarize_temporal_evidence(windows)

    verdict, reason = _resolve_video_verdict(
        evidence["mean_fake_score"],
        evidence,
        [],
        0.2653291329741478,
    )

    assert verdict == "FAKE"
    assert "two consecutive" in reason


def test_existing_reliability_warnings_do_not_change_binary_threshold_decision():
    evidence = summarize_temporal_evidence([{
        "window": 0,
        "start_sec": 0.0,
        "end_sec": 4.0,
        "status": "available",
        "mean_fake_score": 0.1,
    }])

    verdict, _ = _resolve_video_verdict(
        0.1,
        evidence,
        ["Only one of five sampled frames had a valid crop."],
        0.2653291329741478,
    )

    assert verdict == "REAL"


def test_stamp_is_responsive_and_preserves_frame_dimensions():
    frame = np.full((120, 180, 3), 110, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", frame)
    assert success

    stamped = overlay_authenticity_stamp(
        encoded.tobytes(),
        "INCONCLUSIVE",
        face_box=(55, 20, 125, 110),
    )
    decoded = cv2.imdecode(np.frombuffer(stamped, np.uint8), cv2.IMREAD_COLOR)

    assert decoded.shape == frame.shape
    assert np.any(decoded != frame)


def test_unavailable_frame_stamp_uses_neutral_status():
    frame = np.full((120, 180, 3), 110, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", frame)
    assert success

    stamped = overlay_authenticity_stamp(encoded.tobytes(), "UNAVAILABLE")
    decoded = cv2.imdecode(np.frombuffer(stamped, np.uint8), cv2.IMREAD_COLOR)

    assert decoded.shape == frame.shape
    assert np.any(decoded != frame)
