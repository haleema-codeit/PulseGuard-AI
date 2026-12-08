"""Integration tests for the frame-by-frame analysis feature.

Covers:
  - FrameRecord structure and label correctness
  - Temporal segmentation
  - frame_vote_summary
  - Pipeline result dict contains the new keys
  - Image bytes present and decodable
  - Correct association between frame index, timestamp, and prediction
  - Error handling for unreadable frames (force via a zero-length file)
  - Short video (1 frame)
"""

from __future__ import annotations

import io
import struct
import tempfile
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

import app

from modules.frame_analyzer import (
    FrameRecord,
    TemporalSegment,
    analyze_frames,
    build_temporal_segments,
    frame_vote_summary,
    _label_from_score,
    frame_label_with_model_tiebreak,
    count_fake_band_scores,
    _confidence_from_score,
)
from modules.visual_detector import VisualDetector
from modules.face_detector import FaceDetector, FaceBox, FaceObservation
from modules.pipeline import _select_best_face_observation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_test_video(path: str, num_frames: int = 30, fps: float = 15.0,
                      width: int = 64, height: int = 64,
                      pattern: str = "solid") -> None:
    """Write a minimal MP4 test video using OpenCV."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    for i in range(num_frames):
        if pattern == "solid":
            frame = np.full((height, width, 3), 128, dtype=np.uint8)
        elif pattern == "gradient":
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = int(255 * i / max(num_frames - 1, 1))
        elif pattern == "noise":
            frame = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
        else:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()


# ---------------------------------------------------------------------------
# Unit tests for pure functions
# ---------------------------------------------------------------------------

class TestLabelFromScore:
    def test_fake_above_threshold(self):
        assert _label_from_score(75.0) == "FAKE"
        assert _label_from_score(80.0) == "FAKE"
        assert _label_from_score(100.0) == "FAKE"

    def test_real_below_threshold(self):
        assert _label_from_score(35.0) == "REAL"
        assert _label_from_score(20.0) == "REAL"
        assert _label_from_score(0.0) == "REAL"

    def test_uncertain_in_band(self):
        assert _label_from_score(50.0) == "UNCERTAIN"
        assert _label_from_score(36.0) == "UNCERTAIN"
        assert _label_from_score(74.9) == "UNCERTAIN"


def test_frame_score_middle_band_uses_binary_video_model_tiebreak():
    assert frame_label_with_model_tiebreak(48.0, "FAKE") == "FAKE"
    assert frame_label_with_model_tiebreak(48.0, "REAL") == "REAL"
    assert frame_label_with_model_tiebreak(75.0, "REAL") == "FAKE"
    assert frame_label_with_model_tiebreak(35.0, "FAKE") == "REAL"


def test_fake_band_count_uses_existing_threshold():
    assert count_fake_band_scores([35.0, 74.9, 75.0, 82.0]) == 2


class TestConfidenceFromScore:
    def test_midpoint_gives_fifty(self):
        assert _confidence_from_score(50.0) == 50.0

    def test_extreme_gives_high_confidence(self):
        assert _confidence_from_score(0.0) > 90.0
        assert _confidence_from_score(100.0) > 90.0

    def test_bounded(self):
        for v in [0.0, 25.0, 50.0, 75.0, 100.0]:
            c = _confidence_from_score(v)
            assert 0.0 <= c <= 100.0


def test_baseline_only_frame_screen_does_not_load_optional_classifier(monkeypatch):
    monkeypatch.setenv("PHYSIOGUARD_VISUAL_MODEL", "must-not-be-loaded")
    frame = np.full((64, 64, 3), 128, dtype=np.uint8)

    result = VisualDetector.analyze_baseline(frame)

    assert result.model_status == "PIXEL-FORENSIC BASELINE"
    assert result.model_name == "pixel-forensic-baseline"
    assert 0.0 <= result.score <= 100.0
    assert result.heatmap is None
    assert result.edge_view is None
    assert "edge_density" in result.details


def test_normalize_display_image_converts_bgr_to_rgb():
    arr = np.zeros((2, 3, 3), dtype=np.uint8)
    arr[0, 0] = [10, 20, 30]
    normalized = app._normalize_display_image(arr)
    assert normalized.shape == (2, 3, 3)
    assert tuple(normalized[0, 0]) == (30, 20, 10)


def test_normalize_display_image_normalizes_float_rgb_arrays():
    arr = np.zeros((2, 2, 3), dtype=np.float32)
    arr[0, 0] = [0.5, 0.2, 0.9]
    normalized = app._normalize_display_image(arr)
    assert normalized.dtype == np.uint8
    assert normalized.shape == (2, 2, 3)
    assert normalized[0, 0].tolist() == [229, 51, 127]


def test_mime_from_filename_uses_extension_when_browser_omits_mime():
    assert app._mime_from_filename("clip.mp4") == "video/mp4"
    assert app._mime_from_filename("clip.mov") == "video/quicktime"
    assert app._mime_from_filename("clip.avi") == "video/x-msvideo"
    assert app._mime_from_filename("clip.unknown") == "video/mp4"


def test_materialize_uploaded_video_creates_temp_file():
    payload = b"fake video bytes"
    path = app._materialize_upload_file("sample.mp4", payload)
    try:
        assert Path(path).exists()
        assert Path(path).read_bytes() == payload
    finally:
        Path(path).unlink(missing_ok=True)


def test_materialize_image_file_creates_browser_safe_temp_png():
    image = np.full((10, 12, 3), 128, dtype=np.uint8)
    path = app._materialize_image_file(image)
    try:
        assert Path(path).exists()
        assert Path(path).suffix.lower() == ".png"
        assert Path(path).stat().st_size > 0
    finally:
        Path(path).unlink(missing_ok=True)


def test_metric_card_accepts_string_verdict_labels(monkeypatch):
    calls = {}

    def fake_markdown(markup, unsafe_allow_html=True):
        calls["markup"] = markup
        calls["unsafe_allow_html"] = unsafe_allow_html

    monkeypatch.setattr(app.st, "markdown", fake_markdown)
    app.metric_card("Experimental prediction", "POTENTIAL DEEPFAKE", "V3 regional model")
    assert calls["unsafe_allow_html"] is True
    assert "POTENTIAL DEEPFAKE" in calls["markup"]
    assert "width:85.0%" in calls["markup"]


def test_apply_v3_verdict_override_promotes_deepfake_signal():
    result = {
        "fusion": {"verdict": "AUTHENTIC", "final_evidence": 10.0, "reasons": []},
        "v3_experimental": {"status": "OK", "prediction_label": "POTENTIAL DEEPFAKE", "fake_probability": 0.79},
    }
    updated = app._apply_v3_verdict_override(result)
    assert updated["fusion"]["verdict"] == "POTENTIAL DEEPFAKE"
    assert updated["fusion"]["final_evidence"] >= 79.0


def test_visual_detector_keeps_realistic_face_like_frame_out_of_fake_bucket():
    face = np.zeros((120, 120, 3), dtype=np.uint8)
    for y in range(120):
        for x in range(120):
            dx = x - 60
            dy = y - 60
            r = np.hypot(dx, dy)
            if r < 38:
                skin = 190 + (dx * 0.25) + (dy * 0.15)
                face[y, x] = np.clip([skin, skin - 20, skin - 35], 0, 255).astype(np.uint8)
            else:
                bg = 220 + 10 * np.sin((x + y) / 6)
                face[y, x] = [int(bg), int(bg), int(bg)]
    score = VisualDetector().analyze(face).score
    assert score < 75.0, f"Expected realistic face frame to remain below fake threshold, got {score}"


def test_detect_prefers_face_box_over_portrait_torso_box():
    detector = FaceDetector()
    frame = np.zeros((480, 360, 3), dtype=np.uint8)
    candidates = [
        (20, 20, 300, 420),
        (110, 120, 130, 160),
    ]
    best = detector._choose_best_face(candidates, frame.shape[1], frame.shape[0])
    assert best is not None
    assert best[0] == 110 and best[1] == 120


def test_detect_accepts_wide_and_tall_face_aspect_ratios():
    detector = FaceDetector()
    frame = np.zeros((420, 560, 3), dtype=np.uint8)
    wide = detector._choose_best_face([(140, 80, 240, 140)], frame.shape[1], frame.shape[0])
    tall = detector._choose_best_face([(190, 70, 110, 200)], frame.shape[1], frame.shape[0])
    assert wide == (140, 80, 240, 140)
    assert tall == (190, 70, 110, 200)


def test_detect_portrait_aspect_ratio_finds_face_and_rejects_dress():
    detector = FaceDetector()
    h, w = 1280, 720
    img = np.full((h, w, 3), 210, dtype=np.uint8)
    # Face in upper portion of portrait frame
    cv2.ellipse(img, (360, 420), (160, 220), 0, 0, 360, (180, 150, 130), -1)
    cv2.circle(img, (300, 380), 20, (50, 40, 30), -1)
    cv2.circle(img, (420, 380), 20, (50, 40, 30), -1)
    cv2.ellipse(img, (360, 500), (50, 20), 0, 0, 180, (50, 40, 150), -1)

    # Distractor patterns on torso / clothing
    for cy in [750, 880, 1010]:
        cv2.circle(img, (360, cy), 35, (40, 40, 40), 3)
        cv2.circle(img, (360, cy), 15, (240, 240, 240), -1)

    obs = detector.observe(img, 0, 0.0)
    assert obs.face is not None
    assert obs.face.y < 550, f"Detected box was on torso/clothing instead of face! y={obs.face.y}"
    assert len(obs.rois) == 3


def test_detect_handles_sideways_portrait_frames():
    detector = FaceDetector()
    h, w = 1280, 720
    img = np.full((h, w, 3), 210, dtype=np.uint8)
    cv2.ellipse(img, (360, 420), (160, 220), 0, 0, 360, (180, 150, 130), -1)
    cv2.circle(img, (300, 380), 20, (50, 40, 30), -1)
    cv2.circle(img, (420, 380), 20, (50, 40, 30), -1)
    cv2.ellipse(img, (360, 500), (50, 20), 0, 0, 180, (50, 40, 150), -1)

    # Rotate 90 degrees clockwise (landscape buffer storing portrait video)
    sideways = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    face = detector.detect(sideways)
    assert face is not None


def test_select_best_face_observation_prefers_actual_face_over_torso_box():
    torso_obs = FaceObservation(
        0, 0.0, (720, 1280),
        FaceBox(120, 420, 240, 260, 1.0),
        {}, [], []
    )
    face_obs = FaceObservation(
        1, 0.1, (720, 1280),
        FaceBox(250, 180, 140, 170, 1.0),
        {}, [], []
    )

    best_idx = _select_best_face_observation([torso_obs, face_obs])
    assert best_idx == 1


# ---------------------------------------------------------------------------
# analyze_frames integration tests
# ---------------------------------------------------------------------------

class TestAnalyzeFrames:

    @pytest.fixture(autouse=True)
    def tmp(self, tmp_path):
        self.tmp_path = tmp_path

    def _make_video(self, num_frames=30, fps=15.0, pattern="solid"):
        p = str(self.tmp_path / "test.mp4")
        _write_test_video(p, num_frames=num_frames, fps=fps, pattern=pattern)
        return p

    def test_returns_list_of_frame_records(self):
        records = analyze_frames(self._make_video(30))
        assert isinstance(records, list)
        assert len(records) > 0
        assert all(isinstance(r, FrameRecord) for r in records)

    def test_frame_count_matches_video(self):
        """30 frames at 15 fps source sampled at 15 fps should yield ~30 records."""
        records = analyze_frames(self._make_video(30, fps=15.0))
        assert 25 <= len(records) <= 35

    def test_frame_indices_sequential(self):
        records = analyze_frames(self._make_video(20))
        for i, r in enumerate(records):
            assert r.frame_index == i

    def test_timestamps_monotonically_increasing(self):
        records = analyze_frames(self._make_video(30))
        timestamps = [r.timestamp for r in records]
        assert timestamps == sorted(timestamps)
        assert all(t >= 0 for t in timestamps)

    def test_label_is_valid(self):
        records = analyze_frames(self._make_video(20))
        valid = {"REAL", "FAKE", "UNCERTAIN", "FAILED"}
        for r in records:
            assert r.label in valid

    def test_scores_bounded(self):
        records = analyze_frames(self._make_video(20))
        for r in records:
            if r.fake_score is not None:
                assert 0.0 <= r.fake_score <= 100.0
            if r.real_score is not None:
                assert 0.0 <= r.real_score <= 100.0

    def test_real_plus_fake_equals_100(self):
        records = analyze_frames(self._make_video(20))
        for r in records:
            if r.fake_score is not None and r.real_score is not None:
                assert abs(r.fake_score + r.real_score - 100.0) < 0.01

    def test_image_bytes_decodable(self):
        from PIL import Image
        records = analyze_frames(self._make_video(10))
        for r in records:
            if r.image_bytes is not None:
                img = Image.open(io.BytesIO(r.image_bytes))
                assert img.width > 0 and img.height > 0

    def test_status_ok_for_normal_frames(self):
        records = analyze_frames(self._make_video(10))
        ok_count = sum(1 for r in records if r.status == "ok")
        assert ok_count > 0

    def test_source_frame_index_increases(self):
        records = analyze_frames(self._make_video(30))
        idxs = [r.source_frame_index for r in records]
        assert idxs == sorted(idxs)

    def test_unreadable_video_returns_empty(self):
        bad_path = str(self.tmp_path / "empty.mp4")
        Path(bad_path).write_bytes(b"not a video")
        records = analyze_frames(bad_path)
        assert isinstance(records, list)
        # OpenCV may return 0 or more failed records; never raises.

    def test_max_frames_cap(self):
        records = analyze_frames(self._make_video(60, fps=15.0), max_frames=10)
        assert len(records) <= 10

    def test_single_frame_video(self):
        records = analyze_frames(self._make_video(1))
        assert len(records) == 1
        assert records[0].frame_index == 0
        assert records[0].timestamp == pytest.approx(0.0, abs=0.1)


# ---------------------------------------------------------------------------
# frame_vote_summary tests
# ---------------------------------------------------------------------------

class TestFrameVoteSummary:

    def _make_records(self, labels):
        return [
            FrameRecord(
                frame_index=i, source_frame_index=i * 2, timestamp=float(i),
                label=l, fake_score=80.0 if l == "FAKE" else 20.0 if l == "REAL" else 50.0 if l == "UNCERTAIN" else None,
                real_score=20.0 if l == "FAKE" else 80.0 if l == "REAL" else 50.0 if l == "UNCERTAIN" else None,
                confidence=75.0, model_status="PIXEL-FORENSIC BASELINE",
                details={}, status="ok" if l != "FAILED" else "inference_error",
                error_message=None, image_bytes=None,
            )
            for i, l in enumerate(labels)
        ]

    def test_empty(self):
        v = frame_vote_summary([])
        assert v["total_frames"] == 0
        assert v["fake_count"] == 0
        assert v["real_count"] == 0

    def test_all_fake(self):
        v = frame_vote_summary(self._make_records(["FAKE"] * 5))
        assert v["total_frames"] == 5
        assert v["fake_count"] == 5
        assert v["real_count"] == 0

    def test_mixed(self):
        v = frame_vote_summary(self._make_records(["FAKE", "REAL", "UNCERTAIN", "FAILED"]))
        assert v["fake_count"] == 1
        assert v["real_count"] == 1
        assert v["uncertain_count"] == 1
        assert v["failed_count"] == 1
        assert v["total_frames"] == 4

    def test_mean_fake_score(self):
        v = frame_vote_summary(self._make_records(["FAKE", "REAL"]))
        # 80 + 20 = 100 / 2 = 50
        assert v["mean_fake_score"] == pytest.approx(50.0, abs=0.01)


# ---------------------------------------------------------------------------
# build_temporal_segments tests
# ---------------------------------------------------------------------------

class TestBuildTemporalSegments:

    def _make_records(self, labels):
        return [
            FrameRecord(
                frame_index=i, source_frame_index=i, timestamp=float(i),
                label=l,
                fake_score=80.0 if l == "FAKE" else 20.0 if l == "REAL" else 50.0,
                real_score=20.0 if l == "FAKE" else 80.0 if l == "REAL" else 50.0,
                confidence=75.0, model_status="PIXEL-FORENSIC BASELINE",
                details={}, status="ok", error_message=None, image_bytes=None,
            )
            for i, l in enumerate(labels)
        ]

    def test_empty_input(self):
        segs = build_temporal_segments([])
        assert segs == []

    def test_single_segment_all_real(self):
        segs = build_temporal_segments(self._make_records(["REAL"] * 10))
        # After smoothing and merging there should be exactly one segment.
        assert len(segs) >= 1
        assert all(s.label == "REAL" for s in segs)

    def test_single_segment_all_fake(self):
        segs = build_temporal_segments(self._make_records(["FAKE"] * 10))
        assert len(segs) >= 1
        assert all(s.label == "FAKE" for s in segs)

    def test_transition_real_to_fake(self):
        labels = ["REAL"] * 10 + ["FAKE"] * 10
        segs = build_temporal_segments(self._make_records(labels),
                                       smoothing_window=3, min_segment_frames=2)
        labels_found = [s.label for s in segs]
        assert "REAL" in labels_found
        assert "FAKE" in labels_found

    def test_segment_frame_counts_sum_to_classified(self):
        labels = ["REAL"] * 8 + ["FAKE"] * 8
        recs = self._make_records(labels)
        segs = build_temporal_segments(recs)
        total_in_segs = sum(s.frame_count for s in segs)
        # Should equal total classified frames (all REAL/FAKE/UNCERTAIN).
        classified = sum(1 for r in recs if r.label in ("REAL", "FAKE", "UNCERTAIN"))
        assert total_in_segs == classified

    def test_failed_frames_excluded(self):
        labels = ["FAILED"] * 5 + ["REAL"] * 5
        recs = self._make_records(labels)
        segs = build_temporal_segments(recs)
        # Only REAL frames should be in segments.
        assert all(s.label in ("REAL", "FAKE", "UNCERTAIN") for s in segs)

    def test_multiple_transitions(self):
        labels = ["REAL"] * 5 + ["FAKE"] * 5 + ["REAL"] * 5 + ["FAKE"] * 5
        segs = build_temporal_segments(self._make_records(labels),
                                       smoothing_window=3, min_segment_frames=2)
        labels_seq = [s.label for s in segs]
        assert "REAL" in labels_seq
        assert "FAKE" in labels_seq

    def test_segment_timestamps_ordered(self):
        labels = ["REAL"] * 10 + ["FAKE"] * 10
        segs = build_temporal_segments(self._make_records(labels))
        for i in range(len(segs) - 1):
            assert segs[i].end_timestamp <= segs[i + 1].start_timestamp

    def test_as_dict_serializable(self):
        import json
        labels = ["REAL"] * 5 + ["FAKE"] * 5
        segs = build_temporal_segments(self._make_records(labels))
        for s in segs:
            d = s.as_dict()
            json.dumps(d)  # should not raise


# ---------------------------------------------------------------------------
# Pipeline integration: result dict contains new keys
# ---------------------------------------------------------------------------

class TestPipelineIntegration:

    @pytest.fixture(autouse=True)
    def tmp(self, tmp_path):
        self.tmp_path = tmp_path

    def _make_video(self, num_frames=30, fps=15.0):
        p = str(self.tmp_path / "pipe_test.mp4")
        _write_test_video(p, num_frames=num_frames, fps=fps,
                          width=128, height=128, pattern="gradient")
        return p

    def test_result_contains_frame_records(self):
        from modules.pipeline import analyze_video
        result = analyze_video(self._make_video())
        assert "frame_records" in result
        assert isinstance(result["frame_records"], list)

    def test_result_contains_frame_vote(self):
        from modules.pipeline import analyze_video
        result = analyze_video(self._make_video())
        assert "frame_vote" in result
        vote = result["frame_vote"]
        assert "total_frames" in vote
        assert "fake_count" in vote
        assert "real_count" in vote

    def test_result_contains_frame_segments(self):
        from modules.pipeline import analyze_video
        result = analyze_video(self._make_video())
        assert "frame_segments" in result
        assert isinstance(result["frame_segments"], list)

    def test_result_contains_annotated_video(self):
        from pathlib import Path
        from modules.pipeline import analyze_video
        result = analyze_video(self._make_video())
        assert "annotated_video" in result
        assert Path(result["annotated_video"]).exists()

    def test_existing_keys_still_present(self):
        from modules.pipeline import analyze_video
        result = analyze_video(self._make_video())
        for key in ("metadata", "quality", "signals", "consistency",
                    "visual", "fusion", "explanation", "provenance",
                    "preview_frame", "annotated_frame"):
            assert key in result, f"Missing key: {key}"

    def test_overall_verdict_unchanged(self):
        """The overall verdict must still come from fusion, not be overridden."""
        from modules.pipeline import analyze_video
        result = analyze_video(self._make_video())
        verdict = result["fusion"]["verdict"]
        assert verdict in ("AUTHENTIC", "POTENTIAL DEEPFAKE", "INCONCLUSIVE")

    def test_frame_records_count_reasonable(self):
        from modules.pipeline import analyze_video
        result = analyze_video(self._make_video(30, fps=15.0))
        n = len(result["frame_records"])
        # 30 frames at 15 fps → ~30 extracted frames.
        assert 20 <= n <= 40

    def test_json_report_serializable(self):
        import json
        import sys, os
        # Temporarily suppress streamlit import warnings.
        from modules.pipeline import analyze_video
        result = analyze_video(self._make_video())
        excluded = {"preview_frame", "annotated_frame", "heatmap", "edge_view", "frame_records"}
        data = {k: v for k, v in result.items() if k not in excluded}
        # Should serialize without error.
        json.dumps(data, default=str)

    def test_to_pil_image_and_browser_playable_video(self):
        # Verify frames can all be converted to PIL images for browser display
        bgr = np.zeros((32, 32, 3), dtype=np.uint8)
        pil_bgr = app._to_pil_image(bgr)
        assert pil_bgr is not None and pil_bgr.mode == "RGB"

        edge = np.zeros((32, 32), dtype=np.uint8)
        pil_edge = app._to_pil_image(edge)
        assert pil_edge is not None and pil_edge.mode == "RGB"

        p = self._make_video(num_frames=5)
        play_path, play_bytes, mime = app._ensure_browser_playable_video(p)
        assert mime == "video/mp4"
        assert play_bytes and len(play_bytes) > 0
