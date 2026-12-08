from modules.frame_analyzer import _label_from_score, frame_label_with_model_tiebreak
from modules.fusion import combine_multimodal_verdict


def test_visual_model_fake_always_flags_fake():
    res = combine_multimodal_verdict(
        model_score=0.42,
        model_threshold=0.265329,
        pos_evidence={"consistency": {"score": 85.0}, "signal_reliability": 80.0, "reliable_regions": 3},
        frame_scores=[22.0, 25.0, 28.0],
        video_quality=80.0,
        face_rate=100.0,
    )
    assert res["verdict"] == "FAKE"
    assert res["model_verdict"] == "FAKE"
    assert res["verdict_source"] == "visual_model"


def test_akool_style_fake_with_middle_band_frames_and_weak_rppg_flags_fake():
    # Matches the AkoolAI profile: visual model ~0.007073, 207 middle-band frames
    # averaging 47.83/100, and degraded/inconsistent POS rPPG on a clear video.
    frame_scores = [47.83] * 207
    res = combine_multimodal_verdict(
        model_score=0.007073,
        model_threshold=0.265329,
        pos_evidence={"consistency": {"score": 28.0}, "signal_reliability": 25.0, "reliable_regions": 1},
        frame_scores=frame_scores,
        video_quality=75.0,
        face_rate=98.0,
    )
    assert res["model_verdict"] == "REAL"
    assert res["verdict"] == "FAKE"
    assert res["verdict_source"] == "multimodal_combination"
    assert res["combined_score"] >= 45.0
    # Middle-band frames tie-break to FAKE once the combined verdict is FAKE.
    assert frame_label_with_model_tiebreak(47.83, res["verdict"]) == "FAKE"


def test_clean_real_video_stays_real():
    res = combine_multimodal_verdict(
        model_score=0.02,
        model_threshold=0.265329,
        pos_evidence={"consistency": {"score": 76.0}, "signal_reliability": 74.0, "reliable_regions": 3},
        frame_scores=[24.0, 28.0, 31.0, 26.0],
        video_quality=80.0,
        face_rate=100.0,
    )
    assert res["verdict"] == "REAL"
    assert frame_label_with_model_tiebreak(28.0, res["verdict"]) == "REAL"


def test_real_video_with_consistent_rppg_and_moderate_frames_stays_real():
    res = combine_multimodal_verdict(
        model_score=0.03,
        model_threshold=0.265329,
        pos_evidence={"consistency": {"score": 70.0}, "signal_reliability": 65.0, "reliable_regions": 3},
        frame_scores=[44.0, 46.0, 42.0],
        video_quality=75.0,
        face_rate=96.0,
    )
    assert res["verdict"] == "REAL"


def test_low_quality_real_video_does_not_false_positive_from_rppg():
    res = combine_multimodal_verdict(
        model_score=0.02,
        model_threshold=0.265329,
        pos_evidence={"consistency": {"score": 15.0}, "signal_reliability": 10.0, "reliable_regions": 0},
        frame_scores=[48.0, 50.0, 46.0],
        video_quality=35.0,
        face_rate=80.0,
    )
    assert res["verdict"] == "INCONCLUSIVE"
    assert res["quality_ok"] is False


def test_unavailable_model_returns_unavailable():
    res = combine_multimodal_verdict(
        model_score=None,
        model_threshold=None,
        pos_evidence={"consistency": {"score": 20.0}, "signal_reliability": 20.0, "reliable_regions": 0},
        frame_scores=[50.0, 55.0],
        video_quality=75.0,
        face_rate=100.0,
    )
    assert res["model_verdict"] == "UNAVAILABLE"
    assert res["verdict"] in {"REAL", "FAKE"}


def test_observed_akool_413_frames_rppg_47_frame_mean_48_flags_fake():
    # Exact numbers observed on the uploaded 13.78s / 413-frame Akool clip:
    # rppg_risk ~= 47/100 (e.g. consistency=53, signal_reliability=51.5, quality=75),
    # mean frame score = 48/100, visual model = 0.007073.
    res = combine_multimodal_verdict(
        model_score=0.007073,
        model_threshold=0.265329,
        pos_evidence={"consistency": {"score": 53.0}, "signal_reliability": 51.5, "reliable_regions": 2},
        frame_scores=[48.0] * 413,
        video_quality=75.0,
        face_rate=100.0,
    )
    assert round(res["rppg_risk"]) == 47
    assert res["verdict"] == "FAKE"
    assert res["combined_score"] >= 44.0
    assert frame_label_with_model_tiebreak(48.0, res["verdict"]) == "FAKE"


def test_high_quality_video_with_rppg_45_flags_fake_and_middle_frames_show_uncertain():
    res = combine_multimodal_verdict(
        model_score=0.0154,
        model_threshold=0.265329,
        pos_evidence={"consistency": {"score": 59.0}, "signal_reliability": 64.0, "reliable_regions": 2},
        frame_scores=[9.0] * 297,
        video_quality=91.0,
        face_rate=100.0,
    )
    assert res["verdict"] == "FAKE"
    assert round(res["rppg_risk"]) == 45
    assert _label_from_score(48.0) == "UNCERTAIN"


def test_real_interview_rppg_42_frame_54_combined_45_stays_real():
    res = combine_multimodal_verdict(
        model_score=0.01,
        model_threshold=0.265329,
        pos_evidence={"consistency": {"score": 58.0}, "signal_reliability": 57.0, "reliable_regions": 2},
        frame_scores=[54.0] * 240,
        video_quality=78.0,
        face_rate=100.0,
    )
    assert res["verdict"] == "REAL"


def test_plausible_matching_heartbeat_protects_real_video():
    res = combine_multimodal_verdict(
        model_score=0.05,
        model_threshold=0.265329,
        pos_evidence={
            "consistency": {"score": 62.0},
            "signal_reliability": 69.0,
            "reliable_regions": 3,
            "signals": {
                "Forehead": {"usable": True, "bpm": 68.0},
                "Left Cheek": {"usable": True, "bpm": 70.0},
                "Right Cheek": {"usable": True, "bpm": 69.0},
            },
        },
        frame_scores=[33.0] * 120,
        video_quality=85.0,
        face_rate=100.0,
    )
    assert res["heartbeat_plausible"] is True
    assert res["bpm_spread"] == 2.0
    assert res["verdict"] == "REAL"


def test_divergent_regional_bpms_boost_rppg_anomaly_for_fake():
    res = combine_multimodal_verdict(
        model_score=0.01,
        model_threshold=0.265329,
        pos_evidence={
            "consistency": {"score": 60.0},
            "signal_reliability": 66.0,
            "reliable_regions": 2,
            "signals": {
                "Forehead": {"usable": True, "bpm": 54.0},
                "Left Cheek": {"usable": True, "bpm": 98.0},
            },
        },
        frame_scores=[47.0] * 120,
        video_quality=80.0,
        face_rate=100.0,
    )
    assert res["heartbeat_plausible"] is False
    assert res["bpm_spread"] == 44.0
    assert res["verdict"] == "FAKE"


def test_unavailable_model_with_combined_50_rppg_41_frame_49_flags_fake():
    res = combine_multimodal_verdict(
        model_score=None,
        model_threshold=None,
        pos_evidence={"consistency": {"score": 59.0}, "signal_reliability": 60.0, "reliable_regions": 2},
        frame_scores=[49.0] * 300,
        video_quality=80.0,
        face_rate=100.0,
    )
    assert res["model_verdict"] == "UNAVAILABLE"
    assert res["combined_score"] >= 48.0
    assert res["verdict"] == "FAKE"


def test_kaggle_fake_quality_84_rppg_53_frame_30_flags_fake():
    res = combine_multimodal_verdict(
        model_score=0.08,
        model_threshold=0.265329,
        pos_evidence={"consistency": {"score": 51.0}, "signal_reliability": 69.0, "reliable_regions": 3, "signals": {"Forehead": {"usable": True, "bpm": 52.0}, "Left Cheek": {"usable": True, "bpm": 88.0}}},
        frame_scores=[30.0] * 317,
        video_quality=84.0,
        face_rate=100.0,
    )
    assert res["rppg_risk"] >= 50.0
    assert res["verdict"] == "FAKE"
