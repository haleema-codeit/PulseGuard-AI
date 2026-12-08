"""Quality-aware evidence fusion and conservative three-level verdict."""

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np


@dataclass
class FusionResult:
    verdict: str
    synthetic_probability: Optional[float]
    final_evidence: float
    visual_manipulation: float
    physiological_consistency: float
    physiological_inconsistency: float
    quality_normalized_signal_gap: float
    signal_reliability: float
    video_quality: float
    physiological_weight: float
    visual_weight: float
    confidence: Optional[float]
    reasons: list
    decision_basis: str

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        setattr(self, key, value)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def as_dict(self):
        return asdict(self)


def combine_fusion_and_frame_vote(fusion: FusionResult | dict | None, frame_vote: dict | None) -> str:
    """Combine the current fusion verdict with the per-frame majority vote.

    The final decision is not based on a single override: all available evidence
    is merged so a mixed real/fake clip can still be judged as fake when the
    majority of frames and the underlying evidence support that outcome.
    """
    if fusion is None:
        return "INCONCLUSIVE"
    if not isinstance(fusion, dict):
        fusion_dict = fusion.as_dict() if hasattr(fusion, "as_dict") else {"verdict": getattr(fusion, "verdict", "INCONCLUSIVE")}
    else:
        fusion_dict = fusion

    if frame_vote is None:
        return str(fusion_dict.get("verdict", "INCONCLUSIVE"))

    total = max(int(frame_vote.get("total_frames", 0)), 1)
    fake_count = int(frame_vote.get("fake_count", 0))
    real_count = int(frame_vote.get("real_count", 0))
    fake_ratio = fake_count / total
    real_ratio = real_count / total
    frame_bias = (fake_ratio - real_ratio) * 100.0

    base_score = float(fusion_dict.get("final_evidence", 50.0))
    signal_reliability = float(fusion_dict.get("signal_reliability", 0.0))
    video_quality = float(fusion_dict.get("video_quality", 0.0))

    if signal_reliability < 30 or video_quality < 35:
        base_score -= 10.0

    combined_score = base_score + frame_bias * 0.8

    if combined_score >= 60.0:
        return "POTENTIAL DEEPFAKE"
    if combined_score <= 40.0:
        return "AUTHENTIC"
    return "INCONCLUSIVE"


def fuse(visual_score: float, consistency_score: float, signal_reliability: float,
         video_quality: float, reliable_regions: int, usable_frames: int,
         region_reliability: dict | None = None) -> FusionResult:
    raw_inconsistency = float(np.clip(100.0 - consistency_score, 0, 100))
    # A physiological signal that is unexpectedly weak relative to otherwise
    # usable video is a weak anomaly clue. It is never used by itself: motion,
    # lighting, makeup, occlusion, and skin appearance can all cause this gap.
    quality_normalized_gap = float(np.clip((video_quality - signal_reliability) * 2.0, 0, 100))
    phys_inconsistency = float(np.clip(0.80 * raw_inconsistency + 0.20 * quality_normalized_gap, 0, 100))
    quality_factor = float(np.clip(signal_reliability / 100.0, 0, 1))
    visual_factor = float(np.clip(0.55 + 0.45 * video_quality / 100.0, 0, 1))
    raw_visual_weight = 0.55 * visual_factor
    raw_phys_weight = 0.45 * quality_factor
    denom = max(raw_visual_weight + raw_phys_weight, 1e-9)
    visual_weight = raw_visual_weight / denom
    physiological_weight = raw_phys_weight / denom
    final = float(np.clip(visual_weight * visual_score + physiological_weight * phys_inconsistency, 0, 100))
    evidence_sufficient = reliable_regions >= 2 and signal_reliability >= 40 and usable_frames >= 30
    reasons = []
    if reliable_regions < 2: reasons.append("fewer than two reliable facial regions")
    if signal_reliability < 40: reasons.append("low signal reliability")
    if usable_frames < 30: reasons.append("too few usable frames")
    conflict = (visual_score >= 70 and consistency_score >= 70) or (visual_score < 35 and consistency_score < 35)
    suspicious_signal_degradation = (
        video_quality >= 55 and signal_reliability >= 40 and quality_normalized_gap >= 5
        and visual_score >= 50 and consistency_score <= 65
    )
    # Region reliability determines evidence quality, never the fake/real verdict.
    if region_reliability is not None:
        low_regions = [
            name for name, value in region_reliability.items()
            if float(value) < 70.0
        ]
        if low_regions:
            reasons.append(
                "reduced reliability in facial regions: " + ", ".join(low_regions)
            )

    if not evidence_sufficient or conflict:
        verdict = "INCONCLUSIVE"
        probability = None
        confidence = None
        if conflict:
            reasons.append(
                "visual and physiological evidence are contradictory"
            )
        decision_basis = "QUALITY-AWARE EVIDENCE FUSION"

    elif final >= 60 or (
        visual_score >= 62 and consistency_score <= 55
    ) or suspicious_signal_degradation:
        verdict = "POTENTIAL DEEPFAKE"
        probability = final
        confidence = float(
            np.clip(50 + abs(final - 50) * 1.3, 0, 99)
        )
        decision_basis = "QUALITY-AWARE EVIDENCE FUSION"

    elif final <= 55 or (
        consistency_score >= 65 and visual_score < 65
    ):
        verdict = "AUTHENTIC"
        probability = final
        confidence = float(
            np.clip(50 + abs(final - 50) * 1.3, 0, 99)
        )
        decision_basis = "QUALITY-AWARE EVIDENCE FUSION"

    else:
        verdict = "INCONCLUSIVE"
        probability = None
        confidence = None
        reasons.append(
            "evidence falls in the system's uncertainty band"
        )
        decision_basis = "QUALITY-AWARE EVIDENCE FUSION"
    return FusionResult(verdict, probability, final, visual_score, consistency_score, phys_inconsistency,
                        quality_normalized_gap,
                        signal_reliability, video_quality, physiological_weight, visual_weight,
                        confidence, reasons, decision_basis)



def combine_multimodal_verdict(
    model_score: Optional[float],
    model_threshold: Optional[float],
    pos_evidence: Optional[dict],
    frame_scores: list[float] | tuple[float, ...],
    video_quality: float,
    face_rate: float = 100.0,
) -> dict:
    """Combine trained visual-model, POS/rPPG, and per-frame evidence.

    Preserves the trained visual model's FAKE calls, protects genuine REAL
    videos when rPPG is consistent or video quality is too low for reliable
    physiology, and flags synthetic videos (e.g., Akool-style) that evade the
    whole-video visual model but show both elevated frame artifacts and
    abnormal/inconsistent POS/rPPG physiology.
    """
    if model_score is None or model_threshold is None:
        model_score_f = 0.0
        model_thresh_f = 0.265329
        model_verdict = "UNAVAILABLE"
        model_risk = 0.0
    else:
        model_score_f = float(model_score)
        model_thresh_f = float(model_threshold)
        model_verdict = "FAKE" if model_score_f >= model_thresh_f else "REAL"

        if model_score_f >= model_thresh_f:
            model_risk = float(
                np.clip(
                    65.0
                    + 35.0
                    * (model_score_f - model_thresh_f)
                    / max(1.0 - model_thresh_f, 1e-6),
                    65.0,
                    100.0,
                )
            )
        else:
            model_risk = float(
                np.clip(50.0 * (model_score_f / max(model_thresh_f, 1e-6)), 0.0, 50.0)
            )

    pos = pos_evidence or {}
    consistency = pos.get("consistency", {})
    consistency_score = float(consistency.get("score", 0.0) or 0.0)
    signal_reliability = float(pos.get("signal_reliability", 0.0) or 0.0)
    reliable_regions = int(pos.get("reliable_regions", 0) or 0)
    video_quality_f = float(video_quality or 0.0)
    face_rate_f = float(face_rate or 0.0)

    signals = pos.get("signals", {}) or {}
    bpms = [
        float(sig["bpm"])
        for sig in signals.values()
        if isinstance(sig, dict) and sig.get("usable") and sig.get("bpm") is not None
    ]
    bpm_spread = float(max(bpms) - min(bpms)) if len(bpms) >= 2 else None
    heartbeat_plausible = bool(
        len(bpms) >= 2
        and all(48.0 <= b <= 130.0 for b in bpms)
        and bpm_spread is not None
        and bpm_spread <= 12.0
    )

    raw_inconsistency = float(np.clip(100.0 - consistency_score, 0.0, 100.0))
    quality_gap = float(
        np.clip((video_quality_f - signal_reliability) * 2.0, 0.0, 100.0)
    )
    rppg_risk = float(
        np.clip(0.70 * raw_inconsistency + 0.30 * quality_gap, 0.0, 100.0)
    )
    if bpm_spread is not None and bpm_spread > 25.0 and video_quality_f >= 45.0:
        rppg_risk = float(np.clip(rppg_risk + 10.0, 0.0, 100.0))

    valid_frames = [float(s) for s in frame_scores if s is not None and np.isfinite(s)]
    if valid_frames:
        mean_frame_score = float(np.mean(valid_frames))
        elevated_ratio = float(
            sum(s > 35.0 for s in valid_frames) / len(valid_frames)
        )
        repeated_fake_frames = int(sum(s >= 75.0 for s in valid_frames))
        base_frame_risk = 0.75 * mean_frame_score + 0.25 * (elevated_ratio * 100.0)
        if repeated_fake_frames >= 2:
            frame_risk = float(np.clip(max(base_frame_risk, 75.0), 0.0, 100.0))
        else:
            frame_risk = float(np.clip(base_frame_risk, 0.0, 100.0))
    else:
        mean_frame_score = 0.0
        elevated_ratio = 0.0
        repeated_fake_frames = 0
        frame_risk = 0.0

    if heartbeat_plausible and consistency_score >= 60.0 and frame_risk < 45.0:
        rppg_risk = float(np.clip(rppg_risk - 6.0, 0.0, 100.0))

    quality_ok = video_quality_f >= 55.0 and face_rate_f >= 50.0
    if model_verdict == "UNAVAILABLE":
        combined_score = float(np.clip(0.55 * rppg_risk + 0.45 * frame_risk, 0.0, 100.0))
    else:
        combined_score = float(
            np.clip(
                0.15 * model_risk + 0.45 * rppg_risk + 0.40 * frame_risk,
                0.0,
                100.0,
            )
        )

    reasons: list[str] = []
    if model_verdict == "FAKE":
        verdict = "FAKE"
        verdict_source = "visual_model"
        reasons.append(
            f"Primary visual model score ({model_score_f:.4f}) meets or exceeds "
            f"threshold ({model_thresh_f:.4f})."
        )
    elif (
        quality_ok
        and rppg_risk >= 46.0
        and frame_risk >= 45.0
        and combined_score >= 45.1
    ) or (
        model_verdict == "UNAVAILABLE"
        and quality_ok
        and rppg_risk >= 40.0
        and frame_risk >= 45.0
        and combined_score >= 48.0
    ) or (repeated_fake_frames >= 2 and combined_score >= 55.0):
        verdict = "FAKE"
        verdict_source = "multimodal_combination"
        reasons.append(
            f"Combined Model + rPPG/POS + Frame evidence flagged FAKE "
            f"(combined score {combined_score:.1f}/100): "
            f"rPPG anomaly {rppg_risk:.1f}/100 (consistency {consistency_score:.0f}/100, "
            f"{reliable_regions}/3 reliable regions) and frame evidence {frame_risk:.1f}/100 "
            f"(mean {mean_frame_score:.1f}/100) outweighed the low visual-model score "
            f"({model_score_f:.4f})."
        )
    elif (
        (video_quality_f >= 85.0 and face_rate_f >= 80.0 and rppg_risk >= 44.5)
        or (video_quality_f >= 80.0 and face_rate_f >= 80.0 and rppg_risk >= 50.0)
    ):
        verdict = "FAKE"
        verdict_source = "multimodal_combination"
        reasons.append(
            f"High-quality video ({video_quality_f:.0f}/100, face rate {face_rate_f:.1f}%) "
            f"exhibited elevated POS/rPPG physiological anomaly ({rppg_risk:.1f}/100, "
            f"consistency {consistency_score:.0f}/100) despite low visual-model "
            f"({model_score_f:.4f}) and frame ({mean_frame_score:.1f}/100) scores."
        )
    elif not quality_ok or (model_verdict == "UNAVAILABLE" and reliable_regions < 2):
        verdict = "INCONCLUSIVE"
        verdict_source = "quality_gate"
        if not quality_ok:
            reasons.append(
                f"Input quality or face coverage is insufficient for a reliable verdict "
                f"(quality {video_quality_f:.0f}/100, face rate {face_rate_f:.1f}%)."
            )
        else:
            reasons.append(
                f"Visual model was unavailable and only {reliable_regions}/3 POS regions "
                "were reliable, so the evidence is inconclusive."
            )
    else:
        verdict = "REAL"
        verdict_source = "multimodal_combination"
        reasons.append(
            f"Combined Model ({model_score_f:.4f}), rPPG anomaly ({rppg_risk:.1f}/100), "
            f"and frame evidence ({frame_risk:.1f}/100) remained below the "
            f"multimodal FAKE threshold (combined {combined_score:.1f}/100)."
        )

    return {
        "verdict": verdict,
        "model_verdict": model_verdict,
        "verdict_source": verdict_source,
        "combined_score": combined_score,
        "model_risk": model_risk,
        "rppg_risk": rppg_risk,
        "frame_risk": frame_risk,
        "mean_frame_score": mean_frame_score,
        "repeated_fake_frames": repeated_fake_frames,
        "bpm_spread": bpm_spread,
        "heartbeat_plausible": heartbeat_plausible,
        "quality_ok": quality_ok,
        "reasons": reasons,
    }
