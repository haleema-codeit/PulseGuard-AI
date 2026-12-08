"""Adapter for the research workspace's regional POS rPPG extractor."""

from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2


MIN_DURATION_SECONDS = 8.0
MIN_FPS = 10.0


def _unavailable(reason: str) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "reason": reason,
        "display_regions": {},
        "methods": {
            "GREEN": {
                "status": "unavailable",
                "reason": "No verified GREEN implementation was found in the research workspace.",
            },
            "POS": {"status": "unavailable", "reason": reason},
            "CHROM": {
                "status": "unavailable",
                "reason": "No verified CHROM implementation was found in the research workspace.",
            },
        },
        "verdict_influence": "none",
    }


@lru_cache(maxsize=1)
def _load_extractor(source_path: str):
    source = Path(source_path)
    spec = importlib.util.spec_from_file_location(
        "_pulseguard_research_physiology", source
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load physiology module: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def extract_pos_physiology(
    video_path: str | Path,
    research_root: str | Path | None = None,
) -> dict[str, Any]:
    """Extract regional POS measurements without treating them as a verdict."""
    root = Path(research_root or (Path.home() / "PulseGuard-Multimodal-Research"))
    source = root / "pulseguard_physiology.py"
    if not source.is_file():
        return _unavailable(f"Research POS extractor not found: {source}")

    path = Path(video_path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return _unavailable("The video could not be reopened for POS analysis.")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()
    duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0

    if fps < MIN_FPS:
        return _unavailable(
            f"POS requires at least {MIN_FPS:.0f} FPS; observed {fps:.2f} FPS."
        )
    if duration < MIN_DURATION_SECONDS:
        return _unavailable(
            f"POS requires at least {MIN_DURATION_SECONDS:.0f} seconds; "
            f"observed {duration:.2f} seconds."
        )

    try:
        extractor = _load_extractor(str(source.resolve()))
    except ModuleNotFoundError as exc:
        return _unavailable(
            f"POS dependency is missing: {exc.name}. "
            "Install the project's requirements in the active Python environment."
        )

    report = extractor.extract_video(path)
    source_regions = report.get("regions", {})
    # The research patch groups named "left_cheek"/"right_cheek" are on
    # image-left/image-right respectively; unmirrored image-left is the
    # subject's right cheek. Keep the original extraction unchanged.
    region_mapping = {
        "forehead": "Forehead",
        "right_cheek": "Subject left cheek",
        "left_cheek": "Subject right cheek",
    }
    display_regions = {
        display_name: {
            "source_region": source_name,
            **source_regions.get(source_name, {}),
        }
        for source_name, display_name in region_mapping.items()
        if source_name in source_regions
    }
    usable_regions = [
        name
        for name, value in display_regions.items()
        if value.get("full_video")
    ]
    pos_status = "available" if len(usable_regions) == 3 else "insufficient_signal"
    pos_reason = (
        "All three regional signals passed the research patch-quality gates."
        if len(usable_regions) == 3
        else (
            f"{len(usable_regions)} of 3 regions produced full-video signal "
            "metrics after the research patch-quality gates."
        )
    )

    return {
        **report,
        "status": pos_status,
        "reason": pos_reason,
        "display_regions": display_regions,
        "region_mapping_note": (
            "Research cheek measurements are displayed by subject anatomy for "
            "unmirrored frames; the POS calculations and landmark indices are unchanged."
        ),
        "methods": {
            "GREEN": {
                "status": "unavailable",
                "reason": "No verified GREEN implementation was found in the research workspace.",
            },
            "POS": {
                "status": pos_status,
                "reason": pos_reason,
            },
            "CHROM": {
                "status": "unavailable",
                "reason": "No verified CHROM implementation was found in the research workspace.",
            },
        },
        "verdict_influence": "supporting measurements only; no effect on the visual-only verdict",
    }
