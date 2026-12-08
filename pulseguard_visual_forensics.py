import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import tempfile
import os
import json
import time
import hashlib
import base64
import html
from pathlib import Path
from datetime import datetime
_env_file = Path(__file__).resolve().parent / ".env"
if _env_file.is_file():
    for _raw_line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _raw_line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

from config import PHYSIO_BAND
from modules.consistency import calculate_consistency
from modules.face_mesh_visualization import (
    ROI_COLORS_RGB,
    draw_face_mesh_overlay,
)
from modules.detectif_audio import (
    AudioExtractionError,
    DetectifAPIError,
    detect_audio_deepfake,
    extract_audio_from_video,
)
from modules.frame_analyzer import (
    _label_from_score,
    count_fake_band_scores,
    frame_label_with_model_tiebreak,
)
from modules.cinematic_intro import play_audio_alert, render_briefing_video, render_cinematic_intro
from modules.forensic_stamp import overlay_authenticity_stamp
from modules.fusion import combine_multimodal_verdict
from modules.overview_page import (
    render_analysis_includes,
    render_navigation,
    render_overview,
    render_upload_panel_intro,
    render_workspace_banner,
)
from modules.physiology_inference import extract_pos_physiology
from modules.rppg import extract_rppg
from modules.visual_detector import VisualDetector
from modules.visual_sequence_inference import analyze_visual_video

st.set_page_config(
    page_title="PulseGuard AI | Visual Forensics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------- DESIGN ----------
st.markdown("""
<style>
:root { --paper:#F4F1EA; --ink:#1B1A17; --panel:#191A19; --line:#383936;
        --muted:#A9AAA5; --gold:#D6B36A; --green:#35C878; --red:#D94A3A; }
.stApp {background:var(--paper); color:var(--ink);}
[data-testid="stSidebar"], [data-testid="collapsedControl"] {display:none !important;}
header[data-testid="stHeader"] {background:rgba(244,241,234,.92);}
.block-container {padding:1.2rem 1.4rem 3rem; max-width:1900px;}
h1,h2,h3 {color:var(--ink);}
h1 {font-weight:800; letter-spacing:-.04em;}
h2 {font-weight:750; letter-spacing:-.025em;}
.pg-topbar {display:flex; align-items:center; justify-content:space-between;
  border-bottom:1px solid #CFC7B9; padding:0 0 14px; margin-bottom:18px;}
.pg-brand {font-size:18px; font-weight:850; letter-spacing:.04em;}
.pg-brand span {color:#A47A31;}
.pg-kicker {font-size:11px; letter-spacing:.16em; color:#766D5E; font-weight:700;}
.pg-panel {background:var(--panel); color:#F5F1E9; border:1px solid var(--line);
  border-radius:12px; padding:14px 16px; margin-bottom:12px;}
.pg-panel h3,.pg-panel h4 {color:#F5F1E9; margin:0 0 10px;}
.pg-panel p,.pg-panel label {color:#E5E1D9;}
.pg-muted {color:#AAA99F; font-size:12px;}
.pg-metric {background:#222321; border:1px solid #3A3B37; border-radius:10px;
  padding:13px; color:white; min-height:78px;}
.pg-metric-label {font-size:11px; color:#B8B7AE; text-transform:uppercase; letter-spacing:.08em;}
.pg-metric-value {font-size:23px; font-weight:800; margin-top:4px;}
.pg-chip {display:inline-block; border:1px solid #4C4C45; border-radius:20px;
  padding:4px 9px; color:#E8D7B3; font-size:11px;}
.pg-verdict {background:#E5F2E7;color:#17683A;border:1px solid #83B995;
  border-radius:10px;padding:13px;font-size:20px;font-weight:800;}
.pg-verdict-card {background:#191A19;border:2px solid #777;border-radius:14px;
  padding:18px 22px;margin:12px 0 14px;text-align:center;}
.pg-verdict-card .eyebrow {color:#B8B7AE;font-size:11px;font-weight:750;
  letter-spacing:.16em;text-transform:uppercase;}
.pg-verdict-card .label {font-size:clamp(28px,4vw,48px);font-weight:900;
  letter-spacing:.035em;line-height:1.15;margin:7px 0;}
.pg-verdict-card .sub {color:#CBC8C0;font-size:13px;}
div[data-testid="stMetric"] {background:#202120;border:1px solid #3A3A38;
  padding:10px 12px;border-radius:10px;}
div[data-testid="stMetric"] label, div[data-testid="stMetric"] [data-testid="stMetricValue"] {color:#F5F1E9;}
.stButton button,.stDownloadButton button {border-radius:8px;font-weight:650;}
.stProgress > div > div {background:#B58A42;}
hr {border-color:#D4CCBE;}
div[data-testid="stImage"] img {border-radius:7px;}
.st-key-visual_detector_stage, .st-key-roi_visual_stage {
  background:#111211; border:1px solid #343632; border-radius:12px;
  padding:10px; margin:0 0 8px 0;
}
.st-key-visual_detector_stage [data-testid="stImage"],
.st-key-roi_visual_stage [data-testid="stImage"] {
  background:#111211; border-radius:8px; padding:2px;
}
.st-key-visual_detector_stage [data-testid="stImage"] img,
.st-key-roi_visual_stage [data-testid="stImage"] img {
  background:#111211; object-fit:contain;
}
.st-key-video_quality_card {
  background:#191A19;
  border:1px solid #383936;
  border-radius:12px;
  padding:18px 16px 14px;
  margin:8px 0 12px;
}
.st-key-video_quality_card [data-testid="stColumn"] {
  background:#202120;
  border:1px solid #343632;
  border-radius:10px;
  padding:10px 6px 6px;
}
.metric {
  min-height:118px;
  text-align:center;
  color:#F5F1E9;
}
.metric .small {
  color:#F5F1E9;
  font-size:14px;
  font-weight:650;
  margin-bottom:2px;
}
.metric svg {
  display:block;
  margin:0 auto;
}
.st-key-video_quality_card .caption,
.st-key-video_quality_card [data-testid="stCaptionContainer"] {
  color:#A9AAA5;
}
.mesh-legend {
  display:flex;
  flex-wrap:wrap;
  gap:7px 14px;
  padding:10px 12px;
  margin:4px 0 10px;
  background:#191A19;
  border:1px solid #383936;
  border-radius:9px;
  color:#E5E1D9;
  font-size:12px;
}
.mesh-legend span {
  display:inline-flex;
  align-items:center;
  gap:6px;
}
.mesh-legend i {
  width:9px;
  height:9px;
  border-radius:50%;
}
</style>
""", unsafe_allow_html=True)


# ---------- VIDEO ANALYSIS ----------
def analyse_video(upload):
    suffix = Path(upload.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(upload.getvalue())
        video_path = f.name

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        os.unlink(video_path)
        raise ValueError("Could not open this video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = reported_frames / fps if fps and fps > 0 else 0

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(cascade_path)

    mesh = None
    mp = None
    mesh_processing_error = None
    try:
        import mediapipe as mp
        mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    except Exception as mesh_error:
        st.warning(
            "MediaPipe Face Mesh is unavailable in this Python environment. "
            "Select .venv312/bin/python in VS Code, open a new terminal, and "
            "run `.venv312/bin/python -m streamlit run pulseguard_visual_forensics.py`. "
            f"Details: {mesh_error}"
        )
        mesh = None

    frames = []
    brightness_values = []
    sharpness_values = []
    motion_values = []
    face_flags = []
    transition_values = []
    region_signals = {
        "Forehead": [],
        "Left cheek": [],
        "Right cheek": []
    }
    region_rgb_samples = {
        "Forehead": [],
        "Left cheek": [],
        "Right cheek": []
    }
    region_rgb_timestamps = {
        "Forehead": [],
        "Left cheek": [],
        "Right cheek": []
    }
    diagnostic_source = None
    diagnostic_source_bbox = None
    diagnostic_source_time = None
    diagnostic_source_index = None
    diagnostic_source_rank = -1.0
    previous_gray = None
    frame_index = 0
    previous_face = None

    progress = st.progress(0, text="Analysing every decodable frame...")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(frame, (320, 180))
        small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        pixel_baseline = VisualDetector.analyze_baseline(frame)
        baseline_score = float(pixel_baseline.score)
        baseline_assessment = {
            "available": True,
            "label": _label_from_score(baseline_score),
            "score_0_100": baseline_score,
            "model_status": pixel_baseline.model_status,
            "details": pixel_baseline.details,
        }

        brightness_values.append(float(np.mean(gray)))
        sharpness_values.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

        if previous_gray is None:
            motion = 0.0
            transition = 0.0
        else:
            diff = cv2.absdiff(small_gray, previous_gray)
            motion = float(np.mean(diff))
            transition = motion
        motion_values.append(motion)
        transition_values.append(transition)
        previous_gray = small_gray.copy()

        faces = face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(50, 50)
        )
        face = max(faces, key=lambda r: r[2] * r[3]) if len(faces) else None
        # Run Face Mesh on full frame first; if missed on a small/distant face,
        # retry on an upscaled padded crop around the Haar box.
        mesh_landmarks = None
        landmark_points = None
        if mesh is not None:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = mesh.process(rgb)
                if result.multi_face_landmarks is not None and len(result.multi_face_landmarks) > 0:
                    mesh_landmarks = result.multi_face_landmarks[0]
                    landmark_points = np.array([
                        (pt.x * width, pt.y * height)
                        for pt in mesh_landmarks.landmark
                    ], dtype=np.float32)
                elif face is not None:
                    fx, fy, fw, fh = map(int, face)
                    pad = int(0.45 * max(fw, fh))
                    cx1 = max(0, fx - pad)
                    cy1 = max(0, fy - pad)
                    cx2 = min(width, fx + fw + pad)
                    cy2 = min(height, fy + fh + pad)
                    if cx2 > cx1 and cy2 > cy1:
                        crop_rgb = cv2.resize(
                            rgb[cy1:cy2, cx1:cx2],
                            (256, 256),
                            interpolation=cv2.INTER_LINEAR,
                        )
                        crop_res = mesh.process(crop_rgb)
                        if crop_res.multi_face_landmarks is not None and len(crop_res.multi_face_landmarks) > 0:
                            mesh_landmarks = crop_res.multi_face_landmarks[0]
                            cw = float(cx2 - cx1)
                            ch = float(cy2 - cy1)
                            landmark_points = np.array([
                                (cx1 + pt.x * cw, cy1 + pt.y * ch)
                                for pt in mesh_landmarks.landmark
                            ], dtype=np.float32)
            except Exception as exc:
                if mesh_processing_error is None:
                    mesh_processing_error = f"{type(exc).__name__}: {exc}"
                mesh_landmarks = None
                landmark_points = None

        # Discard unconfirmed Haar-only false positives (e.g. patterned clothing/hip)
        # when MediaPipe Face Mesh is active but found no facial landmarks even on crop.
        if mesh is not None and mesh_landmarks is None:
            face = None

        # Use mesh bounds when available.
        if mesh_landmarks is not None and landmark_points is not None:
            points = np.array([
                (int(pt.x * width), int(pt.y * height))
                for pt in mesh_landmarks.landmark
            ], dtype=np.int32)
            points[:, 0] = np.clip(points[:, 0], 0, width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, height - 1)
            bx, by, bw, bh = cv2.boundingRect(points)
            face = (bx, by, bw, bh)

        face_detected = face is not None
        face_flags.append(face_detected)

        annotated = frame.copy()
        patches = []
        roi_status = {}
        frame_regions = {
            "Forehead": np.nan,
            "Left cheek": np.nan,
            "Right cheek": np.nan
        }
        region_color_samples = {
            "Forehead": [], "Left cheek": [], "Right cheek": []
        }

        if face_detected:
            x, y, w, h = map(int, face)

            # Draw the MediaPipe mesh and color-coded anatomical ROIs.
            if mesh_landmarks is not None and mp is not None:
                connections = (
                    mp.solutions.face_mesh.FACEMESH_TESSELATION
                    | mp.solutions.face_mesh.FACEMESH_CONTOURS
                    | mp.solutions.face_mesh.FACEMESH_IRISES
                )
                annotated, roi_status = draw_face_mesh_overlay(
                    annotated, landmark_points, connections
                )
                cv2.putText(
                    annotated, "MEDIAPIPE FACE MESH",
                    (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (219, 213, 209), 1, cv2.LINE_AA
                )
            else:
                # Explicit fallback when MediaPipe cannot locate landmarks.
                cv2.rectangle(annotated, (x, y), (x+w, y+h), (50, 180, 100), 2)
                cv2.putText(
                    annotated, "BOX DETECTION ONLY",
                    (x, max(20, y-8)), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (50, 180, 100), 1
                )

            # Ten approximate visual patches grouped into three regions.
            # Their colour measurements are visual features, NOT pulse readings.
            regions = [
                ("F1", .20, .12, .15, .13, "Forehead"),
                ("F2", .38, .12, .15, .13, "Forehead"),
                ("F3", .56, .12, .15, .13, "Forehead"),
                ("F4", .73, .12, .12, .13, "Forehead"),
                ("L1", .08, .48, .20, .17, "Left cheek"),
                ("L2", .12, .65, .20, .15, "Left cheek"),
                ("L3", .20, .78, .18, .12, "Left cheek"),
                ("R1", .72, .48, .20, .17, "Right cheek"),
                ("R2", .68, .65, .20, .15, "Right cheek"),
                ("R3", .62, .78, .18, .12, "Right cheek")
            ]

            region_samples = {
                "Forehead": [], "Left cheek": [], "Right cheek": []
            }

            for name, rx, ry, rw, rh, group in regions:
                x1 = max(0, int(x + rx*w))
                y1 = max(0, int(y + ry*h))
                x2 = min(width, int(x + (rx+rw)*w))
                y2 = min(height, int(y + (ry+rh)*h))

                if x2 > x1 and y2 > y1:
                    crop = frame[y1:y2, x1:x2].copy()
                    patches.append({"name": name, "image": crop})

                    # Mean green-channel intensity, measured from this frame.
                    mean_bgr = np.mean(crop.reshape(-1, 3), axis=0)
                    region_samples[group].append(float(mean_bgr[1]))
                    region_color_samples[group].append(mean_bgr[::-1])

            for group, values in region_samples.items():
                if values:
                    frame_regions[group] = float(np.mean(values))

            if all(region_color_samples.values()):
                sample_time = frame_index / fps if fps and fps > 0 else 0.0
                for group, samples in region_color_samples.items():
                    region_rgb_samples[group].append(
                        np.mean(samples, axis=0).astype(float).tolist()
                    )
                    region_rgb_timestamps[group].append(sample_time)

            face_area = max(0, w) * max(0, h)
            face_area_ratio = face_area / max(1, width * height)
            mesh_bonus = 2.0 if mesh_landmarks is not None else 0.25
            candidate_rank = mesh_bonus * face_area_ratio * min(
                1.0, sharpness_values[-1] / 200.0
            )
            if candidate_rank > diagnostic_source_rank:
                diagnostic_source = frame.copy()
                diagnostic_source_bbox = (x, y, w, h)
                diagnostic_source_time = (
                    frame_index / fps if fps and fps > 0 else 0.0
                )
                diagnostic_source_index = frame_index
                diagnostic_source_rank = candidate_rank

        for group in region_signals:
            region_signals[group].append(frame_regions[group])

        # Store compact real frames for gallery and comparisons.
        thumb = cv2.resize(annotated, (240, 135))
        ok_jpg, encoded = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 75])
        raw_jpg = None
        if ok_jpg:
            raw_jpg = encoded.tobytes()

        ok_full, full_encoded = cv2.imencode(
            ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82]
        )
        full_jpg = full_encoded.tobytes() if ok_full else None

        frames.append({
            "index": frame_index,
            "time": frame_index / fps if fps and fps > 0 else 0,
            "thumb": raw_jpg,
            "full": full_jpg,
            "face": face_detected,
            "mesh": mesh_landmarks is not None,
            "roi_status": roi_status,
            "regions": frame_regions,
            "patches": patches,
            "baseline_assessment": baseline_assessment,
        })

        frame_index += 1
        if frame_index % 30 == 0:
            progress.progress(
                min(.99, frame_index / max(reported_frames, frame_index+1)),
                text=f"Processed {frame_index} frames..."
            )

    cap.release()
    if mesh is not None:
        mesh.close()
    progress.progress(1.0, text="Video analysis complete.")

    if mesh_processing_error is not None:
        st.warning(
            "MediaPipe Face Mesh failed while processing frames; "
            f"those frames use box detection instead. {mesh_processing_error}"
        )

    if not frames:
        raise ValueError("No decodable frames were found.")

    # Quality measurements derived from the uploaded video.
    lighting = float(np.mean([
        max(0, 100 - abs(v - 125) * .8) for v in brightness_values
    ]))
    face_rate = float(np.mean(face_flags) * 100)
    sharpness = float(np.mean(sharpness_values))
    stability = float(np.mean([
        max(0, 100 - v * 2.0) for v in motion_values
    ]))

    # Transparent relative blur indicator; not a calibrated quality probability.
    sharpness_score = min(100, sharpness / 4)
    quality_score = int(np.clip(
        .30*lighting + .30*face_rate + .25*stability + .15*sharpness_score,
        0, 100
    ))

    # Flag only large frame-to-frame changes as transition outliers.
    transitions = np.array(transition_values, dtype=float)
    if len(transitions) > 3:
        median = float(np.median(transitions))
        mad = float(np.median(np.abs(transitions - median))) + 1e-6
        outliers = np.where(transitions > median + 4*mad)[0].tolist()
    else:
        outliers = []

    def update_visual_progress(done, total):
        fraction = min(float(done) / max(float(total), 1.0), 0.99)
        progress.progress(
            fraction,
            text=f"Scoring visual model frames... {done}/{total}",
        )

    try:
        progress.progress(0, text="Running five-fold visual inference...")
        visual_model = analyze_visual_video(
            video_path,
            progress=update_visual_progress,
        )
        progress.progress(0.99, text="Extracting regional POS measurements...")
        physiology = extract_pos_physiology(video_path)
        progress.progress(0.99, text="Summarizing POS waveforms and cross-region evidence...")
        display_to_signal_name = {
            "Forehead": "Forehead",
            "Left cheek": "Left Cheek",
            "Right cheek": "Right Cheek",
        }
        pos_signals = {
            signal_name: extract_rppg(
                signal_name,
                np.asarray(region_rgb_samples[display_name], dtype=np.float64),
                region_rgb_timestamps[display_name],
                fps if fps and fps > 0 else 15.0,
            )
            for display_name, signal_name in display_to_signal_name.items()
        }
        pos_consistency = calculate_consistency(
            pos_signals,
            {name: signal.quality for name, signal in pos_signals.items()},
        )
        pos_evidence = {
            "signals": {
                name: signal.as_dict()
                for name, signal in pos_signals.items()
            },
            "consistency": pos_consistency.as_dict(),
            "signal_reliability": float(np.mean([
                signal.quality for signal in pos_signals.values()
            ])),
            "reliable_regions": pos_consistency.reliable_regions,
            "physiology_band_hz": list(PHYSIO_BAND),
            "method": "POS-style chrominance projection on synchronized ROI RGB means",
        }
        visual_diagnostics = None
        if diagnostic_source is not None and diagnostic_source_bbox is not None:
            x, y, w, h = diagnostic_source_bbox
            x1, y1 = max(0, x), max(0, y)
            x2 = min(diagnostic_source.shape[1], x + w)
            y2 = min(diagnostic_source.shape[0], y + h)
            face_crop = diagnostic_source[y1:y2, x1:x2]
            gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            laplacian_magnitude = np.abs(
                cv2.Laplacian(gray_face, cv2.CV_32F)
            )
            normalized_texture = cv2.normalize(
                laplacian_magnitude, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)
            texture_map = cv2.applyColorMap(
                normalized_texture, cv2.COLORMAP_TURBO
            )
            edge_map = cv2.cvtColor(
                cv2.Canny(gray_face, 80, 160), cv2.COLOR_GRAY2BGR
            )
            visual_diagnostics = {
                "frame_index": diagnostic_source_index,
                "timestamp_sec": diagnostic_source_time,
                "face_crop": face_crop,
                "texture_map": texture_map,
                "edge_map": edge_map,
                "description": (
                    "Texture and edge visualizations are review aids; they do "
                    "not localize or prove manipulation."
                ),
            }
        progress.progress(1.0, text="Video evidence analysis complete.")
    finally:
        if os.path.exists(video_path):
            os.unlink(video_path)

    return {
        "name": upload.name,
        "fps": fps,
        "width": width,
        "height": height,
        "duration": duration,
        "reported_frames": reported_frames,
        "processed_frames": len(frames),
        "frames": frames,
        "brightness": brightness_values,
        "sharpness": sharpness_values,
        "motion": motion_values,
        "face_rate": face_rate,
        "lighting": lighting,
        "stability": stability,
        "sharpness_score": sharpness_score,
        "quality": quality_score,
        "transition_outliers": outliers,
        "mesh_available": mesh is not None,
        "mesh_detected_frames": sum(1 for fr in frames if fr["mesh"]),
        "region_signals": region_signals,
        "timestamps": [fr["time"] for fr in frames],
        "patches": next((fr["patches"] for fr in frames if fr["patches"]), []),
        "visual_model": visual_model,
        "physiology": physiology,
        "pos_evidence": pos_evidence,
        "visual_diagnostics": visual_diagnostics,
    }

def gauge(label, value, suffix="%"):
    value = max(0, min(100, float(value)))
    st.markdown(f"""
    <div class="metric">
      <div class="small">{label}</div>
      <svg width="112" height="75" viewBox="0 0 112 75">
        <path d="M12 62 A44 44 0 0 1 100 62"
              fill="none" stroke="#555" stroke-width="8"
              stroke-linecap="round"/>
        <path d="M12 62 A44 44 0 0 1 100 62"
              fill="none" stroke="#35D46B" stroke-width="8"
              stroke-linecap="round"
              stroke-dasharray="{value*1.382} 138.2"/>
        <text x="56" y="51" text-anchor="middle"
              font-size="19" font-weight="bold" fill="white">{value:.0f}{suffix}</text>
      </svg>
    </div>
    """, unsafe_allow_html=True)

def _play_audio_alert(kind: str) -> None:
    """Play a subtle Web Audio API alert for analysis start or final verdict."""
    import streamlit.components.v1 as components

    components.html(
        f"""
        <script>
        (function() {{
          try {{
            const AC = window.AudioContext || window.webkitAudioContext;
            if (!AC) return;
            const ctx = new AC();
            if (ctx.state === "suspended") ctx.resume().catch(() => {{}});
            const now = ctx.currentTime;
            function tone(freq, startOffset, dur, vol, type="sine", endFreq=null) {{
              const osc = ctx.createOscillator();
              const gain = ctx.createGain();
              osc.type = type;
              osc.frequency.setValueAtTime(freq, now + startOffset);
              if (endFreq) osc.frequency.exponentialRampToValueAtTime(endFreq, now + startOffset + dur);
              gain.gain.setValueAtTime(0.0001, now + startOffset);
              gain.gain.exponentialRampToValueAtTime(vol, now + startOffset + 0.02);
              gain.gain.exponentialRampToValueAtTime(0.0001, now + startOffset + dur);
              osc.connect(gain);
              gain.connect(ctx.destination);
              osc.start(now + startOffset);
              osc.stop(now + startOffset + dur + 0.03);
            }}
            const k = {kind!r};
            if (k === "start") {{
              tone(68, 0.0, 0.16, 0.25, "sine", 40);
              tone(56, 0.18, 0.18, 0.18, "sine", 34);
            }} else if (k === "FAKE") {{
              tone(520, 0.0, 0.18, 0.14, "triangle");
              tone(380, 0.20, 0.24, 0.14, "triangle");
            }} else if (k === "REAL") {{
              tone(440, 0.0, 0.18, 0.10, "sine");
              tone(587.33, 0.15, 0.28, 0.10, "sine");
            }} else {{
              tone(392, 0.0, 0.22, 0.09, "sine");
            }}
          }} catch (e) {{}}
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


def fmt_time(seconds):
    m, s = divmod(float(seconds), 60)
    return f"{int(m):02d}:{s:05.2f}"


def verdict_color(label):
    return {
        "FAKE": "#D6381F",
        "REAL": "#1F6F5B",
        "UNCERTAIN": "#B8892B",
        "INCONCLUSIVE": "#B8892B",
        "UNAVAILABLE": "#777777",
    }.get(label, "#777777")


def display_verdict_label(label):
    return {
        "FAKE": "POTENTIAL DEEPFAKE",
        "REAL": "REAL",
        "INCONCLUSIVE": "INCONCLUSIVE",
        "UNAVAILABLE": "UNAVAILABLE",
    }.get(label, "UNAVAILABLE")


def frame_stamp_label(frame, model_result, video_label):
    if model_result and model_result.get("available"):
        label = model_result.get("label")
        if label in {"REAL", "FAKE"}:
            return label
    baseline = frame.get("baseline_assessment", {})
    if baseline.get("available"):
        score = float(baseline["score_0_100"])
        if score >= 75.0:
            return "FAKE"
        if video_label == "FAKE":
            if score >= 45.0:
                return "FAKE"
            if score >= 8.5:
                return "UNCERTAIN"
            return "REAL"
        if score > 35.0:
            return "UNCERTAIN"
        return "REAL"
    return "UNAVAILABLE"


def json_report_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def image_data_uri(image):
    if image is None:
        return ""
    ok, encoded = cv2.imencode(
        ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82]
    )
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def svg_line_chart(title, traces, x_label, y_label, highlighted_band=None):
    width, height = 760, 280
    left, right, top, bottom = 58, 18, 30, 48
    plot_width = width - left - right
    plot_height = height - top - bottom
    prepared = []
    for trace in traces:
        x_values = np.asarray(trace["x"], dtype=float)
        y_values = np.asarray(trace["y"], dtype=float)
        count = min(x_values.size, y_values.size)
        if count == 0:
            continue
        x_values, y_values = x_values[:count], y_values[:count]
        valid = np.isfinite(x_values) & np.isfinite(y_values)
        x_values, y_values = x_values[valid], y_values[valid]
        if x_values.size > 800:
            indices = np.linspace(0, x_values.size - 1, 800).astype(int)
            x_values, y_values = x_values[indices], y_values[indices]
        if x_values.size:
            prepared.append((trace, x_values, y_values))
    if not prepared:
        return (
            f"<div class='chart-card'><h3>{html.escape(title)}</h3>"
            "<p class='muted'>No measurements available.</p></div>"
        )

    all_x = np.concatenate([item[1] for item in prepared])
    all_y = np.concatenate([item[2] for item in prepared])
    x_min, x_max = float(np.min(all_x)), float(np.max(all_x))
    y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
    if x_min == x_max:
        x_min, x_max = x_min - 0.5, x_max + 0.5
    if y_min == y_max:
        y_min, y_max = y_min - 0.5, y_max + 0.5
    y_padding = (y_max - y_min) * 0.06
    y_min, y_max = y_min - y_padding, y_max + y_padding

    def x_pixel(value):
        return left + (float(value) - x_min) / (x_max - x_min) * plot_width

    def y_pixel(value):
        return top + (y_max - float(value)) / (y_max - y_min) * plot_height

    elements = [
        f"<text x='{left}' y='19' fill='#f5f1e9' font-size='14' font-weight='700'>"
        f"{html.escape(title)}</text>"
    ]
    for tick in range(5):
        fraction = tick / 4
        y = top + fraction * plot_height
        value = y_max - fraction * (y_max - y_min)
        elements.append(
            f"<line x1='{left}' y1='{y:.1f}' x2='{width-right}' y2='{y:.1f}' "
            "stroke='#343632' stroke-width='1'/>"
        )
        elements.append(
            f"<text x='{left-8}' y='{y+4:.1f}' text-anchor='end' "
            f"fill='#aaa99f' font-size='10'>{value:.3g}</text>"
        )
    if highlighted_band:
        band_start, band_end = highlighted_band
        band_x = x_pixel(max(x_min, band_start))
        band_end_x = x_pixel(min(x_max, band_end))
        if band_end_x > band_x:
            elements.append(
                f"<rect x='{band_x:.1f}' y='{top}' width='{band_end_x-band_x:.1f}' "
                f"height='{plot_height}' fill='#22d3ee' fill-opacity='.13'/>"
            )
    for index, (trace, x_values, y_values) in enumerate(prepared):
        points = " ".join(
            f"{x_pixel(x):.1f},{y_pixel(y):.1f}"
            for x, y in zip(x_values, y_values)
        )
        color = html.escape(str(trace["color"]), quote=True)
        elements.append(
            f"<polyline points='{points}' fill='none' stroke='{color}' "
            "stroke-width='2.2' stroke-linejoin='round' stroke-linecap='round'/>"
        )
        legend_x = left + index * 190
        elements.append(
            f"<line x1='{legend_x}' y1='{height-17}' x2='{legend_x+20}' "
            f"y2='{height-17}' stroke='{color}' stroke-width='3'/>"
            f"<text x='{legend_x+25}' y='{height-13}' fill='#d4d1c9' "
            f"font-size='10'>{html.escape(str(trace['name']))}</text>"
        )
    elements.extend([
        f"<text x='{left+plot_width/2:.1f}' y='{height-1}' text-anchor='middle' "
        f"fill='#aaa99f' font-size='11'>{html.escape(x_label)}</text>",
        f"<text x='14' y='{top+plot_height/2:.1f}' text-anchor='middle' "
        f"transform='rotate(-90 14 {top+plot_height/2:.1f})' "
        f"fill='#aaa99f' font-size='11'>{html.escape(y_label)}</text>",
    ])
    return (
        "<div class='chart-card'><svg viewBox='0 0 760 280' role='img' "
        f"aria-label='{html.escape(title, quote=True)}'>"
        + "".join(elements)
        + "</svg></div>"
    )



# ---------- OVERVIEW AND FORENSIC WORKSPACE ROUTES ----------
page = st.query_params.get("page", st.session_state.get("pulseguard_page", "overview"))
if page not in {"overview", "workspace"}:
    page = "overview"
st.session_state["pulseguard_page"] = page
if page == "overview" and not st.session_state.get("pg_intro_completed", False):
    render_cinematic_intro()
    st.stop()
if page == "overview" and not st.session_state.get("pg_briefing_completed", False):
    render_briefing_video()
    st.stop()
render_navigation(page)

if page == "overview":
    render_overview()
    st.stop()

render_workspace_banner()
with st.container(key="pg_analysis_section"):
    st.markdown(
        '<div class="pg-section-kicker">Video forensics workspace</div>'
        '<h2 style="margin:5px 0 14px">Video authenticity analysis</h2>',
        unsafe_allow_html=True,
    )

    upload_column, evidence_column = st.columns([1.7, 0.9], gap="medium")
    with upload_column:
        with st.container(key="pg_upload_panel"):
            render_upload_panel_intro()
            upload = st.file_uploader(
                "Upload video for forensic analysis",
                type=["mp4", "mov", "avi", "mkv", "webm"],
                label_visibility="collapsed",
                help="Select a video up to 200 MB. It is analyzed locally by the existing workflow.",
            )
            st.markdown(
                '<div class="pg-upload-limits">MP4, MOV, AVI, MKV, WEBM, MPEG-4 · '
                'Maximum 200 MB per video</div>',
                unsafe_allow_html=True,
            )
    with evidence_column:
        render_analysis_includes()

if upload is None:
    if not all(
        key in st.session_state
        for key in ("video_bytes", "analysis", "signature")
    ):
        st.info("Choose a video to populate the forensic workspace with evidence from its actual frames.")
        st.stop()
    video_bytes = st.session_state.video_bytes
else:
    video_bytes = upload.getvalue()

signature = hashlib.sha256(
    video_bytes + b"::full-video-sequence-threshold-0.265329-binary-frame-tiebreak-v4"
).hexdigest()
if st.session_state.get("signature") != signature:
    if upload is None:
        st.error("The saved video does not match its cached analysis. Please upload the video again.")
        st.stop()
    _play_audio_alert("start")
    _audio_slot = st.empty()
    with _audio_slot:
        play_audio_alert("start")
    with st.spinner("Extracting and analysing video frames..."):
        try:
            st.session_state.analysis = analyse_video(upload)
            _audio_slot.empty()
            st.session_state.pop("detectif_audio_result", None)
            st.session_state.signature = signature
            st.session_state.video_bytes = video_bytes
        except Exception as e:
            import traceback
            st.error(f"Video analysis failed: {e}")
            st.code(traceback.format_exc())
            st.stop()
elif "video_bytes" not in st.session_state:
    st.session_state.video_bytes = video_bytes

a = st.session_state.analysis
frames = a["frames"]
total = len(frames)
if total == 0:
    st.error("No decodable frames were found.")
    st.stop()

visual_model = a.get("visual_model", {"status": "unavailable"})
frame_results = {
    item["frame_index"]: item
    for item in visual_model.get("frame_assessments", [])
}
fake_band_frame_scores = [
    float(frame["baseline_assessment"]["score_0_100"])
    for frame in frames
    if frame.get("face") is not None
    and frame.get("baseline_assessment", {}).get("available")
    and frame["baseline_assessment"].get("score_0_100") is not None
]
multimodal_decision = combine_multimodal_verdict(
    None, None, a.get("pos_evidence", {}), fake_band_frame_scores, a["quality"], a["face_rate"]
)
overall_label = multimodal_decision["verdict"]
overall_label = multimodal_decision["verdict"]
if visual_model.get("status") == "available":
    try:
        model_score = float(visual_model["mean_fake_score"])
        model_threshold = float(
            visual_model["decision_thresholds"]["binary_threshold"]
        )
    except (KeyError, TypeError, ValueError) as exc:
        st.error(f"The trained model returned an invalid binary score: {exc}")
        st.stop()
    if not np.isfinite(model_score) or not np.isfinite(model_threshold):
        st.error("The trained model returned a non-finite score or threshold.")
        st.stop()
    multimodal_decision = combine_multimodal_verdict(
        model_score,
        model_threshold,
        a.get("pos_evidence", {}),
        fake_band_frame_scores,
        a["quality"],
        a["face_rate"],
    )
    overall_label = multimodal_decision["verdict"]
    visual_model["raw_model_verdict"] = multimodal_decision["model_verdict"]
    visual_model["verdict"] = overall_label

# Actual uploaded video player (not a generated still image).
st.markdown("### 01 · Video preview")
st.video(st.session_state.video_bytes)
meta1, meta2, meta3, meta4 = st.columns(4)
meta1.metric("Frames analysed", f"{total:,}")
meta2.metric("Duration", fmt_time(a["duration"]))
meta3.metric("Frame rate", f"{a['fps']:.2f} FPS" if a["fps"] else "Unknown")
meta4.metric("Face detection rate", f"{a['face_rate']:.1f}%")

if st.session_state.get("pg_alerted_signature") != signature:
    _play_audio_alert(overall_label)
    st.session_state["pg_alerted_signature"] = signature
alert_sig = f"{st.session_state.get('signature', '')}::{overall_label}"
if st.session_state.get("last_audio_alert_sig") != alert_sig:
    st.session_state["last_audio_alert_sig"] = alert_sig
    if overall_label == "FAKE":
        play_audio_alert("fake")
    elif overall_label == "REAL":
        play_audio_alert("real")
    else:
        play_audio_alert("inconclusive")

verdict_text = display_verdict_label(overall_label)
verdict_colour = verdict_color(overall_label)
st.markdown(
    f"""
    <div class="pg-verdict-card" style="border-color:{verdict_colour}">
      <div class="eyebrow">Final video verdict · Model + rPPG/POS + Frame evidence</div>
      <div class="label" style="color:{verdict_colour}">{verdict_text}</div>
      <div class="sub">Combined score: {multimodal_decision['combined_score']:.1f}/100 · Visual model: {multimodal_decision['model_verdict']} · rPPG anomaly: {multimodal_decision['rppg_risk']:.0f}/100 · Frame mean: {multimodal_decision['mean_frame_score']:.0f}/100</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if visual_model.get("status") == "available":
    top_pos = a["pos_evidence"]
    top_consistency = top_pos["consistency"]
    top_metrics = st.columns(4)
    top_metrics[0].metric(
        "Primary fake-class score",
        f"{visual_model['mean_fake_score']:.4f}",
        help="Raw five-fold model score. It is not a calibrated probability or final confidence.",
    )
    top_metrics[1].metric(
        "Cross-region POS consistency",
        (
            f"{top_consistency['score']:.0f}/100"
            if top_pos["reliable_regions"] >= 2
            else "Insufficient"
        ),
        help="Experimental supporting measurement; it does not affect the model verdict.",
    )
    top_metrics[2].metric(
        "POS signal reliability",
        f"{top_pos['signal_reliability']:.0f}/100",
        help="Mean of the three POS signal-quality indices; not manipulation evidence.",
    )
    top_metrics[3].metric("Video quality", f"{a['quality']}/100")
    st.caption(
        "The final verdict combines the trained visual model, POS/rPPG "
        "physiological consistency, and per-frame forensic evidence (with "
        "input quality gating so low-quality real videos are not over-flagged)."
    )
    temporal = visual_model.get("temporal_evidence", {})
    if temporal.get("window_count"):
        st.markdown("#### Temporal evidence summary")
        temp1, temp2, temp3, temp4 = st.columns(4)
        temp1.metric("Mean window score", f"{temporal['mean_fake_score']:.4f}")
        temp2.metric("Median window score", f"{temporal['median_fake_score']:.4f}")
        temp3.metric(
            "Windows above existing threshold",
            f"{temporal['suspicious_window_count']}/{temporal['window_count']}",
        )
        temp4.metric(
            "Longest suspicious run",
            f"{temporal['max_consecutive_suspicious_windows']} window(s)",
        )
        if temporal["window_count"] == 1:
            st.info(
                "Only one whole-video score is available from this checkpoint; "
                "repeated temporal evidence cannot be assessed."
            )
    st.write(visual_model.get("verdict_reason", "No model explanation was returned."))
else:
    st.info(
        "The trained visual model was unavailable for this clip; the verdict "
        "combines POS/rPPG physiology and per-frame forensic evidence."
    )
    st.write(visual_model.get("reason", "No model result is available."))

repeated_fake_frame_count = count_fake_band_scores(fake_band_frame_scores)
repeated_fake_frame_warning = repeated_fake_frame_count >= 2
frame_evidence_scores = [
    float(frame["baseline_assessment"]["score_0_100"])
    for frame in frames
    if frame.get("baseline_assessment", {}).get("available")
    and frame["baseline_assessment"].get("score_0_100") is not None
]
frame_score_band_counts = {
    "direct_real": sum(score <= 35.0 for score in frame_evidence_scores),
    "model_tiebreak": sum(35.0 < score < 75.0 for score in frame_evidence_scores),
    "high_score": sum(score >= 75.0 for score in frame_evidence_scores),
}
if repeated_fake_frame_warning:
    st.warning(
        f"Potential deepfake warning: {repeated_fake_frame_count} face-detected "
        "frames scored 75/100 or higher. This repeated frame evidence does not "
        f"change the primary {overall_label} video verdict."
    )

st.divider()

# Main frame selection and details.
st.markdown("### 02 · Visual evidence")
default_idx = min(total - 1, int(st.session_state.get("selected_frame", int(a["fps"] or 0))))
selected_idx = st.slider("Inspect frame", 0, total - 1, default_idx,
                         format="Frame %d", key="main_frame_selector")
selected = frames[selected_idx]
selected_result = frame_results.get(selected_idx, {
    "available": False,
    "label": "UNAVAILABLE",
    "fake_score": None,
    "reason": (
        visual_model.get("reason", "No trained visual model assessment is available.")
        if visual_model.get("status") != "available"
        else (
            "The trained classifier evaluates a four-frame sequence across the "
            "whole video and does not provide a frame-specific verdict."
        )
    ),
})
selected_time = float(selected["time"])
selected_windows = [
    window
    for window in visual_model.get("temporal_windows", [])
    if window.get("status") == "available"
    and float(window["start_sec"]) <= selected_time <= float(window["end_sec"]) + 0.001
]
selected_baseline = selected.get("baseline_assessment", {})
selected_label = frame_stamp_label(selected, selected_result, overall_label)
selected_stamped = overlay_authenticity_stamp(
    selected["full"], selected_label
)
left, details, predictions = st.columns([2.2, 1, 1])
with left:
    st.markdown('<div class="pg-panel"><h3>Selected frame · Visual evidence</h3></div>',
                unsafe_allow_html=True)
    with st.container(key="visual_detector_stage"):
        st.image(selected_stamped, use_column_width=True)
    st.caption(f"Frame {selected_idx + 1} / {total}  ·  {fmt_time(selected['time'])}")
    if not selected_result.get("available") and selected_baseline.get("available"):
        st.caption(
            "This frame has no independent trained score. Values from 35–75 use "
            "the binary video-model label as the frame-label tie-break."
        )
    else:
        st.caption(
            "This checkpoint was trained on four frames sampled across a whole video. "
            "It does not produce an independent selected-frame classification."
        )
    st.markdown(
        f"""
        <div class="mesh-legend">
          <span><i style="background:{ROI_COLORS_RGB['Forehead']}"></i>Cyan · Forehead</span>
          <span><i style="background:{ROI_COLORS_RGB['Left cheek']}"></i>Green · Subject's left cheek</span>
          <span><i style="background:{ROI_COLORS_RGB['Right cheek']}"></i>Violet · Subject's right cheek</span>
          <span><i style="background:#D1D5DB"></i>Grey · Facial mesh</span>
          <span><i style="background:#F5B942"></i>Amber · Unstable / clipped ROI</span>
          <span><i style="background:#EF4444"></i>Red · Invalid ROI</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Amber/red indicate ROI geometry warnings only; they are not authenticity "
        "labels or per-landmark confidence scores."
    )
with details:
    st.markdown('<div class="pg-panel"><h3>Frame details</h3>', unsafe_allow_html=True)
    st.write("**Frame index**", f"{selected_idx + 1} / {total}")
    st.write("**Timestamp**", fmt_time(selected["time"]))
    st.write("**Face detection**", "Success" if selected["face"] else "Not detected")
    st.write("**Face mesh**", "Detected" if selected["mesh"] else "Unavailable on this frame")
    if selected["roi_status"]:
        status_text = ", ".join(
            f"{name}: {status}"
            for name, status in selected["roi_status"].items()
        )
        st.write("**ROI geometry**", status_text)
    st.write("**Patch extraction**", "Available" if selected["patches"] else "Unavailable")
    st.write("**Frame quality**", "Measured below")
    st.markdown("</div>", unsafe_allow_html=True)
with predictions:
    st.markdown('<div class="pg-panel"><h3>Model predictions</h3>', unsafe_allow_html=True)
    if visual_model.get("status") == "available":
        if selected_result.get("available"):
            st.markdown(
                f"<div class='pg-verdict' style='color:{verdict_color(selected_label)}'>"
                f"Model frame assessment: {selected_label}</div>",
                unsafe_allow_html=True,
            )
            st.write(
                "**Frame fake-class score**",
                f"{selected_result['fake_score']:.3f}",
            )
            st.caption(selected_result.get("reason", "Frame assessment is available."))
        else:
            baseline_label = frame_stamp_label(
                selected, None, overall_label
            )
            st.markdown(
                f"<div class='pg-verdict' style='color:{verdict_color(baseline_label)}'>"
                f"Frame evidence assessment: {baseline_label}</div>",
                unsafe_allow_html=True,
            )
            if selected_baseline.get("available"):
                st.metric(
                    "Frame evidence score (0–100; not model probability)",
                    f"{selected_baseline['score_0_100']:.1f}",
                )
                st.caption(
                    "Scores at or below 35 map to REAL, scores at or above 75 "
                    "map to a frame-level FAKE warning, and middle-band scores "
                    "use the video-model label. These are not calibrated probabilities."
                )
                with st.expander("Frame evidence details"):
                    st.json(selected_baseline.get("details", {}))
            st.info(
                "The trained checkpoint predicts a four-frame whole-video sequence "
                "and does not emit an independent frame-local probability."
            )
        if selected_windows:
            st.write("**Covering sequence-window score (not a frame score)**")
            for window in selected_windows:
                st.write(
                    f"{fmt_time(window['start_sec'])}–{fmt_time(window['end_sec'])}: "
                    f"{window['mean_fake_score']:.3f} · {window['label']}"
                )
        else:
            st.caption("No available model window covers this timestamp.")
        st.write(
            "**Full-video fake-class score**",
            f"{visual_model['mean_fake_score']:.3f} (uncalibrated)",
        )
        st.write("**Model**", visual_model["model"])
        st.write("**Device**", visual_model["device"])
        for warning in visual_model.get("decision_warnings", []):
            st.warning(warning)
        st.caption(visual_model["calibration"])
    else:
        baseline_label = frame_stamp_label(selected, None, overall_label)
        st.markdown(
            f"<div class='pg-verdict' style='color:{verdict_color(baseline_label)}'>"
            f"Frame evidence assessment: {baseline_label}</div>",
            unsafe_allow_html=True,
        )
        if selected_baseline.get("available"):
            st.metric(
                "Frame evidence score (0–100; not model probability)",
                f"{selected_baseline['score_0_100']:.1f}",
            )
        st.error(
            "The trained visual model was unavailable for this clip; frame "
            "scores and POS/rPPG evidence are used in the combined verdict."
        )
        st.write(visual_model.get("reason", "No model result is available."))
    st.markdown("</div>", unsafe_allow_html=True)

# A representative raw face crop is kept separate from the model's selected-frame score.
st.markdown("#### Texture and edge inspection")
visual_diagnostics = a.get("visual_diagnostics")
if visual_diagnostics:
    diagnostic_cols = st.columns(3)
    diagnostic_images = (
        ("Original face crop", visual_diagnostics["face_crop"]),
        ("Texture intensity map", visual_diagnostics["texture_map"]),
        ("Edge structure", visual_diagnostics["edge_map"]),
    )
    for column, (label, image) in zip(diagnostic_cols, diagnostic_images):
        with column:
            st.markdown(f"**{label}**")
            st.image(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                use_column_width=True,
            )
    st.caption(
        f"Representative face at {fmt_time(visual_diagnostics['timestamp_sec'])}. "
        "The texture map visualizes Laplacian intensity; the edge map is a Canny "
        "display. Neither localizes or proves manipulation."
    )
else:
    st.info("No face crop was available for texture and edge visualization.")

# Ten visual patches from the selected frame.
st.markdown("#### Ten-patch overview")
st.caption("Approximate crops from the detected face box; these are visual regions, not validated physiological ROIs.")
if selected["patches"]:
    patch_cols = st.columns(10)
    for i, patch in enumerate(selected["patches"]):
        with patch_cols[i]:
            st.image(cv2.cvtColor(patch["image"], cv2.COLOR_BGR2RGB), use_column_width=True)
            st.caption(patch["name"])
else:
    st.info("No face or patch crops are available for the selected frame.")

st.divider()

# ROI and gallery row.
roi_col, gallery_col, compare_col = st.columns([0.9, 2.2, 0.9])
with roi_col:
    st.markdown("### 03 · Facial regions")
    if selected["full"] is not None:
        with st.container(key="roi_visual_stage"):
            st.image(selected["full"], use_column_width=True)
    st.caption("Existing face/mesh overlay and approximate coloured patch regions are preserved.")
    st.write("Forehead · 4 patches")
    st.write("Left cheek · 3 patches")
    st.write("Right cheek · 3 patches")

with gallery_col:
    st.markdown("### 04 · Frame gallery")
    frame_label_map = {
        fr["index"]: frame_stamp_label(fr, frame_results.get(fr["index"]), overall_label)
        for fr in frames
    }
    real_frame_count = sum(1 for v in frame_label_map.values() if v == "REAL")
    uncertain_frame_count = sum(1 for v in frame_label_map.values() if v == "UNCERTAIN")
    fake_frame_count = sum(1 for v in frame_label_map.values() if v == "FAKE")
    gc1, gc2, gc3, gc4 = st.columns(4)
    gc1.metric("Total frames", total)
    gc2.metric("REAL", real_frame_count)
    gc3.metric("UNCERTAIN", uncertain_frame_count)
    gc4.metric("FAKE", fake_frame_count)
    gallery_category = st.radio(
        "Filter by frame category",
        ["All", "REAL", "UNCERTAIN", "FAKE"],
        horizontal=True,
        key="gallery_category",
    )
    gallery_search = st.text_input("Search frame number or timestamp", key="gallery_search")
    frames_per_page = st.select_slider(
        "Frames visible at a time",
        options=[4, 6, 8, 10, 12, 15, 20, 30],
        value=10,
        key="frames_per_page"
    )
    filtered_frames = frames
    if gallery_category != "All":
        filtered_frames = [
            fr for fr in filtered_frames
            if frame_label_map.get(fr["index"]) == gallery_category
        ]
    if gallery_search.strip():
        q = gallery_search.strip().lower()
        filtered_frames = [
            fr for fr in filtered_frames
            if q in str(fr["index"] + 1) or q in fmt_time(fr["time"]).lower()
        ]
    matching_total = len(filtered_frames)
    pages = max(1, (matching_total + frames_per_page - 1) // frames_per_page)
    page_num = st.number_input("Gallery page", min_value=1, max_value=pages,
                               value=1, step=1, key="gallery_page")
    start = (int(page_num) - 1) * frames_per_page
    visible = filtered_frames[start:start + frames_per_page]
    st.caption(f"Showing {len(visible)} of {matching_total} matching frames · {total} total")
    grid_cols = st.columns(4)
    for j, fr in enumerate(visible):
        with grid_cols[j % 4]:
            st.image(fr["thumb"], use_column_width=True)
            result = frame_results.get(fr["index"])
            baseline = fr.get("baseline_assessment", {})
            if result and result.get("available"):
                label = result["label"]
                label_source = "MODEL"
            elif baseline.get("available"):
                label = frame_stamp_label(fr, result, overall_label)
                label_source = "FRAME EVIDENCE"
            else:
                label = "UNAVAILABLE"
                label_source = "NO ASSESSMENT"
            st.markdown(
                f"<span style='color:{verdict_color(label)}'>"
                f"● {label_source} · {label}</span>",
                unsafe_allow_html=True,
            )
            score_caption = (
                f" · {baseline['score_0_100']:.1f}/100"
                if label_source == "FRAME EVIDENCE"
                else ""
            )
            st.caption(
                f"F{fr['index'] + 1} · {fmt_time(fr['time'])}{score_caption}"
            )
            if label_source == "FRAME EVIDENCE":
                with st.expander("Frame evidence details", expanded=False):
                    details = baseline.get("details", {})
                    if details:
                        lines = []
                        for k, v in details.items():
                            label_k = str(k).replace("_", " ").capitalize()
                            val_s = f"{v:.3f}" if isinstance(v, float) else str(v)
                            lines.append(f"**{label_k}:** {val_s}")
                        st.markdown("  \n".join(lines))
                    else:
                        st.caption("No additional frame details.")
    st.caption("Use the frame selector above to inspect any frame at full size.")

with compare_col:
    st.markdown("### 05 · Frame comparison")
    if total > 1:
        st.caption("Choose any two frames from the complete video. They do not need to be adjacent.")
        select_a, select_b = st.columns(2)
        with select_a:
            frame_a_idx = st.selectbox(
                "First frame", options=list(range(total)), index=0,
                format_func=lambda i: f"F{i + 1} · {fmt_time(frames[i]['time'])}",
                key="comparison_frame_a"
            )
        with select_b:
            default_b = min(total - 1, max(1, selected_idx))
            frame_b_idx = st.selectbox(
                "Second frame", options=list(range(total)), index=default_b,
                format_func=lambda i: f"F{i + 1} · {fmt_time(frames[i]['time'])}",
                key="comparison_frame_b"
            )
        frame_a, frame_b = frames[frame_a_idx], frames[frame_b_idx]
        result_a = frame_results.get(frame_a_idx)
        result_b = frame_results.get(frame_b_idx)
        label_a = frame_stamp_label(frame_a, result_a, overall_label)
        label_b = frame_stamp_label(frame_b, result_b, overall_label)
        c1, c2 = st.columns(2)
        with c1:
            st.image(
                overlay_authenticity_stamp(frame_a["full"], label_a),
                use_column_width=True,
            )
            st.caption(
                f"Frame {frame_a['index'] + 1} · {fmt_time(frame_a['time'])} · "
                f"{label_a}"
            )
        with c2:
            st.image(
                overlay_authenticity_stamp(frame_b["full"], label_b),
                use_column_width=True,
            )
            st.caption(
                f"Frame {frame_b['index'] + 1} · {fmt_time(frame_b['time'])} · "
                f"{label_b}"
            )
        st.caption(
            "When the trained checkpoint has no frame-local score, these frame "
            "labels use the frame score with the binary video-model label as "
            "the middle-band tie-break."
        )
        if frame_a_idx == frame_b_idx:
            st.info("Both selectors currently point to the same frame. Choose a different frame to compare.")
        else:
            st.caption(f"Comparing F{frame_a_idx + 1}  ⇄  F{frame_b_idx + 1} · Difference: {abs(frame_b['time'] - frame_a['time']):.2f} seconds")
    else:
        st.info("At least two frames are required for comparison.")

st.divider()

# Quality, artifact, cross-region and evidence sections all remain on this page.
st.markdown("### 06 · Video quality assessment")
with st.container(key="video_quality_card"):
    q1, q2, q3, q4, q5 = st.columns(5)
    with q1: gauge("Lighting", a["lighting"])
    with q2: gauge("Face detection", a["face_rate"])
    with q3: gauge("Stability", a["stability"])
    with q4: gauge("Sharpness", a["sharpness_score"])
    with q5:
        st.metric("Frame rate", f"{a['fps']:.1f} FPS" if a["fps"] else "Unknown")
        st.metric("Overall quality", f"{a['quality']}/100")
    st.caption(f"Resolution: {a['width']} × {a['height']} · {total} decoded / {a['reported_frames']} reported frames. Quality score is not a deepfake probability.")

quality_left, quality_right = st.columns([1.2, 1])
with quality_left:
    st.markdown("#### Frame-to-frame visual change")
    artifact_df = pd.DataFrame({
        "Time (seconds)": a["timestamps"],
        "Frame change": a["motion"]
    }).set_index("Time (seconds)")
    st.line_chart(artifact_df, height=230)
with quality_right:
    st.markdown("#### Brightness and sharpness")
    metrics_df = pd.DataFrame({
        "Time (seconds)": a["timestamps"],
        "Brightness": a["brightness"],
        "Sharpness": a["sharpness"]
    }).set_index("Time (seconds)")
    st.line_chart(metrics_df, height=230)

st.divider()
st.markdown("### 07 · Cross-region visual measurements")
st.caption("Mean green-channel intensity from approximate forehead and cheek crops. These are not rPPG pulse signals.")
signals = a["region_signals"]
regional_df = pd.DataFrame({
    "Time (seconds)": a["timestamps"],
    "Forehead": signals["Forehead"],
    "Left cheek": signals["Left cheek"],
    "Right cheek": signals["Right cheek"]
}).set_index("Time (seconds)")
r1, r2 = st.columns([1.5, 1])
with r1:
    st.line_chart(regional_df, height=260)
with r2:
    valid = regional_df.dropna()
    if len(valid) >= 3:
        st.markdown("#### Regional correlation")
        st.dataframe(valid.corr().style.format("{:.2f}"), use_container_width=True)
    else:
        st.info("Not enough frames with all three regions measured.")
    st.metric("Frames with all three regions", len(valid))

st.divider()
st.markdown("### 08 · Suspicious frames and key findings")
st.markdown("#### Frame evidence scores over time")
baseline_frames = [
    frame for frame in frames
    if frame.get("baseline_assessment", {}).get("available")
]
if baseline_frames:
    resolved_labels = [
        frame_stamp_label(frame, frame_results.get(frame["index"]), overall_label)
        for frame in baseline_frames
    ]
    baseline_colors = [
        "#D94A3A" if label == "FAKE"
        else "#F59E0B" if label == "UNCERTAIN"
        else "#35C878"
        for label in resolved_labels
    ]
    baseline_scores = [
        frame["baseline_assessment"]["score_0_100"]
        for frame in baseline_frames
    ]
    baseline_chart = go.Figure()
    baseline_chart.add_trace(go.Scatter(
        x=[frame["time"] for frame in baseline_frames],
        y=baseline_scores,
        mode="lines+markers",
        line={"color": "rgba(139,92,246,0.65)", "width": 1.5},
        marker={"color": baseline_colors, "size": 5},
        customdata=np.asarray(resolved_labels).reshape(-1, 1),
        hovertemplate=(
            "t=%{x:.2f}s<br>frame evidence=%{y:.1f}/100"
            "<br>binary frame label=%{customdata[0]}<extra></extra>"
        ),
        name="Frame evidence score",
    ))
    baseline_chart.add_hline(
        y=75,
        line_dash="dot",
        line_color="rgba(217,74,58,0.7)",
        annotation_text="Repeated-frame warning cutoff",
        annotation_font_color="#D94A3A",
    )
    baseline_chart.add_hline(
        y=35,
        line_dash="dot",
        line_color="rgba(53,200,120,0.65)",
        annotation_text="Direct REAL-score cutoff",
        annotation_position="bottom right",
        annotation_font_color="#35C878",
    )
    baseline_chart.add_hrect(
        y0=35,
        y1=75,
        fillcolor="rgba(214,179,106,0.07)",
        line_width=0,
    )
    baseline_chart.update_layout(
        template="plotly_dark",
        height=300,
        margin={"l": 48, "r": 30, "t": 28, "b": 42},
        paper_bgcolor="#191A19",
        plot_bgcolor="#191A19",
        font={"color": "#E5E1D9", "size": 11},
        xaxis={"title": "Time (s)", "gridcolor": "#343632"},
        yaxis={"title": "Frame evidence score (0–100)", "range": [0, 100], "gridcolor": "#343632"},
        showlegend=False,
    )
    st.plotly_chart(
        baseline_chart,
        use_container_width=True,
        config={"displayModeBar": False},
    )
    st.caption(
        "Scores at or below 35 map directly to REAL; scores at or above 75 are "
        "counted toward a provisional warning when repeated across at least two "
        "face-detected frames. Middle-band frame labels use the trained video "
        "verdict as a tie-break. Scores are not calibrated probabilities. "
        "Expand a frame for Laplacian, block, edge-density, texture, edge, and blur measurements."
    )
else:
    st.info("No per-frame evidence scores were available.")

evidence_left, evidence_right = st.columns([1, 1.5])
outliers = a["transition_outliers"]
with evidence_left:
    st.markdown("#### Large transition candidates")
    st.metric("Flagged frames", len(outliers))
    st.caption("Large adjacent-frame changes are review cues, not proof of manipulation.")
    if outliers:
        for outlier in outliers[:10]:
            fr = frames[outlier]
            with st.expander(f"Frame {outlier + 1} · {fmt_time(fr['time'])}"):
                st.image(fr["thumb"], use_column_width=True)
                st.write(f"Measured frame change: {a['motion'][outlier]:.2f}")
    else:
        st.success("No unusually large frame transitions were flagged by this measure.")
with evidence_right:
    st.markdown("#### Key findings")
    st.write(f"✓ Decoded and inspected {total:,} frames.")
    st.write(f"✓ Face detected in {sum(fr['face'] for fr in frames):,} frames.")
    st.write(f"✓ Mesh landmarks detected in {a['mesh_detected_frames']:,} frames.")
    st.write(f"✓ Video quality score: {a['quality']}/100.")
    if visual_model.get("status") == "available":
        st.write(f"✓ Visual assessment: **{visual_model['verdict']}**.")
        st.write(
            "✓ Scored a four-frame sequence sampled across the full video."
        )
        for warning in visual_model.get("decision_warnings", []):
            st.warning(warning)
    else:
        st.error(
            "Visual model unavailable; no binary verdict was fabricated. "
            + visual_model.get("reason", "")
        )

st.divider()
st.markdown("### 09 · Physiological signal analysis")
pos_evidence = a.get("pos_evidence", {})
pos_signals = pos_evidence.get("signals", {})
pos_region_names = ("Forehead", "Left Cheek", "Right Cheek")
pos_colors = {
    "Forehead": "#22D3EE",
    "Left Cheek": "#8B5CF6",
    "Right Cheek": "#F59E0B",
}
st.caption(
    "POS-style chrominance traces are extracted from synchronized facial ROI "
    "RGB measurements. They are supporting signal-quality evidence only; weak "
    "or missing rPPG is not evidence of manipulation."
)
region_chart_cols = st.columns(3)
for column, region_name in zip(region_chart_cols, pos_region_names):
    with column:
        st.markdown(f"**{region_name}**")
        region_signal = pos_signals.get(region_name, {})
        signal_values = region_signal.get("signal", [])
        time_values = region_signal.get("time", [])
        if signal_values and time_values:
            color = pos_colors[region_name]
            figure = go.Figure()
            figure.add_trace(go.Scatter(
                x=time_values,
                y=signal_values,
                mode="lines",
                name=region_name,
                line={"color": color, "width": 2.5},
                fill="tozeroy",
                fillcolor=(
                    "rgba(34,211,238,0.12)" if region_name == "Forehead"
                    else "rgba(139,92,246,0.12)" if region_name == "Left Cheek"
                    else "rgba(245,158,11,0.12)"
                ),
                hovertemplate="%{x:.2f} s<br>%{y:.4f}<extra></extra>",
            ))
            figure.update_layout(
                template="plotly_dark",
                height=260,
                margin={"l": 42, "r": 12, "t": 8, "b": 38},
                paper_bgcolor="#191A19",
                plot_bgcolor="#191A19",
                font={"color": "#E5E1D9", "size": 11},
                showlegend=False,
                xaxis={"title": "Time (s)", "gridcolor": "#343632"},
                yaxis={"title": "POS signal", "gridcolor": "#343632"},
            )
            st.plotly_chart(
                figure,
                use_container_width=True,
                config={"displayModeBar": False},
            )
            st.caption(
                f"Signal quality {region_signal.get('quality', 0):.0f}/100 · "
                f"{region_signal.get('sample_count', 0)} samples"
            )
            if not region_signal.get("usable", False):
                st.warning("This regional waveform did not pass the existing POS usability check.")
        else:
            st.info("No regional POS waveform is available.")

frequency_col, consistency_col = st.columns([1.5, 1])
with frequency_col:
    st.markdown("#### Frequency-domain analysis")
    frequency_figure = go.Figure()
    has_spectrum = False
    for region_name in pos_region_names:
        region_signal = pos_signals.get(region_name, {})
        frequencies = region_signal.get("spectrum_frequency", [])
        amplitudes = region_signal.get("spectrum_amplitude", [])
        if frequencies and amplitudes:
            has_spectrum = True
            frequency_figure.add_trace(go.Scatter(
                x=frequencies,
                y=amplitudes,
                mode="lines",
                name=region_name,
                line={"color": pos_colors[region_name], "width": 2},
                hovertemplate="%{x:.2f} Hz<br>%{y:.4f}<extra></extra>",
            ))
    if has_spectrum:
        low_band, high_band = pos_evidence.get("physiology_band_hz", PHYSIO_BAND)
        frequency_figure.add_vrect(
            x0=low_band,
            x1=high_band,
            fillcolor="rgba(34,211,238,0.13)",
            line_width=0,
            annotation_text=f"Physiological band · {low_band:.1f}–{high_band:.1f} Hz",
            annotation_position="top left",
            annotation_font_color="#A5F3FC",
        )
        frequency_figure.update_layout(
            template="plotly_dark",
            height=330,
            margin={"l": 48, "r": 18, "t": 42, "b": 42},
            paper_bgcolor="#191A19",
            plot_bgcolor="#191A19",
            font={"color": "#E5E1D9", "size": 11},
            xaxis={"title": "Frequency (Hz)", "gridcolor": "#343632", "range": [0, 5]},
            yaxis={"title": "Amplitude", "gridcolor": "#343632"},
            legend={"orientation": "h", "y": -0.22},
        )
        st.plotly_chart(
            frequency_figure,
            use_container_width=True,
            config={"displayModeBar": False},
        )
    else:
        st.info("No POS spectrum is available for this video.")

with consistency_col:
    st.markdown("#### Cross-region POS consistency")
    consistency_data = pos_evidence.get("consistency", {})
    consistency_matrix = consistency_data.get("matrix", {})
    if pos_evidence.get("reliable_regions", 0) >= 2 and consistency_matrix:
        matrix_values = [
            [
                consistency_matrix.get(row, {}).get(column)
                for column in pos_region_names
            ]
            for row in pos_region_names
        ]
        matrix_figure = go.Figure(data=go.Heatmap(
            z=matrix_values,
            x=pos_region_names,
            y=pos_region_names,
            zmin=0,
            zmax=100,
            colorscale="Viridis",
            texttemplate="%{z:.0f}",
            hovertemplate="%{y} × %{x}<br>Compatibility %{z:.1f}/100<extra></extra>",
            colorbar={"title": "Score"},
        ))
        matrix_figure.update_layout(
            template="plotly_dark",
            height=330,
            margin={"l": 110, "r": 20, "t": 16, "b": 70},
            paper_bgcolor="#191A19",
            plot_bgcolor="#191A19",
            font={"color": "#E5E1D9", "size": 11},
            xaxis={"side": "bottom"},
            yaxis={"autorange": "reversed"},
        )
        st.plotly_chart(
            matrix_figure,
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.metric(
            "Aggregate POS consistency",
            f"{consistency_data['score']:.0f}/100",
        )
    else:
        st.info("At least two reliable POS regions are required for a consistency comparison.")
    st.caption(
        "Compatibility combines temporal correlation and dominant-frequency "
        "agreement. It is an experimental measurement, not proof of authenticity."
    )

st.markdown("#### Heartbeat plausibility (rPPG research alignment)")
hb1, hb2, hb3 = st.columns(3)
bpm_spread_val = multimodal_decision.get("bpm_spread")
hb1.metric(
    "Inter-region BPM spread",
    f"{bpm_spread_val:.1f} BPM" if bpm_spread_val is not None else "Unavailable",
    help="Difference between highest and lowest regional heart-rate estimates; real faces typically agree within ~12 BPM.",
)
hb2.metric(
    "Cardiac pulse consistency",
    "Plausible" if multimodal_decision.get("heartbeat_plausible") else "Weak / Inconsistent",
)
hb3.metric(
    "rPPG anomaly score",
    f"{multimodal_decision.get('rppg_risk', 0.0):.0f}/100",
)

st.markdown("#### POS quality summary")
physiology = a.get("physiology", {"status": "unavailable"})
st.caption(
    "POS/rPPG measurements contribute to the quality-gated multimodal verdict "
    "alongside the visual model and per-frame forensic evidence."
)
if physiology.get("status") == "unavailable":
    st.info(physiology.get("reason", "POS analysis is unavailable."))
else:
    if physiology.get("status") == "insufficient_signal":
        st.warning(physiology.get("reason", "Some regions did not yield usable signals."))
    region_data = physiology.get("display_regions", {})
    if region_data:
        columns = st.columns(3)
        for column, (region_name, region) in zip(columns, region_data.items()):
            full = region.get("full_video", {})
            with column:
                st.markdown(f"**{region_name}**")
                st.metric(
                    "Estimated pulse",
                    f"{full['bpm']:.1f} BPM" if full.get("bpm") is not None else "Unavailable",
                )
                st.metric(
                    "Signal-to-noise",
                    f"{full['snr_db']:.1f} dB"
                    if full.get("snr_db") is not None else "Unavailable",
                )
                st.caption(
                    "rPPG quality is weak; interpret cautiously."
                    if full.get("snr_db") is not None and full["snr_db"] <= -10
                    else region.get("reason", "Research POS extractor measurement.")
                )
    st.caption(physiology.get("region_mapping_note", ""))

st.divider()
st.markdown("### Optional audio deepfake screening · Detectif.ai")
st.caption(
    "This is a separate audio-only check. PulseGuard extracts audio locally and "
    "does not send the video or change the visual verdict."
)
st.warning(
    "If you submit the audio, Detectif.ai's [API documentation]"
    "(https://platform.detectif.ai/docs/deepfake-detection/) says successfully "
    "processed audio is retained for 30 days and cannot be opted out of storage. "
    "The API currently lists 50 credits per completed check. Use this only if "
    "you consent to that processing and retention."
)
detectif_api_key = os.getenv("DETECTIF_API_KEY", "").strip()
audio_state_before = st.session_state.get("detectif_audio_result")
has_saved_audio_result = bool(
    audio_state_before
    and audio_state_before.get("signature") == signature
    and audio_state_before.get("result")
)
if not detectif_api_key:
    st.info(
        "Set the DETECTIF_API_KEY environment variable before launching "
        "Streamlit to enable this optional check. Do not put the key in source "
        "code or send it in chat."
    )
else:
    if a["duration"] > 300:
        st.info(
            "This video exceeds Detectif.ai's 5-minute audio limit. "
            "No audio will be submitted."
        )
    with st.form("detectif_audio_form"):
        audio_consent = st.checkbox(
            "I explicitly consent to sending only this video's extracted audio "
            "to Detectif.ai and understand its 30-day retention and credit use."
        )
        submit_audio_check = st.form_submit_button(
            "Extract audio locally and run Detectif.ai check",
            disabled=a["duration"] > 300 or has_saved_audio_result,
        )

    if has_saved_audio_result:
        st.info("A Detectif.ai result is already cached for this video in this session.")
    if submit_audio_check and not audio_consent:
        st.error("Confirm the audio-processing disclosure before submitting.")
    elif submit_audio_check:
        try:
            with st.spinner("Extracting audio locally and checking with Detectif.ai..."):
                audio_bytes = extract_audio_from_video(
                    st.session_state.video_bytes,
                    upload.name,
                )
                detectif_result = detect_audio_deepfake(
                    audio_bytes,
                    detectif_api_key,
                )
                st.session_state.detectif_audio_result = {
                    "signature": signature,
                    "result": detectif_result,
                }
        except (AudioExtractionError, DetectifAPIError) as exc:
            st.error(str(exc))

audio_state = st.session_state.get("detectif_audio_result")
audio_result = (
    audio_state.get("result")
    if audio_state and audio_state.get("signature") == signature
    else None
)
if audio_result:
    audio_color = "#D6381F" if audio_result["verdict"] == "FAKE" else "#1F6F5B"
    st.markdown(
        f"""
        <div style="border:2px solid {audio_color}; color:{audio_color};
            background:#191A19; border-radius:10px; padding:12px 16px;
            margin:8px 0; font-size:22px; font-weight:850;">
          DETECTIF.AI AUDIO VERDICT · {audio_result["verdict"]}
        </div>
        """,
        unsafe_allow_html=True,
    )
    audio_col1, audio_col2, audio_col3 = st.columns(3)
    audio_col1.metric("AI-generated speech score", f"{audio_result['score']:.3f}")
    audio_duration = audio_result.get("duration_seconds")
    audio_col2.metric(
        "Audio duration",
        f"{audio_duration:.1f} sec"
        if isinstance(audio_duration, (int, float))
        else "Not reported",
    )
    audio_col3.metric(
        "Credits charged",
        str(audio_result["credits_charged"])
        if audio_result.get("credits_charged") is not None
        else "Not reported",
    )
    st.caption(
        "The audio score and verdict are returned by Detectif.ai; the score is "
        "not a calibrated PulseGuard probability. This result is not fused with "
        "the visual assessment."
    )
    if audio_result.get("segments"):
        st.markdown("**Audio segments**")
        segment_rows = [
            {
                "Start": fmt_time(segment["start"]),
                "End": fmt_time(segment["end"]),
                "AI-generated speech score": segment["score"],
                "Audio verdict": str(segment["verdict"]).upper(),
            }
            for segment in audio_result["segments"]
            if all(key in segment for key in ("start", "end", "score", "verdict"))
        ]
        if segment_rows:
            st.dataframe(pd.DataFrame(segment_rows), use_container_width=True)
    if audio_result.get("request_id"):
        st.caption(f"Detectif.ai request ID: {audio_result['request_id']}")
else:
    st.caption(
        "No Detectif.ai audio result has been run for this video. The visual "
        "analysis remains local."
    )

st.divider()
st.markdown("### 10 · Why this result?")
decision_reasons = []
if visual_model.get("status") == "available":
    if overall_label == "FAKE":
        why_heading = "Why this video was flagged"
    else:
        why_heading = "Why the combined verdict returned REAL"
    decision_reasons.extend(multimodal_decision.get("reasons", []))
    decision_reasons.append(
        visual_model.get("verdict_reason", "The model did not return an explanation.")
    )
    if repeated_fake_frame_warning:
        decision_reasons.append(
            f"{repeated_fake_frame_count} face-detected frames scored at least "
            "75/100, triggering a provisional frame-evidence warning. The "
            f"primary model verdict remains {overall_label}."
        )
    temporal = visual_model.get("temporal_evidence", {})
    if temporal.get("window_count"):
        decision_reasons.append(
            f"Temporal evidence: {temporal['window_count']} available window(s), "
            f"{temporal['suspicious_window_count']} above the existing threshold, "
            f"longest consecutive suspicious run "
            f"{temporal['max_consecutive_suspicious_windows']}."
        )
        if temporal["window_count"] == 1:
            decision_reasons.append(
                "Only one whole-video score was produced; repeated temporal "
                "suspicion cannot be measured."
            )
    decision_reasons.extend(visual_model.get("decision_warnings", []))
    decision_reasons.append(
        f"Measured video-quality index: {a['quality']}/100. It describes input "
        "quality, not authenticity."
    )
    if pos_evidence.get("reliable_regions", 0) < 2:
        decision_reasons.append(
            f"Only {pos_evidence.get('reliable_regions', 0)}/3 POS regions passed "
            "the existing signal-usability gate; physiology was not used to "
            "change the verdict."
        )
    else:
        decision_reasons.append(
            f"{pos_evidence['reliable_regions']}/3 POS regions passed the "
            "existing signal-usability gate; physiology remains supporting "
            "evidence and does not change the verdict."
        )
    if overall_label == "REAL":
        decision_reasons.append(
            "A REAL model result is not proof of authenticity; this checkpoint "
            "does not provide calibrated confidence."
        )
    baseline_scores = frame_evidence_scores
    st.markdown(f"#### {why_heading}")
    for reason in decision_reasons:
        st.markdown(f"- {reason}")
    st.caption(
        "Frame-score bands: "
        f"{frame_score_band_counts['direct_real']} direct REAL · "
        f"{frame_score_band_counts['model_tiebreak']} resolved by the video-model "
        f"label · {frame_score_band_counts['high_score']} at/above the FAKE warning "
        f"cutoff. Repeated high scores: {repeated_fake_frame_count}."
    )

    st.markdown("### 11 · Forensic report")
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Mean fake score", f"{visual_model['mean_fake_score']:.3f}")
    v2.metric(
        "Binary decision threshold",
        f"{visual_model['decision_thresholds']['binary_threshold']:.3f}",
    )
    v3.metric("Fold score spread", f"{visual_model['fold_score_std']:.3f}")
    v4.metric("Fold agreement", f"{visual_model['fold_agreement']:.0%}")
    st.write(visual_model["verdict_reason"])
    st.caption(visual_model["calibration"])
    if visual_model.get("suspicious_intervals"):
        st.markdown("**Fake-leaning intervals:**")
        for interval in visual_model["suspicious_intervals"]:
            st.write(
                f"{fmt_time(interval['start_sec'])}–{fmt_time(interval['end_sec'])} · "
                f"mean fake score {interval['mean_fake_score']:.3f}"
            )
    else:
        st.write(
            "The classifier produces a full-video verdict but does not localize "
            "suspected manipulation to timestamps."
        )
    st.markdown("#### Evidence reliability")
    quality = visual_model.get("quality", {})
    pos_regions = physiology.get("display_regions", {})
    usable_pos_regions = sum(
        bool(region.get("full_video"))
        for region in pos_regions.values()
    )
    reliability_left, reliability_middle, reliability_right = st.columns(3)
    reliability_left.metric("Measured video quality", f"{a['quality']}/100")
    reliability_middle.metric(
        "Training-sampled face coverage",
        f"{quality.get('face_detection_ratio', 0.0):.0%}",
    )
    reliability_right.metric(
        "POS regions with measurements",
        f"{usable_pos_regions}/3",
    )
    if physiology.get("status") == "unavailable":
        st.write(f"POS unavailable: {physiology.get('reason', 'No reason reported.')}")
    else:
        pos_rows = []
        for region_name, region in pos_regions.items():
            metrics = region.get("full_video", {})
            patch_quality = region.get("patch_quality", {})
            pos_rows.append({
                "Region": region_name,
                "BPM": metrics.get("bpm"),
                "SNR (dB)": metrics.get("snr_db"),
                "Usable patches": (
                    f"{patch_quality.get('usable_patches', 0)}/"
                    f"{patch_quality.get('total_patches', 0)}"
                ),
            })
        if pos_rows:
            st.dataframe(pd.DataFrame(pos_rows), use_container_width=True)
    st.caption(
        "Video quality is not an authenticity score. POS/rPPG measurements are "
        "supporting evidence only; the raw model score is not calibrated confidence."
    )
    for warning in visual_model.get("decision_warnings", []):
        st.warning(warning)
else:
    decision_reasons = [
        "No final model verdict is available because the trained visual model did not run.",
        visual_model.get("reason", "No model result is available."),
    ]
    baseline_scores = frame_evidence_scores
    st.markdown("#### Why no final model result?")
    for reason in decision_reasons:
        st.markdown(f"- {reason}")
    st.caption(
        "Frame-score bands: "
        f"{frame_score_band_counts['direct_real']} direct REAL · "
        f"{frame_score_band_counts['model_tiebreak']} resolved by the video-model "
        f"label · {frame_score_band_counts['high_score']} at/above the FAKE warning "
        f"cutoff."
    )
    st.markdown("### 11 · Forensic report")
    st.error(
        "No REAL/FAKE verdict is available because the trained model did not run. "
        + visual_model.get("reason", "")
    )

report = {
    "application": "PulseGuard AI Visual Forensics",
    "generated_at": datetime.now().isoformat(),
    "video": a["name"],
    "overall_verdict": overall_label,
    "display_verdict": verdict_text,
    "multimodal_decision": multimodal_decision,
    "decision_explanation": decision_reasons,
    "resolution": [a["width"], a["height"]],
    "fps": a["fps"],
    "duration_seconds": a["duration"],
    "reported_frames": a["reported_frames"],
    "decoded_frames": total,
    "face_detection_rate_percent": a["face_rate"],
    "lighting_score": a["lighting"],
    "stability_score": a["stability"],
    "sharpness_score": a["sharpness_score"],
    "video_quality_score": a["quality"],
    "transition_outlier_frames": [i + 1 for i in outliers],
    "mesh_available": a["mesh_available"],
    "mesh_detected_frames": a["mesh_detected_frames"],
    "visual_model": visual_model,
    "physiology": physiology,
    "pos_waveforms_and_spectra": pos_evidence,
    "selected_frame_assessment": {
        "frame_number": selected_idx + 1,
        "timestamp_seconds": selected_time,
        **selected_result,
        "frame_evidence": {
            "label": selected_label,
            "score_0_100": selected_baseline.get("score_0_100"),
            "details": selected_baseline.get("details", {}),
        },
    },
    "frame_evidence": {
        "score_band_counts": frame_score_band_counts,
        "mean_score_0_100": (
            float(np.mean(baseline_scores)) if baseline_scores else None
        ),
        "repeated_fake_frame_count": repeated_fake_frame_count,
        "provisional_warning": repeated_fake_frame_warning,
        "frames": [
            {
                "frame_number": frame["index"] + 1,
                "timestamp_seconds": frame["time"],
                "label": frame_stamp_label(
                    frame,
                    frame_results.get(frame["index"]),
                    overall_label,
                ),
                "score_0_100": frame["baseline_assessment"]["score_0_100"],
                "details": frame["baseline_assessment"].get("details", {}),
            }
            for frame in frames
            if frame.get("baseline_assessment", {}).get("available")
        ],
        "frame_labels_use_video_model_tiebreak_for_middle_band": True,
    },
    "visual_diagnostics": (
        {
            "frame_number": (
                visual_diagnostics["frame_index"] + 1
                if visual_diagnostics.get("frame_index") is not None
                else None
            ),
            "timestamp_seconds": visual_diagnostics.get("timestamp_sec"),
            "description": visual_diagnostics.get("description"),
        }
        if visual_diagnostics else {"status": "unavailable"}
    ),
    "detectif_audio": audio_result or {"status": "not_run"},
    "limitations": [
        "Regional patch measurements are visual colour features, not validated physiological ROIs.",
        "The trained visual model's scores are uncalibrated research scores.",
        "Frame evidence scores are not trained frame-local model probabilities or calibrated confidence.",
        "Only the research POS implementation was verified; GREEN and CHROM were unavailable.",
        "The displayed POS waveforms, spectra, and cross-region compatibility are supporting measurements only and do not influence the primary model verdict.",
        "Texture-intensity and Canny edge visualizations are review aids and do not localize or prove manipulation.",
        "No leakage-safe trained multimodal fusion model was available, so physiology does not affect the visual verdict.",
        "Detectif.ai audio results, when explicitly requested, are reported separately and are not fused with the visual verdict.",
        "Artifact transition flags are review cues, not proof of manipulation."
    ]
}
report_json = json.dumps(report, indent=2, default=json_report_default)
diagnostic_cards = []
if visual_diagnostics:
    for label, key in (
        ("Original face crop", "face_crop"),
        ("Texture intensity map", "texture_map"),
        ("Edge structure", "edge_map"),
    ):
        image_uri = image_data_uri(visual_diagnostics.get(key))
        if image_uri:
            diagnostic_cards.append(
                f"<figure><img src='{image_uri}' alt='{html.escape(label)}'>"
                f"<figcaption>{html.escape(label)}</figcaption></figure>"
            )
diagnostics_html = "".join(diagnostic_cards) or "<p>No visual diagnostic images were available.</p>"
waveform_cards = []
frequency_traces = []
for region_name in pos_region_names:
    region_signal = pos_signals.get(region_name, {})
    if region_signal.get("signal") and region_signal.get("time"):
        waveform_cards.append(svg_line_chart(
            f"{region_name} · POS waveform",
            [{
                "name": region_name,
                "x": region_signal["time"],
                "y": region_signal["signal"],
                "color": pos_colors[region_name],
            }],
            "Time (s)",
            "POS signal",
        ))
    if (
        region_signal.get("spectrum_frequency")
        and region_signal.get("spectrum_amplitude")
    ):
        frequency_traces.append({
            "name": region_name,
            "x": region_signal["spectrum_frequency"],
            "y": region_signal["spectrum_amplitude"],
            "color": pos_colors[region_name],
        })
waveforms_html = "".join(waveform_cards) or "<p>No POS waveforms were available.</p>"
frequency_band = tuple(pos_evidence.get("physiology_band_hz", PHYSIO_BAND))
frequency_html = svg_line_chart(
    "Regional frequency spectra",
    frequency_traces,
    "Frequency (Hz)",
    "Amplitude",
    highlighted_band=frequency_band,
)
matrix_data = pos_evidence.get("consistency", {}).get("matrix", {})
matrix_rows = []
for row_name in pos_region_names:
    cells = "".join(
        (
            f"<td>{matrix_data[row_name][column_name]:.1f}</td>"
            if row_name in matrix_data and column_name in matrix_data[row_name]
            else "<td>Unavailable</td>"
        )
        for column_name in pos_region_names
    )
    matrix_rows.append(
        f"<tr><th>{html.escape(row_name)}</th>{cells}</tr>"
    )
matrix_html = (
    "<table><thead><tr><th>Region</th>"
    + "".join(f"<th>{html.escape(name)}</th>" for name in pos_region_names)
    + "</tr></thead><tbody>"
    + "".join(matrix_rows)
    + "</tbody></table>"
)
baseline_trace = {
    "name": "Frame evidence score",
    "x": [
        frame["time"]
        for frame in frames
        if frame.get("baseline_assessment", {}).get("available")
    ],
    "y": [
        frame["baseline_assessment"]["score_0_100"]
        for frame in frames
        if frame.get("baseline_assessment", {}).get("available")
    ],
    "color": "#8B5CF6",
}
baseline_svg = svg_line_chart(
    "Per-frame evidence score",
    [baseline_trace] if baseline_trace["x"] else [],
    "Time (s)",
    "Frame evidence score (0–100)",
)
html_report = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PulseGuard forensic evidence · {html.escape(a["name"])}</title>
<style>
body{{font:15px/1.55 system-ui,sans-serif;background:#111211;color:#f5f1e9;
  max-width:1100px;margin:32px auto;padding:0 20px}}
h1,h2{{letter-spacing:-.02em}} .verdict{{border:2px solid {verdict_colour};
  border-radius:12px;padding:18px;text-align:center;color:{verdict_colour};
  font-size:30px;font-weight:900}} .cards{{display:grid;
  grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}}
figure{{margin:0;background:#191a19;border:1px solid #383936;border-radius:10px;
  padding:12px}} img{{width:100%;height:auto;object-fit:contain}}
.chart-card{{background:#191a19;border:1px solid #383936;border-radius:10px;
  padding:10px;min-width:0}} .chart-card svg{{display:block;width:100%;height:auto}}
figcaption{{color:#aaa99f;margin-top:8px}} pre{{white-space:pre-wrap;
  overflow-wrap:anywhere;background:#191a19;padding:16px;border-radius:10px;
  border:1px solid #383936;font-size:12px}} .muted{{color:#aaa99f}}
table{{border-collapse:collapse;width:100%;background:#191a19}}
th,td{{border:1px solid #383936;padding:9px;text-align:center}}
</style>
</head>
<body>
<h1>PulseGuard forensic evidence pack</h1>
<p class="muted">{html.escape(a["name"])} · generated {html.escape(report["generated_at"])}</p>
<div class="verdict">{html.escape(verdict_text)}
  <div class="muted" style="font-size:13px">Primary model output: {html.escape(overall_label)}</div>
</div>
<h2>Decision explanation</h2>
<ul>{''.join(f'<li>{html.escape(reason)}</li>' for reason in decision_reasons)}</ul>
<h2>Visual diagnostics</h2>
<p class="muted">Texture and edge views are review aids, not proof or localization of manipulation.</p>
<div class="cards">{diagnostics_html}</div>
<h2>Regional POS waveforms</h2>
<p class="muted">Supporting measurements only; not manipulation evidence.</p>
<div class="cards">{waveforms_html}</div>
<h2>Frequency-domain analysis</h2>
{frequency_html}
<h2>Cross-region POS compatibility</h2>
{matrix_html}
<h2>Per-frame evidence scores</h2>
<p class="muted">Scores at or below 35 map directly to REAL. Scores at or above 75 contribute to a provisional warning when repeated across at least two face-detected frames. Middle-band labels use the trained video-model verdict as a tie-break. Scores are not calibrated probabilities.</p>
{baseline_svg}
<h2>Complete measurements and provenance</h2>
<details><summary>Expand evidence data (JSON)</summary><pre>{html.escape(report_json)}</pre></details>
</body>
</html>"""

download_col_json, download_col_html = st.columns(2)
with download_col_json:
    st.download_button(
        "⬇ Export JSON forensic report",
        data=report_json.encode(),
        file_name="pulseguard_forensic_report.json",
        mime="application/json",
        use_container_width=True,
    )
with download_col_html:
    st.download_button(
        "⬇ Export HTML evidence pack",
        data=html_report.encode(),
        file_name="pulseguard_evidence_pack.html",
        mime="text/html",
        use_container_width=True,
    )
st.caption("PulseGuard AI · Single-page visual forensics workspace · All displayed measurements are derived from the uploaded video.")
