import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import os
import json
import time
from pathlib import Path
from datetime import datetime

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
div[data-testid="stMetric"] {background:#202120;border:1px solid #3A3A38;
  padding:10px 12px;border-radius:10px;}
div[data-testid="stMetric"] label, div[data-testid="stMetric"] [data-testid="stMetricValue"] {color:#F5F1E9;}
.stButton button,.stDownloadButton button {border-radius:8px;font-weight:650;}
.stProgress > div > div {background:#B58A42;}
hr {border-color:#D4CCBE;}
div[data-testid="stImage"] img {border-radius:7px;}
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
        st.warning(f"MediaPipe Face Mesh unavailable: {mesh_error}")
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
        # Run Face Mesh independently of Haar detection.
        mesh_landmarks = None
        if mesh is not None:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = mesh.process(rgb)
                if result.multi_face_landmarks is not None and len(result.multi_face_landmarks) > 0:
                    mesh_landmarks = result.multi_face_landmarks[0]
            except Exception:
                mesh_landmarks = None

        # Use mesh bounds when available; Haar is the fallback.
        if mesh_landmarks is not None:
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
        frame_regions = {
            "Forehead": np.nan,
            "Left cheek": np.nan,
            "Right cheek": np.nan
        }

        if face_detected:
            x, y, w, h = map(int, face)

            # Draw connected MediaPipe tessellation and facial contours.
            if mesh_landmarks is not None and mp is not None:
                landmark_points = [
                    (int(pt.x * width), int(pt.y * height))
                    for pt in mesh_landmarks.landmark
                ]

                def draw_connections(connections, color, thickness):
                    for start, end in connections:
                        if start < len(landmark_points) and end < len(landmark_points):
                            p1 = landmark_points[start]
                            p2 = landmark_points[end]
                            if (0 <= p1[0] < width and 0 <= p1[1] < height
                                and 0 <= p2[0] < width and 0 <= p2[1] < height):
                                cv2.line(annotated, p1, p2, color, thickness, cv2.LINE_AA)

                draw_connections(
                    mp.solutions.face_mesh.FACEMESH_TESSELATION,
                    (190, 190, 190), 1
                )
                draw_connections(
                    mp.solutions.face_mesh.FACEMESH_CONTOURS,
                    (40, 230, 230), 2
                )
                draw_connections(
                    mp.solutions.face_mesh.FACEMESH_IRISES,
                    (255, 210, 70), 2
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
                ("F1", .20, .12, .15, .13, (255,150,40), "Forehead"),
                ("F2", .38, .12, .15, .13, (255,150,40), "Forehead"),
                ("F3", .56, .12, .15, .13, (255,150,40), "Forehead"),
                ("F4", .73, .12, .12, .13, (255,150,40), "Forehead"),
                ("L1", .08, .48, .20, .17, (70,220,90), "Left cheek"),
                ("L2", .12, .65, .20, .15, (70,220,90), "Left cheek"),
                ("L3", .20, .78, .18, .12, (70,220,90), "Left cheek"),
                ("R1", .72, .48, .20, .17, (30,155,255), "Right cheek"),
                ("R2", .68, .65, .20, .15, (30,155,255), "Right cheek"),
                ("R3", .62, .78, .18, .12, (30,155,255), "Right cheek")
            ]

            region_samples = {
                "Forehead": [], "Left cheek": [], "Right cheek": []
            }

            for name, rx, ry, rw, rh, color, group in regions:
                x1 = max(0, int(x + rx*w))
                y1 = max(0, int(y + ry*h))
                x2 = min(width, int(x + (rx+rw)*w))
                y2 = min(height, int(y + (ry+rh)*h))

                if x2 > x1 and y2 > y1:
                    crop = frame[y1:y2, x1:x2].copy()
                    patches.append({"name": name, "image": crop})

                    # Mean green-channel intensity, measured from this frame.
                    region_samples[group].append(float(np.mean(crop[:, :, 1])))

                    cv2.rectangle(annotated, (x1,y1), (x2,y2), color, 1)
                    cv2.putText(
                        annotated, name, (x1, max(12,y1-3)),
                        cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1
                    )

            for group, values in region_samples.items():
                if values:
                    frame_regions[group] = float(np.mean(values))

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
            "regions": frame_regions,
            "patches": patches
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
        "patches": next((fr["patches"] for fr in frames if fr["patches"]), [])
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

def fmt_time(seconds):
    m, s = divmod(float(seconds), 60)
    return f"{int(m):02d}:{s:05.2f}"



# ---------- SINGLE-PAGE FORENSIC WORKSPACE ----------
st.markdown("""
<div class="pg-topbar">
  <div>
    <div class="pg-brand">🛡️ PULSEGUARD <span>AI</span></div>
    <div class="pg-kicker">DEEPFAKE DETECTION · DIGITAL FORENSICS</div>
  </div>
  <div class="pg-chip">VISUAL FORENSICS WORKSPACE</div>
</div>
""", unsafe_allow_html=True)

head_l, head_r = st.columns([4, 1])
with head_l:
    st.title("Video authenticity analysis")
    st.caption("Frame-by-frame inspection · Visual evidence · Video quality")
with head_r:
    st.write("")
    st.write("")
    st.caption("UPLOAD A VIDEO TO BEGIN")

upload = st.file_uploader(
    "Upload video",
    type=["mp4", "mov", "avi", "mkv", "webm"],
    help="The uploaded video is analysed frame by frame."
)

if upload is None:
    st.info("Upload a video to populate the forensic workspace with evidence from its actual frames.")
    st.stop()

signature = f"{upload.name}_{upload.size}"
if st.session_state.get("signature") != signature:
    with st.spinner("Extracting and analysing video frames..."):
        try:
            st.session_state.analysis = analyse_video(upload)
            st.session_state.signature = signature
            st.session_state.video_bytes = upload.getvalue()
        except Exception as e:
            import traceback
            st.error(f"Video analysis failed: {e}")
            st.code(traceback.format_exc())
            st.stop()
elif "video_bytes" not in st.session_state:
    st.session_state.video_bytes = upload.getvalue()

a = st.session_state.analysis
frames = a["frames"]
total = len(frames)
if total == 0:
    st.error("No decodable frames were found.")
    st.stop()

# Actual uploaded video player (not a generated still image).
st.markdown("### 01 · Video preview")
st.video(st.session_state.video_bytes)
meta1, meta2, meta3, meta4 = st.columns(4)
meta1.metric("Frames analysed", f"{total:,}")
meta2.metric("Duration", fmt_time(a["duration"]))
meta3.metric("Frame rate", f"{a['fps']:.2f} FPS" if a["fps"] else "Unknown")
meta4.metric("Face detection rate", f"{a['face_rate']:.1f}%")

st.divider()

# Main frame selection and details.
st.markdown("### 02 · Visual evidence")
default_idx = min(total - 1, int(st.session_state.get("selected_frame", int(a["fps"] or 0))))
selected_idx = st.slider("Inspect frame", 0, total - 1, default_idx,
                         format="Frame %d", key="main_frame_selector")
selected = frames[selected_idx]
left, details, predictions = st.columns([2.2, 1, 1])
with left:
    st.markdown('<div class="pg-panel"><h3>Selected frame · Visual evidence</h3></div>',
                unsafe_allow_html=True)
    st.image(selected["full"], use_container_width=True)
    st.caption(f"Frame {selected_idx + 1} / {total}  ·  {fmt_time(selected['time'])}")
with details:
    st.markdown('<div class="pg-panel"><h3>Frame details</h3>', unsafe_allow_html=True)
    st.write("**Frame index**", f"{selected_idx + 1} / {total}")
    st.write("**Timestamp**", fmt_time(selected["time"]))
    st.write("**Face detection**", "Success" if selected["face"] else "Not detected")
    st.write("**Face mesh**", "Detected" if selected["mesh"] else "Unavailable on this frame")
    st.write("**Patch extraction**", "Available" if selected["patches"] else "Unavailable")
    st.write("**Frame quality**", "Measured below")
    st.markdown("</div>", unsafe_allow_html=True)
with predictions:
    st.markdown('<div class="pg-panel"><h3>Model predictions</h3>', unsafe_allow_html=True)
    st.warning("Classifier not connected in this UI build.")
    st.write("Visual model: Not integrated")
    st.write("Deepfake detector: Not integrated")
    st.write("Final authenticity verdict: Not available")
    st.markdown("</div>", unsafe_allow_html=True)

# Ten visual patches from the selected frame.
st.markdown("#### Ten-patch overview")
st.caption("Approximate crops from the detected face box; these are visual regions, not validated physiological ROIs.")
if selected["patches"]:
    patch_cols = st.columns(10)
    for i, patch in enumerate(selected["patches"]):
        with patch_cols[i]:
            st.image(cv2.cvtColor(patch["image"], cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(patch["name"])
else:
    st.info("No face or patch crops are available for the selected frame.")

st.divider()

# ROI and gallery row.
roi_col, gallery_col, compare_col = st.columns([1.05, 1.35, 1])
with roi_col:
    st.markdown("### 03 · Facial regions")
    if selected["full"] is not None:
        st.image(selected["full"], use_container_width=True)
    st.caption("Existing face/mesh overlay and approximate coloured patch regions are preserved.")
    st.write("Forehead · 4 patches")
    st.write("Left cheek · 3 patches")
    st.write("Right cheek · 3 patches")

with gallery_col:
    st.markdown("### 04 · Frame gallery")
    gallery_search = st.text_input("Search frame number or timestamp", key="gallery_search")
    frames_per_page = st.select_slider(
        "Frames visible at a time",
        options=[4, 6, 8, 10, 12, 15, 20, 30],
        value=10,
        key="frames_per_page"
    )
    filtered_frames = frames
    if gallery_search.strip():
        q = gallery_search.strip().lower()
        filtered_frames = [
            fr for fr in frames
            if q in str(fr["index"] + 1) or q in fmt_time(fr["time"]).lower()
        ]
    matching_total = len(filtered_frames)
    pages = max(1, (matching_total + frames_per_page - 1) // frames_per_page)
    page_num = st.number_input("Gallery page", min_value=1, max_value=pages,
                               value=1, step=1, key="gallery_page")
    start = (int(page_num) - 1) * frames_per_page
    visible = filtered_frames[start:start + frames_per_page]
    st.caption(f"Showing {len(visible)} of {matching_total} matching frames · {total} total")
    grid_cols = st.columns(5)
    for j, fr in enumerate(visible):
        with grid_cols[j % 5]:
            st.image(fr["thumb"], use_container_width=True)
            st.caption(f"F{fr['index'] + 1} · {fmt_time(fr['time'])}")
    st.caption("Use the frame selector above to inspect any frame at full size.")

with compare_col:
    st.markdown("### 05 · Frame comparison")
    if total > 1:
        compare_idx = min(max(1, selected_idx), total - 1)
        prev_frame, current_frame = frames[compare_idx - 1], frames[compare_idx]
        c1, c2 = st.columns(2)
        with c1:
            st.image(prev_frame["thumb"], use_container_width=True)
            st.caption(f"Frame {prev_frame['index'] + 1}")
        with c2:
            st.image(current_frame["thumb"], use_container_width=True)
            st.caption(f"Frame {current_frame['index'] + 1}")
        st.caption(f"{fmt_time(prev_frame['time'])}  ⇄  {fmt_time(current_frame['time'])}")
    else:
        st.info("At least two frames are required for comparison.")

st.divider()

# Quality, artifact, cross-region and evidence sections all remain on this page.
st.markdown("### 06 · Video quality assessment")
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
                st.image(fr["thumb"], use_container_width=True)
                st.write(f"Measured frame change: {a['motion'][outlier]:.2f}")
    else:
        st.success("No unusually large frame transitions were flagged by this measure.")
with evidence_right:
    st.markdown("#### Key findings")
    st.write(f"✓ Decoded and inspected {total:,} frames.")
    st.write(f"✓ Face detected in {sum(fr['face'] for fr in frames):,} frames.")
    st.write(f"✓ Mesh landmarks detected in {a['mesh_detected_frames']:,} frames.")
    st.write(f"✓ Video quality score: {a['quality']}/100.")
    st.warning("No trained deepfake classifier or rPPG physiology module is connected in this UI build. No REAL/FAKE verdict is produced.")

st.divider()
st.markdown("### 09 · Forensic report")
report = {
    "application": "PulseGuard AI Visual Forensics",
    "generated_at": datetime.now().isoformat(),
    "video": a["name"],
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
    "deepfake_classifier": "Not integrated",
    "physiological_analysis": "Not integrated in this UI build",
    "limitations": [
        "No trained deepfake classifier is connected.",
        "Regional patch measurements are visual colour features, not validated physiological ROIs.",
        "No rPPG or pulse measurements are generated.",
        "Artifact transition flags are review cues, not proof of manipulation."
    ]
}
st.download_button(
    "⬇ Export JSON forensic report",
    data=json.dumps(report, indent=2).encode(),
    file_name="pulseguard_forensic_report.json",
    mime="application/json"
)
st.caption("PulseGuard AI · Single-page visual forensics workspace · All displayed measurements are derived from the uploaded video.")
