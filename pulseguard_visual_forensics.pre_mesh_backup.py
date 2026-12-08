import streamlit as st
import cv2
import numpy as np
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
    initial_sidebar_state="expanded"
)

# ---------- DESIGN ----------
st.markdown("""
<style>
.stApp {background:#F4F1EA;color:#1B1A17}
[data-testid="stSidebar"] {background:#191A19;color:#F4F1EA}
[data-testid="stSidebar"] * {color:#F4F1EA}
.block-container {padding:1.2rem 1.4rem;max-width:1800px}
h1,h2,h3 {color:#171717}
.panel {
 background:#191A19;color:#F5F1E9;border:1px solid #343434;
 border-radius:10px;padding:14px;margin-bottom:10px;
}
.panel h3,.panel h4 {color:#F5F1E9}
.metric {
 background:#202120;border:1px solid #3A3A38;border-radius:10px;
 padding:14px;text-align:center;color:white
}
.metric b {font-size:25px}
.small {font-size:12px;color:#AAA}
.verdict {
 background:#E5F2E7;color:#17683A;border:1px solid #83B995;
 border-radius:10px;padding:16px;font-size:22px;font-weight:700
}
.stButton button {border-radius:8px}
hr {border-color:#D4CCBE}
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
    try:
        import mediapipe as mp
        mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
    except Exception:
        mesh = None

    frames = []
    brightness_values = []
    sharpness_values = []
    motion_values = []
    face_flags = []
    transition_values = []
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
        face_flags.append(face is not None and getattr(face, 'size', 0) > 0)

        annotated = frame.copy()
        patches = []

        if face is not None:
            x, y, w, h = map(int, face)
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (50, 220, 100), 2)

            # Approximate forehead and cheek regions from the detected face box.
            # These are visual ROI estimates, not physiological measurements.
            regions = [
                ("F1", x+.20*w, y+.12*h, .15*w, .13*h, (255,150,40)),
                ("F2", x+.38*w, y+.12*h, .15*w, .13*h, (255,150,40)),
                ("F3", x+.56*w, y+.12*h, .15*w, .13*h, (255,150,40)),
                ("F4", x+.73*w, y+.12*h, .12*w, .13*h, (255,150,40)),
                ("L1", x+.08*w, y+.48*h, .20*w, .17*h, (70,220,90)),
                ("L2", x+.12*w, y+.65*h, .20*w, .15*h, (70,220,90)),
                ("L3", x+.20*w, y+.78*h, .18*w, .12*h, (70,220,90)),
                ("R1", x+.72*w, y+.48*h, .20*w, .17*h, (30,155,255)),
                ("R2", x+.68*w, y+.65*h, .20*w, .15*h, (30,155,255)),
                ("R3", x+.62*w, y+.78*h, .18*w, .12*h, (30,155,255))
            ]

            for name, rx, ry, rw, rh, color in regions:
                rx, ry, rw, rh = int(rx), int(ry), int(rw), int(rh)
                x1, y1 = max(0,rx), max(0,ry)
                x2, y2 = min(width,rx+rw), min(height,ry+rh)
                if x2 > x1 and y2 > y1:
                    patches.append({
                        "name": name,
                        "image": frame[y1:y2, x1:x2].copy()
                    })
                    cv2.rectangle(annotated,(x1,y1),(x2,y2),color,2)
                    cv2.putText(annotated,name,(x1,y1-4),
                                cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)

            if mesh is not None:
                try:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = mesh.process(rgb)
                    if result.multi_face_landmarks is not None and len(result.multi_face_landmarks) > 0:
                        for landmarks in result.multi_face_landmarks:
                            for p in landmarks.landmark:
                                px, py = int(p.x*width), int(p.y*height)
                                if 0 <= px < width and 0 <= py < height:
                                    cv2.circle(annotated,(px,py),1,(225,225,225),-1)
                except Exception:
                    pass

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
            "face": face is not None,
            "patches": patches if frame_index == 0 else []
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
        "patches": frames[0]["patches"]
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

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("## 🛡️ PulseGuard AI")
    st.caption("Deepfake Detection & Digital Forensics")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Visual Forensics", "Physiological Analysis",
         "Video Quality", "Timeline & Evidence", "Forensic Report"],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption("VISUAL FORENSICS WORKSPACE")
    st.caption("Upload a video to begin analysis.")

st.title(page)
st.caption("Frame-by-frame video analysis and digital forensic evidence")

upload = st.file_uploader(
    "Upload video",
    type=["mp4", "mov", "avi", "mkv", "webm"],
    help="Analysis is performed on the uploaded video."
)

if upload is not None:
    signature = f"{upload.name}_{upload.size}"
    if st.session_state.get("signature") != signature:
        with st.spinner("Extracting and analysing video frames..."):
            try:
                st.session_state.analysis = analyse_video(upload)
                st.session_state.signature = signature
            except Exception as e:
                import traceback
                st.error(f"Video analysis failed: {e}")
                st.code(traceback.format_exc())
                st.stop()

if "analysis" not in st.session_state:
    st.info("Upload a video to populate the forensic workspace with real frame and quality data.")
    st.stop()

a = st.session_state.analysis
frames = a["frames"]
total = len(frames)

# ---------- TOP METADATA ----------
m1,m2,m3,m4 = st.columns(4)
m1.metric("Frames analysed", f"{total:,}")
m2.metric("Video duration", fmt_time(a["duration"]))
m3.metric("Frame rate", f"{a['fps']:.2f} FPS" if a["fps"] else "Unknown")
m4.metric("Face detection", f"{a['face_rate']:.1f}%")

st.divider()

# ---------- OVERVIEW ----------
if page == "Overview":
    left,right = st.columns([1.25,1])
    with left:
        st.subheader("Video Preview")
        idx = st.slider("Select frame",0,total-1, min(total-1, int(a["fps"] or 1)))
        st.image(frames[idx]["full"], use_container_width=True)
        st.caption(f"Frame {idx+1} / {total}  ·  {fmt_time(frames[idx]['time'])}")
    with right:
        st.subheader("Video Quality Assessment")
        c1,c2 = st.columns(2)
        with c1:
            gauge("Lighting",a["lighting"])
            gauge("Face Detection",a["face_rate"])
        with c2:
            gauge("Stability",a["stability"])
            gauge("Sharpness",a["sharpness_score"])
        st.markdown(
            f'<div class="verdict">{"HIGH" if a["quality"] >= 80 else "MODERATE" if a["quality"] >= 55 else "LOW"} VIDEO QUALITY · {a["quality"]}/100</div>',
            unsafe_allow_html=True
        )
        st.caption("Quality score is a video-quality indicator, not a deepfake probability.")

    st.subheader("Frame Gallery")
    page_no = st.number_input("Gallery page",1,max(1,(total+9)//10),1)
    start = (int(page_no)-1)*10
    cols = st.columns(5)
    for j,fr in enumerate(frames[start:start+10]):
        with cols[j%5]:
            st.image(fr["thumb"],use_container_width=True)
            st.caption(f"Frame {fr['index']+1} · {fmt_time(fr['time'])}")

    st.subheader("Frame-to-Frame Comparison")
    compare = st.slider("Comparison frame",1,total-1, min(1,total-1)) if total > 1 else 0
    if total > 1:
        c1,c2 = st.columns(2)
        with c1:
            st.image(frames[compare-1]["full"],use_container_width=True)
            st.caption(f"Frame {compare} · {fmt_time(frames[compare-1]['time'])}")
        with c2:
            st.image(frames[compare]["full"],use_container_width=True)
            st.caption(f"Frame {compare+1} · {fmt_time(frames[compare]['time'])}")

# ---------- VISUAL FORENSICS ----------
elif page == "Visual Forensics":
    st.subheader("Frame-by-Frame Visual Forensics")
    idx = st.slider("Frame index",0,total-1,0)
    fr = frames[idx]
    c1,c2 = st.columns([1.5,1])
    with c1:
        st.image(fr["full"],use_container_width=True)
        st.caption(f"Frame {idx+1} · {fmt_time(fr['time'])}")
    with c2:
        st.markdown('<div class="panel"><h3>Frame Details</h3>',unsafe_allow_html=True)
        st.write("Frame index:",f"{idx+1} / {total}")
        st.write("Timestamp:",fmt_time(fr["time"]))
        st.write("Face detection:","Success" if fr["face"] else "Not detected")
        st.write("Face mesh:","Available" if a["mesh_available"] else "Not installed / unavailable")
        st.write("Patch extraction:","Approximate face regions" if fr["face"] else "Unavailable")
        st.markdown("</div>",unsafe_allow_html=True)
        st.markdown('<div class="panel"><h3>Model Predictions</h3><p>Not integrated in this hackathon UI build.</p><p>REAL / FAKE verdict is not generated without a classifier.</p></div>',unsafe_allow_html=True)

    st.subheader("Ten-Region Visual Patch Preview")
    st.caption("Approximate image crops from the detected face box. These are not validated physiological ROIs.")
    patch_frame = next((x for x in frames if x["patches"]),None)
    if patch_frame:
        cols = st.columns(10)
        for i,p in enumerate(patch_frame["patches"]):
            with cols[i]:
                st.image(cv2.cvtColor(p["image"],cv2.COLOR_BGR2RGB),use_container_width=True)
                st.caption(p["name"])
    else:
        st.warning("No face was detected in the first frame. No patch crops are available.")

    st.subheader("Facial Mesh & ROIs")
    st.write("Mesh overlay is drawn when MediaPipe Face Mesh is available. The coloured rectangles indicate approximate facial regions.")

# ---------- PHYSIOLOGY ----------
elif page == "Physiological Analysis":
    st.subheader("Physiological Analysis")
    st.warning(
        "The current hackathon UI build does not calculate rPPG signals. "
        "A face crop or facial mesh cannot be treated as a pulse measurement. "
        "Connect your existing physiology module before showing BPM, POS waveforms "
        "or physiological authenticity conclusions."
    )
    st.write("Detected face in analysed frames:",f"{sum(a['face_rate'] > 0 for _ in [0])}")
    st.write("Facial mesh available:", "Yes" if a["mesh_available"] else "No")
    st.write("Physiological verdict: Not available")

# ---------- VIDEO QUALITY ----------
elif page == "Video Quality":
    st.subheader("Video Quality Assessment")
    c1,c2,c3,c4 = st.columns(4)
    with c1: gauge("Lighting",a["lighting"])
    with c2: gauge("Face Detection",a["face_rate"])
    with c3: gauge("Stability",a["stability"])
    with c4: gauge("Sharpness",a["sharpness_score"])
    st.metric("Overall video quality",f"{a['quality']}/100")
    st.write(f"Resolution: {a['width']} × {a['height']}")
    st.write(f"FPS: {a['fps']:.2f}" if a["fps"] else "FPS: unavailable")
    st.write(f"Frames decoded: {total} / reported {a['reported_frames']}")
    st.write(f"Average brightness: {np.mean(a['brightness']):.2f}")
    st.write(f"Average blur measure (Laplacian variance): {np.mean(a['sharpness']):.2f}")
    st.write(f"Average frame motion (mean absolute pixel difference): {np.mean(a['motion']):.2f}")
    st.caption("These are measured video-quality indicators. They are not calibrated deepfake confidence scores.")

# ---------- TIMELINE ----------
elif page == "Timeline & Evidence":
    st.subheader("Video Timeline")
    st.write(f"Total decoded frames: {total}")
    st.write(f"Face detected in {sum(fr['face'] for fr in frames)} frames.")
    st.write(f"Large frame-transition outliers: {len(a['transition_outliers'])}")
    st.caption("Transition outliers indicate large visual changes between adjacent frames, not proof of manipulation.")
    if a["transition_outliers"]:
        for i in a["transition_outliers"][:100]:
            st.write(f"Frame {i+1} · {fmt_time(frames[i]['time'])} · Large adjacent-frame change")
    else:
        st.success("No unusually large adjacent-frame changes detected by this simple measure.")

    st.subheader("Search Frame Gallery")
    search = st.text_input("Search frame number or timestamp")
    filtered = frames
    if search.strip():
        filtered = [
            f for f in frames
            if search.strip() in str(f["index"]+1)
            or search.strip() in fmt_time(f["time"])
        ]
    st.caption(f"{len(filtered)} matching frames")
    for f in filtered[:30]:
        with st.expander(f"Frame {f['index']+1} · {fmt_time(f['time'])}"):
            st.image(f["full"],use_container_width=True)
            st.write("Face detected:",f["face"])

# ---------- REPORT ----------
elif page == "Forensic Report":
    st.subheader("Forensic Analysis Report")
    report = {
        "application": "PulseGuard AI Visual Forensics",
        "generated_at": datetime.now().isoformat(),
        "video": a["name"],
        "resolution": [a["width"],a["height"]],
        "fps": a["fps"],
        "duration_seconds": a["duration"],
        "reported_frames": a["reported_frames"],
        "decoded_frames": total,
        "face_detection_rate_percent": a["face_rate"],
        "lighting_score": a["lighting"],
        "stability_score": a["stability"],
        "sharpness_score": a["sharpness_score"],
        "video_quality_score": a["quality"],
        "transition_outlier_frames": [i+1 for i in a["transition_outliers"]],
        "mesh_available": a["mesh_available"],
        "deepfake_classifier": "Not integrated",
        "physiological_analysis": "Not integrated in this UI build",
        "limitations": [
            "No trained deepfake classifier is connected.",
            "Approximate face-box patches are not validated physiological ROIs.",
            "No rPPG or pulse measurements are generated.",
            "Frame-transition outliers are not proof of manipulation."
        ]
    }
    st.json(report)
    st.download_button(
        "⬇ Download JSON Forensic Report",
        data=json.dumps(report,indent=2).encode(),
        file_name="pulseguard_forensic_report.json",
        mime="application/json"
    )

st.divider()
st.caption("PulseGuard AI · Visual Forensics Workspace · Evidence is derived from the uploaded video.")
