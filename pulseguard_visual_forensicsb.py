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