"""V3 regional rPPG inference matching the PulseGuard training pipeline."""

from pathlib import Path
import os

import cv2
import joblib
import numpy as np
import pandas as pd

from scipy.signal import butter, sosfiltfilt, detrend, welch
from scipy.stats import skew, kurtosis


MODEL_PATH = Path(
    os.path.expanduser(
        "~/PulseGuard/model_results_v3/pulseguard_model_v3_regional.pkl"
    )
)

REGIONS = {
    "forehead": 10,
    "cheek_left": 116,
    "cheek_right": 345,
}

PATCH_RADIUS = 18
TARGET_FPS = 30.0


def get_patch_rgb(frame, landmark, radius=PATCH_RADIUS):
    height, width = frame.shape[:2]
    x, y = landmark

    x1 = max(0, x - radius)
    x2 = min(width, x + radius)
    y1 = max(0, y - radius)
    y2 = min(height, y + radius)

    if x2 <= x1 or y2 <= y1:
        return np.array([np.nan, np.nan, np.nan])

    patch = frame[y1:y2, x1:x2]

    if patch.size == 0:
        return np.array([np.nan, np.nan, np.nan])

    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
    return np.median(rgb.reshape(-1, 3), axis=0)


def fill_short_gaps(values, fps):
    values = np.asarray(values, dtype=float)

    valid = np.all(np.isfinite(values), axis=1)
    coverage = float(np.mean(valid))

    if coverage < 0.80:
        return None

    missing = ~valid
    max_gap = 0
    current_gap = 0

    for is_missing in missing:
        if is_missing:
            current_gap += 1
            max_gap = max(max_gap, current_gap)
        else:
            current_gap = 0

    if max_gap > int(0.5 * fps):
        return None

    indices = np.arange(len(values))
    filled = np.column_stack([
        np.interp(indices, indices[valid], values[valid, channel])
        for channel in range(3)
    ])

    return filled, coverage, max_gap / fps


def bandpass_filter(signal, fps):
    if fps <= 0 or 3.0 >= fps / 2.0:
        return None

    try:
        sos = butter(
            3, [0.7, 3.0],
            btype="bandpass",
            fs=fps,
            output="sos"
        )

        filtered = sosfiltfilt(sos, signal)
        filtered = detrend(filtered)

        return filtered if np.all(np.isfinite(filtered)) else None

    except Exception:
        return None


def pos_signal(rgb_values, fps):
    rgb_values = np.asarray(rgb_values, dtype=float)

    if len(rgb_values) < int(fps * 5):
        return None

    window = int(round(fps * 1.6))
    step = max(1, window // 2)

    if window < 2 or len(rgb_values) < window:
        return None

    starts = list(range(0, len(rgb_values) - window + 1, step))
    final_start = len(rgb_values) - window

    if not starts or starts[-1] != final_start:
        starts.append(final_start)

    accumulated = np.zeros(len(rgb_values), dtype=float)
    weights = np.zeros(len(rgb_values), dtype=float)

    hann = np.hanning(window) + 1e-3

    for start in starts:
        segment = rgb_values[start:start + window]

        mean_rgb = np.mean(segment, axis=0)

        if np.any(np.abs(mean_rgb) < 1e-8):
            continue

        normalized = segment / mean_rgb

        red = normalized[:, 0]
        green = normalized[:, 1]
        blue = normalized[:, 2]

        s1 = green - blue
        s2 = green + blue - 2.0 * red

        std_s1 = np.std(s1)
        std_s2 = np.std(s2)

        if std_s2 < 1e-8:
            continue

        h = s1 + (std_s1 / std_s2) * s2
        h = h - np.mean(h)

        accumulated[start:start + window] += h * hann
        weights[start:start + window] += hann

    if np.any(weights <= 0):
        return None

    combined = accumulated / weights

    if np.std(combined) < 1e-8:
        return None

    return bandpass_filter(combined, fps)


def extract_features(values, fps):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    result = {
        "valid": 0,
        "mean": 0,
        "std": 0,
        "rms": 0,
        "range": 0,
        "skewness": 0,
        "kurtosis": 0,
        "dominant_bpm": 0,
        "peak_strength": 0,
        "spectral_entropy": 0,
    }

    if len(x) < 90 or fps <= 0:
        return result

    x = detrend(x)
    std = np.std(x)

    if std < 1e-8:
        return result

    result["valid"] = 1
    result["mean"] = float(np.mean(x))
    result["std"] = float(std)
    result["rms"] = float(np.sqrt(np.mean(x ** 2)))
    result["range"] = float(np.max(x) - np.min(x))
    result["skewness"] = float(skew(x))
    result["kurtosis"] = float(kurtosis(x))

    frequencies, power = welch(
        x,
        fs=fps,
        nperseg=min(len(x), int(fps * 8))
    )

    mask = (frequencies >= 0.7) & (frequencies <= 3.0)

    if not np.any(mask):
        return result

    band_power = power[mask]
    band_freq = frequencies[mask]
    total_power = np.sum(band_power)

    if total_power <= 1e-15:
        return result

    peak_index = np.argmax(band_power)

    result["dominant_bpm"] = float(
        band_freq[peak_index] * 60
    )

    result["peak_strength"] = float(
        band_power[peak_index] / total_power
    )

    probabilities = band_power / total_power

    entropy = -np.sum(
        probabilities * np.log(probabilities + 1e-12)
    )

    result["spectral_entropy"] = float(
        entropy / np.log(len(probabilities))
        if len(probabilities) > 1 else 0
    )

    return result


def safe_correlation(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    n = min(len(a), len(b))
    a, b = a[:n], b[:n]

    if n < 10:
        return 0.0

    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0

    value = np.corrcoef(a, b)[0, 1]

    return float(value) if np.isfinite(value) else 0.0


def extract_video_signals(video_path):
    try:
        import mediapipe as mp
    except Exception as exc:
        raise RuntimeError(f"MediaPipe unavailable: {exc}") from exc

    try:
        face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    except Exception as exc:
        raise RuntimeError(f"Could not initialize MediaPipe Face Mesh: {exc}") from exc

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        face_mesh.close()
        raise RuntimeError("Could not open uploaded video.")

    source_fps = capture.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(source_fps) or source_fps < 10:
        source_fps = 30.0

    sample_interval = 1.0 / min(source_fps, TARGET_FPS)

    rgb_traces = {name: [] for name in REGIONS}
    timestamps = []

    frame_index = 0
    next_sample_time = 0.0

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            timestamp = frame_index / source_fps
            frame_index += 1

            if timestamp + 1e-6 < next_sample_time:
                continue

            next_sample_time += sample_interval

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb_frame)

            if result.multi_face_landmarks:
                landmarks = result.multi_face_landmarks[0].landmark
                height, width = frame.shape[:2]

                for name, landmark_id in REGIONS.items():
                    point = landmarks[landmark_id]

                    x = int(round(point.x * width))
                    y = int(round(point.y * height))

                    rgb_traces[name].append(
                        get_patch_rgb(frame, (x, y))
                    )
            else:
                for name in REGIONS:
                    rgb_traces[name].append(
                        np.array([np.nan, np.nan, np.nan])
                    )

            timestamps.append(timestamp)

    finally:
        capture.release()
        face_mesh.close()

    if len(timestamps) < 90:
        raise RuntimeError(
            "Video is too short for V3 analysis. "
            "At least 90 sampled frames are required."
        )

    timestamps = np.asarray(timestamps, dtype=float)
    deltas = np.diff(timestamps)
    deltas = deltas[np.isfinite(deltas) & (deltas > 0)]

    if len(deltas) == 0:
        raise RuntimeError("Could not calculate video sampling rate.")

    effective_fps = float(1.0 / np.median(deltas))

    signals = {}
    region_quality = {}

    for name in REGIONS:
        filled = fill_short_gaps(
            rgb_traces[name], effective_fps
        )

        if filled is None:
            signals[name] = None
            region_quality[name] = {
                "valid": False,
                "coverage": float(
                    np.mean(
                        np.all(
                            np.isfinite(rgb_traces[name]),
                            axis=1
                        )
                    )
                ),
            }
            continue

        rgb, coverage, max_gap = filled

        signal = pos_signal(rgb, effective_fps)

        signals[name] = signal

        region_quality[name] = {
            "valid": signal is not None,
            "coverage": float(coverage),
            "max_gap_seconds": float(max_gap),
        }

    return signals, effective_fps, region_quality, len(timestamps)


def predict_v3(video_path, model_path=MODEL_PATH):
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"V3 model not found: {model_path}"
        )

    artifact = joblib.load(model_path)
    model = artifact["model"]
    feature_names = artifact["features"]

    signals, fps, region_quality, sample_count = (
        extract_video_signals(video_path)
    )

    regional_names = [
        "forehead",
        "cheek_left",
        "cheek_right",
    ]

    feature_row = {}

    for name in regional_names:
        signal = signals[name]

        if signal is None:
            features = extract_features([], fps)
        else:
            features = extract_features(signal, fps)

        for feature_name, feature_value in features.items():
            feature_row[f"{name}_signal_{feature_name}"] = (
                feature_value
            )

    pairs = [
        ("forehead_left", "forehead", "cheek_left"),
        ("forehead_right", "forehead", "cheek_right"),
        ("left_right", "cheek_left", "cheek_right"),
    ]

    for pair_name, first, second in pairs:
        a = signals[first]
        b = signals[second]

        if a is None or b is None:
            correlation = 0.0
        else:
            correlation = safe_correlation(a, b)

        feature_row[f"correlation_{pair_name}"] = correlation

    valid_regions = sum(
        1 for name in regional_names
        if feature_row.get(f"{name}_signal_valid", 0) == 1
    )

    # Do not classify if any required facial region is invalid.
    if valid_regions < 3:
        return {
            "status": "INSUFFICIENT_SIGNAL",
            "prediction": None,
            "prediction_label": "INCONCLUSIVE",
            "fake_probability": None,
            "real_probability": None,
            "fps": fps,
            "sample_count": sample_count,
            "valid_regions": valid_regions,
            "region_quality": region_quality,
            "features": feature_row,
            "model_name": "V3 Regional (33 features)",
            "experimental": True,
        }

    feature_frame = pd.DataFrame(
        [[feature_row.get(name, 0.0) for name in feature_names]],
        columns=feature_names,
    )

    prediction = int(model.predict(feature_frame)[0])

    probabilities = model.predict_proba(feature_frame)[0]
    classes = list(model.classes_)

    fake_index = classes.index(1)
    fake_probability = float(probabilities[fake_index])

    return {
        "status": "OK",
        "prediction": prediction,
        "prediction_label": (
            "POTENTIAL DEEPFAKE" if prediction == 1 else "AUTHENTIC"
        ),
        "fake_probability": fake_probability,
        "real_probability": float(1.0 - fake_probability),
        "fps": fps,
        "sample_count": sample_count,
        "valid_regions": valid_regions,
        "region_quality": region_quality,
        "features": feature_row,
        "model_name": "V3 Regional (33 features)",
        "experimental": True,
    }