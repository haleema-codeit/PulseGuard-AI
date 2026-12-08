"""Opt-in Detectif.ai audio deepfake detection integration."""

from __future__ import annotations

import hashlib
import math
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import requests


API_URL = "https://platform.detectif.ai/v1/deepfake/detect"
MAX_AUDIO_SECONDS = 300
MAX_AUDIO_BYTES = 100 * 1024 * 1024


class AudioExtractionError(RuntimeError):
    """Raised when a usable audio track cannot be extracted locally."""


class DetectifAPIError(RuntimeError):
    """Raised when the Detectif.ai request or response is unsuccessful."""


def extract_audio_from_video(
    video_bytes: bytes,
    video_name: str,
    max_duration_seconds: int = MAX_AUDIO_SECONDS,
) -> bytes:
    """Extract mono 16 kHz WAV locally; reject audio beyond the API's limit."""
    if not video_bytes:
        raise AudioExtractionError("The uploaded video is empty.")

    suffix = Path(video_name).suffix.lower()
    if not suffix or len(suffix) > 10:
        suffix = ".mp4"

    input_path = None
    output_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as source:
            source.write(video_bytes)
            input_path = Path(source.name)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as output:
            output_path = Path(output.name)

        try:
            ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        except (OSError, RuntimeError) as exc:
            raise AudioExtractionError(
                "The local FFmpeg binary is unavailable. Reinstall the app "
                "requirements to enable audio extraction."
            ) from exc

        command = [
            ffmpeg_path,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(input_path),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-t",
            str(max_duration_seconds + 1),
            "-c:a",
            "pcm_s16le",
            str(output_path),
        ]
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            raise AudioExtractionError(
                "Local audio extraction timed out; no audio was sent."
            ) from exc
        except OSError as exc:
            raise AudioExtractionError(
                f"Could not start local audio extraction: {exc}"
            ) from exc

        if completed.returncode != 0:
            detail = completed.stderr.strip().splitlines()
            message = detail[-1] if detail else "FFmpeg could not decode the video."
            raise AudioExtractionError(
                f"Could not extract an audio track locally: {message}"
            )

        try:
            with wave.open(str(output_path), "rb") as wav_file:
                frame_rate = wav_file.getframerate()
                duration = wav_file.getnframes() / frame_rate if frame_rate else 0
        except (OSError, wave.Error) as exc:
            raise AudioExtractionError(
                "The video did not produce a readable audio track; no audio was sent."
            ) from exc

        if duration <= 0:
            raise AudioExtractionError(
                "The video contains no usable audio; no audio was sent."
            )
        if duration > max_duration_seconds:
            raise AudioExtractionError(
                "The extracted audio exceeds Detectif.ai's 5-minute limit; "
                "no audio was sent."
            )

        audio_bytes = output_path.read_bytes()
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise AudioExtractionError(
                "The extracted audio exceeds Detectif.ai's 100 MB upload limit; "
                "no audio was sent."
            )
        return audio_bytes
    finally:
        if input_path is not None:
            input_path.unlink(missing_ok=True)
        if output_path is not None:
            output_path.unlink(missing_ok=True)


def detect_audio_deepfake(audio_bytes: bytes, api_key: str) -> dict[str, Any]:
    """Upload audio only and validate the documented Detectif.ai response."""
    if not api_key.strip():
        raise DetectifAPIError("DETECTIF_API_KEY is not configured.")
    if not audio_bytes:
        raise DetectifAPIError("There is no extracted audio to submit.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise DetectifAPIError("The extracted audio exceeds the 100 MB API limit.")

    idempotency_key = "pulseguard-" + hashlib.sha256(audio_bytes).hexdigest()
    try:
        response = requests.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "Idempotency-Key": idempotency_key,
            },
            files={
                "file": ("extracted_audio.wav", audio_bytes, "audio/wav"),
            },
            timeout=(15, 300),
        )
    except requests.RequestException as exc:
        raise DetectifAPIError(
            f"Could not reach Detectif.ai: {exc}"
        ) from exc

    try:
        payload = response.json()
    except ValueError:
        payload = None

    if not 200 <= response.status_code < 300:
        error_data = payload.get("error") if isinstance(payload, dict) else None
        error = error_data if isinstance(error_data, dict) else {}
        detail = error.get("message") or f"HTTP {response.status_code}"
        code = error.get("code")
        request_id = (
            payload.get("request_id")
            if isinstance(payload, dict)
            else response.headers.get("X-Request-Id")
        )
        code_text = f" ({code})" if code else ""
        request_text = f" Request ID: {request_id}." if request_id else ""
        raise DetectifAPIError(
            f"Detectif.ai rejected the audio{code_text}: {detail}.{request_text}"
        )

    if not isinstance(payload, dict) or not isinstance(payload.get("result"), dict):
        raise DetectifAPIError("Detectif.ai returned an invalid response.")

    api_result = payload["result"]
    verdict = api_result.get("verdict")
    score = api_result.get("score")
    if not isinstance(verdict, str) or verdict not in {"real", "fake"}:
        raise DetectifAPIError(
            "Detectif.ai returned an unsupported audio verdict."
        )
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        or not 0 <= score <= 1
    ):
        raise DetectifAPIError("Detectif.ai returned an invalid audio score.")

    segments = api_result.get("segments", [])
    if not isinstance(segments, list):
        raise DetectifAPIError("Detectif.ai returned invalid audio segments.")
    for segment in segments:
        if not isinstance(segment, dict):
            raise DetectifAPIError("Detectif.ai returned invalid audio segments.")
        start, end = segment.get("start"), segment.get("end")
        segment_score = segment.get("score")
        segment_verdict = segment.get("verdict")
        if (
            isinstance(start, bool)
            or not isinstance(start, (int, float))
            or not math.isfinite(start)
            or isinstance(end, bool)
            or not isinstance(end, (int, float))
            or not math.isfinite(end)
            or start < 0
            or end < start
            or isinstance(segment_score, bool)
            or not isinstance(segment_score, (int, float))
            or not math.isfinite(segment_score)
            or not 0 <= segment_score <= 1
            or not isinstance(segment_verdict, str)
            or segment_verdict not in {"real", "fake"}
        ):
            raise DetectifAPIError("Detectif.ai returned invalid audio segments.")

    credits = payload.get("credits")
    model = payload.get("model")
    return {
        "status": "available",
        "verdict": verdict.upper(),
        "score": float(score),
        "duration_seconds": api_result.get("duration_seconds"),
        "scored_seconds": api_result.get("scored_seconds"),
        "segments": segments,
        "request_id": payload.get("request_id")
        or response.headers.get("X-Request-Id"),
        "operation_id": payload.get("operation_id"),
        "model": model if isinstance(model, dict) else None,
        "credits_charged": (
            credits.get("charged") if isinstance(credits, dict) else None
        ),
        "score_semantics": api_result.get("score_semantics"),
    }
