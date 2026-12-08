import wave

import pytest

from modules import detectif_audio


def _write_wav(path, duration_seconds=2):
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\0\0" * (16000 * duration_seconds))


def test_extract_audio_invokes_local_ffmpeg_and_returns_wav(monkeypatch):
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        _write_wav(command[-1])

        class Completed:
            returncode = 0
            stderr = ""

        return Completed()

    monkeypatch.setattr(detectif_audio.imageio_ffmpeg, "get_ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(detectif_audio.subprocess, "run", fake_run)

    result = detectif_audio.extract_audio_from_video(b"video", "clip.mp4")

    assert result.startswith(b"RIFF")
    assert commands[0][commands[0].index("-map") + 1] == "0:a:0"
    assert commands[0][commands[0].index("-ac") + 1] == "1"
    assert commands[0][commands[0].index("-ar") + 1] == "16000"


def test_extract_audio_rejects_audio_over_api_duration_limit(monkeypatch):
    def fake_run(command, **kwargs):
        _write_wav(command[-1], duration_seconds=3)

        class Completed:
            returncode = 0
            stderr = ""

        return Completed()

    monkeypatch.setattr(detectif_audio.imageio_ffmpeg, "get_ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(detectif_audio.subprocess, "run", fake_run)

    with pytest.raises(detectif_audio.AudioExtractionError, match="5-minute limit"):
        detectif_audio.extract_audio_from_video(
            b"video",
            "clip.mp4",
            max_duration_seconds=2,
        )


def test_detectif_upload_sends_only_audio_and_validates_result(monkeypatch):
    class FakeResponse:
        status_code = 200
        headers = {"X-Request-Id": "req_test"}

        @staticmethod
        def json():
            return {
                "request_id": "req_test",
                "operation_id": "op_test",
                "model": {"name": "aletheia"},
                "result": {
                    "verdict": "fake",
                    "score": 0.91,
                    "duration_seconds": 12.0,
                    "segments": [{
                        "start": 0,
                        "end": 4,
                        "score": 0.92,
                        "verdict": "fake",
                    }],
                },
                "credits": {"charged": 50},
            }

    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse()

    monkeypatch.setattr(detectif_audio.requests, "post", fake_post)

    result = detectif_audio.detect_audio_deepfake(b"RIFF audio", "secret")

    url, request = calls[0]
    assert url == detectif_audio.API_URL
    assert request["headers"]["Authorization"] == "Bearer secret"
    assert len(request["headers"]["Idempotency-Key"]) == len("pulseguard-") + 64
    assert request["files"]["file"] == (
        "extracted_audio.wav",
        b"RIFF audio",
        "audio/wav",
    )
    assert result["verdict"] == "FAKE"
    assert result["score"] == 0.91
    assert result["credits_charged"] == 50


def test_detectif_http_errors_include_provider_message_and_request_id(monkeypatch):
    class FakeResponse:
        status_code = 422
        headers = {}

        @staticmethod
        def json():
            return {
                "error": {
                    "code": "insufficient_speech",
                    "message": "At least 2 seconds of speech are required.",
                },
                "request_id": "req_error",
            }

    monkeypatch.setattr(detectif_audio.requests, "post", lambda *args, **kwargs: FakeResponse())

    with pytest.raises(detectif_audio.DetectifAPIError) as exc:
        detectif_audio.detect_audio_deepfake(b"RIFF audio", "secret")

    assert "insufficient_speech" in str(exc.value)
    assert "req_error" in str(exc.value)


def test_detectif_rejects_invalid_success_score(monkeypatch):
    class FakeResponse:
        status_code = 200
        headers = {}

        @staticmethod
        def json():
            return {"result": {"verdict": "real", "score": 1.5}}

    monkeypatch.setattr(detectif_audio.requests, "post", lambda *args, **kwargs: FakeResponse())

    with pytest.raises(detectif_audio.DetectifAPIError, match="invalid audio score"):
        detectif_audio.detect_audio_deepfake(b"RIFF audio", "secret")
