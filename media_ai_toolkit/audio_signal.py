"""media_ai_toolkit.audio_signal — Low-RAM pure-NumPy RMS, silent-WAV fallback, and chunked audio extraction."""

import os
import subprocess
import tempfile
import wave
import numpy as np

try:
    import soundfile as sf
except ImportError:
    sf = None

from media_ai_toolkit.io_utils import probe_video

AUDIO_SAMPLE_RATE = 22050
AUDIO_HOP_LENGTH = 512
ANALYSIS_CHUNK_DURATION = 60.0


def cleanup_temp_audio(wav_path: str) -> None:
    try:
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)
    except OSError:
        pass


def compute_rms_numpy(y: np.ndarray, frame_length: int, hop_length: int, center: bool = True) -> np.ndarray:
    """Compute per-frame RMS energy using pure NumPy (avoids numba JIT/cache hangs)."""
    y = np.asarray(y, dtype=np.float32).ravel()
    if y.size == 0:
        return np.zeros(0, dtype=np.float32)
    if center:
        pad = frame_length // 2
        y = np.pad(y, (pad, pad), mode="constant")
    if y.size < frame_length:
        y = np.pad(y, (0, frame_length - y.size), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(y, frame_length)[::hop_length]
    return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=-1)).astype(np.float32)


def extract_audio(video_path: str, sr: int = AUDIO_SAMPLE_RATE) -> str:
    """Extract mono WAV audio or synthesize a silent WAV if the video has no audio stream."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav", prefix="mat_audio_") as tmp:
        temp_wav = tmp.name

    has_audio = True
    duration = 1.0
    try:
        v_info = probe_video(str(video_path))
        has_audio = bool(v_info.get("has_audio", True))
        duration = max(0.5, min(float(v_info.get("duration") or 1.0), 1800.0))
    except Exception:
        pass

    if not has_audio:
        n_frames = int(sr * duration)
        with wave.open(temp_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(b"\x00\x00" * n_frames)
        return temp_wav

    cmd = ["ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", temp_wav]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=300)
    except Exception:
        cleanup_temp_audio(temp_wav)
        raise
    return temp_wav


def analyze_energy(wav_path: str, sr: int = AUDIO_SAMPLE_RATE, hop_length: int = AUDIO_HOP_LENGTH) -> tuple[np.ndarray, np.ndarray]:
    """Stream WAV chunks with soundfile and compute RMS energy via pure NumPy."""
    frame_length = hop_length * 4
    if sf is not None:
        rms_chunks = []
        with sf.SoundFile(wav_path) as f:
            block_size = int(sr * max(10.0, ANALYSIS_CHUNK_DURATION))
            while True:
                data = f.read(block_size, dtype="float32")
                if len(data) == 0:
                    break
                if data.ndim > 1:
                    data = np.mean(data, axis=1)
                rms_chunks.append(compute_rms_numpy(data, frame_length=frame_length, hop_length=hop_length, center=True))
        if rms_chunks:
            rms = np.concatenate(rms_chunks)
            times = np.arange(len(rms), dtype=np.float64) * hop_length / float(sr)
            return times, rms

    with wave.open(wav_path, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    rms = compute_rms_numpy(y, frame_length=frame_length, hop_length=hop_length, center=True)
    times = np.arange(len(rms), dtype=np.float64) * hop_length / float(sr)
    return times, rms


def extract_audio_chunked(video_path: str, duration: float, chunk_seconds: float = 900.0, sr: int = AUDIO_SAMPLE_RATE, hop_length: int = AUDIO_HOP_LENGTH) -> tuple[np.ndarray, np.ndarray]:
    """Extract and analyze audio energy in independent time chunks for partial-failure resilience."""
    all_times: list[np.ndarray] = []
    all_energy: list[np.ndarray] = []
    step = max(60.0, float(chunk_seconds))
    t_cursor = 0.0
    while t_cursor < max(1.0, float(duration)):
        seg_len = min(step, float(duration) - t_cursor)
        if seg_len < 1.0:
            break
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav", prefix="mat_chunk_") as tmp:
            chunk_wav = tmp.name
        try:
            cmd = ["ffmpeg", "-y", "-ss", f"{t_cursor:.2f}", "-i", str(video_path), "-t", f"{seg_len:.2f}", "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", chunk_wav]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=180)
            c_times, c_energy = analyze_energy(chunk_wav, sr=sr, hop_length=hop_length)
            if len(c_times) > 0:
                all_times.append(c_times + t_cursor)
                all_energy.append(c_energy)
        except Exception:
            pass
        finally:
            cleanup_temp_audio(chunk_wav)
        t_cursor += step
    if not all_times:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float32)
    return np.concatenate(all_times), np.concatenate(all_energy)


def detect_silence(times: np.ndarray, energy: np.ndarray, threshold: float = 0.02, min_duration: float = 0.6) -> list[tuple[float, float]]:
    if len(energy) == 0:
        return []
    is_silent = energy < threshold
    silences = []
    in_silence = False
    start_t = 0.0
    for i, silent in enumerate(is_silent):
        if silent and not in_silence:
            in_silence = True
            start_t = float(times[i])
        elif not silent and in_silence:
            in_silence = False
            end_t = float(times[i])
            if end_t - start_t >= min_duration:
                silences.append((start_t, end_t))
    if in_silence and float(times[-1]) - start_t >= min_duration:
        silences.append((start_t, float(times[-1])))
    return silences


def get_peak_segments(times: np.ndarray, energy: np.ndarray, top_percent: int = 30) -> list[tuple[float, float]]:
    if len(energy) == 0:
        return []
    thresh = np.percentile(energy, 100 - top_percent)
    is_peak = energy >= thresh
    peaks = []
    in_peak = False
    start_t = 0.0
    for i, pk in enumerate(is_peak):
        if pk and not in_peak:
            in_peak = True
            start_t = float(times[i])
        elif not pk and in_peak:
            in_peak = False
            if float(times[i]) - start_t >= 1.0:
                peaks.append((start_t, float(times[i])))
    if in_peak and float(times[-1]) - start_t >= 1.0:
        peaks.append((start_t, float(times[-1])))
    return peaks
