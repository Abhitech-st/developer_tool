"""media_ai_toolkit.pipeline — Integrated end-to-end media analysis, framing, and subtitle pipeline."""

from pathlib import Path
from typing import Any, Optional

import numpy as np

from media_ai_toolkit.audio_signal import (
    analyze_energy,
    cleanup_temp_audio,
    detect_silence,
    extract_audio,
    extract_audio_chunked,
    get_peak_segments,
)
from media_ai_toolkit.face_framing import FaceTracker, auto_detect_framing
from media_ai_toolkit.io_utils import probe_video
from media_ai_toolkit.subtitles import create_karaoke_ass, create_teaser_ass
from media_ai_toolkit.youtube_meta import (
    annotate_and_align_clips_with_metadata,
    extract_metadata_clip_candidates,
    load_youtube_metadata_for_video,
)
from media_ai_toolkit.youtube_upload import generate_metadata_for_clip


def analyze_media(video_path: str, url: Optional[str] = None, chunk_seconds: float = 900.0) -> dict[str, Any]:
    """
    Run integrated probe, YouTube metadata loading, and chunk-resilient audio signal analysis.
    """
    info = probe_video(video_path)
    duration = float(info.get("duration") or 0.0)
    has_audio = bool(info.get("has_audio", True))
    yt_meta = load_youtube_metadata_for_video(video_path=video_path, url=url)

    times = np.array([], dtype=np.float64)
    energy = np.array([], dtype=np.float32)
    if has_audio and duration > chunk_seconds:
        times, energy = extract_audio_chunked(video_path, duration, chunk_seconds=chunk_seconds)
    else:
        wav_path = ""
        try:
            wav_path = extract_audio(video_path)
            times, energy = analyze_energy(wav_path)
        finally:
            cleanup_temp_audio(wav_path)

    return {
        "video_info": info,
        "duration": duration,
        "youtube_metadata": yt_meta,
        "times": times,
        "energy": energy,
        "silences": detect_silence(times, energy) if len(energy) > 0 else [],
        "peaks": get_peak_segments(times, energy) if len(energy) > 0 else [],
    }


def plan_clips(
    analysis: dict[str, Any],
    num_clips: int = 3,
    min_dur: float = 15.0,
    max_dur: float = 60.0,
) -> list[dict[str, Any]]:
    """
    Generate non-overlapping clip windows from YouTube metadata hotspots/chapters and audio peaks.
    """
    duration = float(analysis.get("duration") or 0.0)
    yt_meta = analysis.get("youtube_metadata")
    clips: list[dict[str, Any]] = []

    if yt_meta and yt_meta.get("success"):
        clips.extend(extract_metadata_clip_candidates(yt_meta, num_clips=num_clips, min_dur=min_dur, max_dur=max_dur))

    for idx, (ps, pe) in enumerate(analysis.get("peaks") or []):
        if len(clips) >= num_clips * 2:
            break
        start = max(0.0, float(ps))
        end = min(duration, max(start + min_dur, min(start + max_dur, float(pe) + 5.0)))
        if end - start >= min(min_dur, max(2.0, duration)):
            clips.append({
                "start": round(start, 2),
                "end": round(end, 2),
                "score": 0.75,
                "title": f"Audio Peak #{idx + 1}",
                "source": "audio_peak",
            })

    if not clips and duration > 0:
        end = min(duration, max_dur)
        clips.append({"start": 0.0, "end": round(end, 2), "score": 0.6, "title": "Highlight #1", "source": "fallback"})

    if yt_meta and yt_meta.get("success") and clips:
        clips = annotate_and_align_clips_with_metadata(clips, yt_meta, min_dur=int(min_dur), max_dur=int(max_dur))

    clips.sort(key=lambda c: float(c.get("score", 0.0)), reverse=True)
    selected: list[dict[str, Any]] = []
    for c in clips:
        if len(selected) >= num_clips:
            break
        if not any(min(c["end"], k["end"]) > max(c["start"], k["start"]) for k in selected):
            selected.append(c)
    selected.sort(key=lambda c: float(c["start"]))
    return selected


def prepare_clip_assets(
    video_path: str,
    clip: dict[str, Any],
    output_dir: str | Path,
    clip_index: int = 1,
    total_clips: int = 1,
    model_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """
    Prepare framing, face-tracking center, ASS subtitles, and YouTube upload metadata for one clip.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = float(clip["start"])
    end = float(clip["end"])
    dur = max(0.5, end - start)

    framing = auto_detect_framing(video_path, start, end, model_path=model_path)
    tracker = FaceTracker(model_path=model_path)
    face_cx = tracker.compute_smoothed_pan(tracker.detect_face_centers(video_path, start, end))

    ass_path = out_dir / f"clip_{clip_index:02d}.ass"
    words = clip.get("words") or []
    title = str(clip.get("title") or f"Highlight #{clip_index}")
    if words:
        create_karaoke_ass(str(ass_path), words, dur, hook_title=title, is_split=(framing == "split"))
    else:
        create_teaser_ass(str(ass_path), title, dur)

    yt_meta = generate_metadata_for_clip(title, clip_index, total_clips)
    return {
        "framing": framing,
        "face_center_x": face_cx,
        "subtitle_path": str(ass_path),
        "youtube_metadata": yt_meta,
    }
