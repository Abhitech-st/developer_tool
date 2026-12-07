"""media_ai_toolkit.io_utils — Disk guards, atomic JSON persistence, FFmpeg probe, and yt-dlp download staging."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any


def check_ffmpeg() -> bool:
    """Check if FFmpeg and FFprobe are available on PATH or common Windows install locations."""
    winget_base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget_base.exists():
        for p in winget_base.glob("**/ffmpeg-*-full_build/bin"):
            if (p / "ffmpeg.exe").exists() and str(p) not in os.environ.get("PATH", ""):
                os.environ["PATH"] = str(p) + os.path.pathsep + os.environ["PATH"]
                break

    for cmd in ["ffmpeg", "ffprobe"]:
        try:
            subprocess.run([cmd, "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=10)
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return False
    return True


def ensure_free_disk_space(target_path: str, min_mb: int = 200) -> None:
    """Raise RuntimeError if free disk space at target_path is below min_mb."""
    p = Path(target_path).resolve()
    probe_target = p if p.exists() else p.parent
    while not probe_target.exists() and probe_target.parent != probe_target:
        probe_target = probe_target.parent
    usage = shutil.disk_usage(str(probe_target))
    free_mb = usage.free / (1024 * 1024)
    if free_mb < min_mb:
        raise RuntimeError(f"Insufficient disk space at '{probe_target}': {free_mb:.1f} MB free, need at least {min_mb} MB.")


def atomic_write_json(target_path: Path | str, data: Any, indent: int = 2) -> None:
    """Atomically write JSON to disk using a sibling temp file + os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=f".{dest.stem}_", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=indent, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x))
        os.replace(str(tmp_path), str(dest))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def probe_video(video_path: str) -> dict:
    """Use ffprobe to extract duration, width, height, fps, and codec info."""
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(video_path)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
    data = json.loads(result.stdout)

    fmt = data.get("format", {})
    duration = float(fmt.get("duration", 0))
    video_stream = None
    audio_stream = None
    for s in data.get("streams", []):
        if s.get("codec_type") == "video" and video_stream is None:
            video_stream = s
        elif s.get("codec_type") == "audio" and audio_stream is None:
            audio_stream = s

    width = int(video_stream.get("width", 0)) if video_stream else 0
    height = int(video_stream.get("height", 0)) if video_stream else 0
    fps = 30.0
    if video_stream and video_stream.get("r_frame_rate"):
        num, den = video_stream["r_frame_rate"].split("/")
        if float(den) > 0:
            fps = float(num) / float(den)

    return {
        "duration": duration,
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "video_codec": video_stream.get("codec_name", "unknown") if video_stream else "none",
        "audio_codec": audio_stream.get("codec_name", "unknown") if audio_stream else "none",
        "audio_channels": int(audio_stream.get("channels", 0)) if audio_stream else 0,
        "has_audio": audio_stream is not None,
    }


def download_video_from_url(url: str, output_dir: str | Path = "./downloads", min_free_mb: int = 300, fetch_metadata: bool = True) -> str:
    """Download a video via yt-dlp inside an isolated staging subfolder (and optionally save YouTube metadata sidecar)."""
    clean_url = (url or "").strip()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_space(str(out_dir), min_mb=min_free_mb)

    id_match = re.search(r'(?:v=|youtu\.be/|shorts/|embed/)([a-zA-Z0-9_-]{11})', clean_url)
    if id_match:
        vid_id = id_match.group(1)
        for existing in out_dir.glob(f"{vid_id}*.mp4"):
            if existing.is_file() and not existing.name.endswith((".temp.mp4", ".part")) and existing.stat().st_size > 1_000_000:
                if fetch_metadata and not (out_dir / f"{vid_id}_meta.json").exists():
                    try:
                        from media_ai_toolkit.youtube_meta import fetch_youtube_metadata
                        fetch_youtube_metadata(clean_url, timeout=15, save_sidecar_dir=str(out_dir))
                    except Exception:
                        pass
                return str(existing.resolve())

    stage_dir = out_dir / f".dl_{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    try:
        cmd = [
            sys.executable, "-m", "yt_dlp",
            "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
            "--merge-output-format", "mp4", "--no-playlist", "--windows-filenames", "--no-check-certificates",
            "--concurrent-fragments", "4", "--socket-timeout", "30", "--retries", "5", "--fragment-retries", "5",
            "--remote-components", "ejs:github", "--js-runtimes", "node",
            "-o", str(stage_dir / "%(id)s_%(title).40s.%(ext)s"),
            "--print", "after_move:filepath", clean_url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            err = res.stderr[-500:] if res.stderr else "Unknown yt-dlp error"
            raise RuntimeError(f"Download failed: {err.strip()}")
        staged_file = None
        for line in reversed([l.strip() for l in res.stdout.splitlines() if l.strip()]):
            p = Path(line)
            if p.exists() and p.is_file() and p.stat().st_size > 1000:
                staged_file = p
                break
        if staged_file is None:
            mp4s = [f for f in stage_dir.glob("*.mp4") if f.stat().st_size > 1000]
            if mp4s:
                staged_file = max(mp4s, key=lambda f: f.stat().st_mtime)
        if staged_file is None:
            raise FileNotFoundError("yt-dlp completed but no output MP4 was found.")
        final_dest = out_dir / staged_file.name
        if not (final_dest.exists() and final_dest.stat().st_size > 1000):
            shutil.move(str(staged_file), str(final_dest))
        if fetch_metadata and id_match:
            try:
                from media_ai_toolkit.youtube_meta import fetch_youtube_metadata
                fetch_youtube_metadata(clean_url, timeout=15, save_sidecar_dir=str(out_dir))
            except Exception:
                pass
        return str(final_dest.resolve())
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
