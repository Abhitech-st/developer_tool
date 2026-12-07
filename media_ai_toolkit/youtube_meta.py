"""
clipper/youtube_metadata.py — Lightweight YouTube Metadata Checker for Scene Clipping.

Extracts non-media YouTube metadata via yt-dlp (chapters, Most-Replayed heatmap peaks,
title, tags, categories, and description timestamps) without downloading video files.
Provides scene candidates, sponsor/intro filtering, and prompt context for AI & signal detectors.
"""

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Optional

import yt_dlp

_CACHE_LOCK = threading.Lock()
_META_CACHE: dict[str, dict[str, Any]] = {}
_MAX_CACHE_ENTRIES = 30

_SKIPPABLE_CHAPTER_KEYWORDS = (
    "intro", "opening", "theme song", "outro", "ending", "credits",
    "sponsor", "sponsored", "advertisement", "ad break", "promo",
    "subscribe", "merch", "patreon", "plug", "housekeeping",
)


def extract_youtube_video_id(text: str) -> Optional[str]:
    """Extract an 11-character YouTube video ID from a URL or downloaded filename."""
    if not text:
        return None
    m = re.search(r'(?:v=|youtu\.be/|shorts/|embed/|live/)([a-zA-Z0-9_-]{11})', text)
    if m:
        return m.group(1)
    # Check downloaded sidecar naming convention: <11-char-id>_<title>.mp4
    name = Path(text).name
    m2 = re.match(r'^([a-zA-Z0-9_-]{11})_', name)
    return m2.group(1) if m2 else None


def is_youtube_url(url: str) -> bool:
    """Return True if the string looks like a YouTube watch/shorts/youtu.be URL."""
    if not url:
        return False
    return bool(re.search(r'(?:youtube\.com|youtu\.be)', url, re.I))


def is_skippable_chapter(title: str) -> bool:
    """Heuristically identify intro/outro/sponsor chapters that make poor standalone clips."""
    low = (title or "").strip().lower()
    if not low:
        return False
    return any(re.search(rf'\b{re.escape(kw)}\b', low) for kw in _SKIPPABLE_CHAPTER_KEYWORDS)


def format_range_mmss(start: float, end: float) -> str:
    """Format (start, end) seconds as 'M:SS-M:SS' or 'H:MM:SS-H:MM:SS' for Custom Timestamps."""
    def _fmt(sec: float) -> str:
        t = max(0, int(round(sec)))
        h, rem = divmod(t, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

    return f"{_fmt(start)}-{_fmt(end)}"


def _parse_ts_to_seconds(ts_str: str) -> Optional[float]:
    parts = ts_str.strip().split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        return None
    return None


def parse_chapters_from_description(description: str, duration: float = 0.0) -> list[dict[str, Any]]:
    """
    Parse timestamped chapters from a YouTube description when official chapter metadata is absent.
    Supports patterns like '0:00 Intro', '01:23 - Topic Name', '(1:02:10) Finale'.
    """
    if not description:
        return []

    raw_points: list[tuple[float, str]] = []
    line_re = re.compile(r'^\s*[\(\[]?((?:\d{1,2}:)?\d{1,2}:\d{2})[\)\]]?\s*[-–—|:]?\s*(.+?)\s*$')
    for line in description.splitlines():
        m = line_re.match(line)
        if not m:
            continue
        sec = _parse_ts_to_seconds(m.group(1))
        title = m.group(2).strip(" -–—|:")
        if sec is not None and title and (duration <= 0 or sec < duration):
            raw_points.append((sec, title))

    if len(raw_points) < 2:
        return []

    # Sort & deduplicate monotonically
    raw_points.sort(key=lambda x: x[0])
    chapters: list[dict[str, Any]] = []
    for idx, (s, title) in enumerate(raw_points):
        if idx + 1 < len(raw_points):
            e = raw_points[idx + 1][0]
        elif duration > s:
            e = duration
        else:
            e = s + 60.0
        if e > s + 1.0:
            chapters.append({
                "start": round(s, 2),
                "end": round(e, 2),
                "title": title[:100],
                "skippable": is_skippable_chapter(title),
            })
    return chapters


def extract_heatmap_hotspots(
    heatmap: list[dict[str, Any]],
    min_dur: float = 15.0,
    max_dur: float = 60.0,
    top_k: int = 5,
    video_duration: float = 0.0,
    skip_intro: float = 0.0,
    skip_outro: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Convert YouTube's Most-Replayed heatmap buckets into non-overlapping clip windows.
    """
    if not heatmap:
        return []

    buckets = []
    for b in heatmap:
        try:
            s = float(b.get("start_time", b.get("start", 0.0)))
            e = float(b.get("end_time", b.get("end", s + 1.0)))
            val = float(b.get("value", 0.0))
            if e > s:
                buckets.append((s, e, val))
        except (TypeError, ValueError):
            continue

    if not buckets:
        return []

    max_end = video_duration if video_duration > 0 else buckets[-1][1]
    valid_end = max(0.0, max_end - skip_outro)

    # Sort buckets by replay intensity descending, ignoring intro/outro & weak baseline
    ranked = sorted(buckets, key=lambda x: x[2], reverse=True)
    target_dur = min(max_dur, max(min_dur, 35.0))
    half_win = target_dur / 2.0

    hotspots: list[dict[str, Any]] = []
    for s, e, val in ranked:
        if val < 0.25 and len(hotspots) >= 1:
            break
        center = (s + e) / 2.0
        win_start = max(skip_intro, center - half_win)
        win_end = min(valid_end, win_start + target_dur)
        win_start = max(skip_intro, win_end - target_dur)
        if (win_end - win_start) < max(5.0, min_dur * 0.6):
            continue

        # Ensure non-overlapping with higher-scoring hotspots
        overlaps = any(
            win_start < (h["end"] + 2.0) and win_end > (h["start"] - 2.0)
            for h in hotspots
        )
        if overlaps:
            continue

        hotspots.append({
            "start": round(win_start, 2),
            "end": round(win_end, 2),
            "peak_time": round(center, 2),
            "replay_score": round(val, 3),
            "range_str": format_range_mmss(win_start, win_end),
        })
        if len(hotspots) >= top_k:
            break

    hotspots.sort(key=lambda x: x["start"])
    return hotspots


def _normalize_chapters(raw_chapters: Any, description: str, duration: float) -> list[dict[str, Any]]:
    chapters: list[dict[str, Any]] = []
    if isinstance(raw_chapters, list):
        for ch in raw_chapters:
            if not isinstance(ch, dict):
                continue
            try:
                s = float(ch.get("start_time", 0.0))
                e = float(ch.get("end_time", s))
                title = str(ch.get("title") or "").strip() or "Chapter"
                if e > s + 1.0:
                    chapters.append({
                        "start": round(s, 2),
                        "end": round(e, 2),
                        "title": title[:100],
                        "skippable": is_skippable_chapter(title),
                    })
            except (TypeError, ValueError):
                continue

    if not chapters:
        chapters = parse_chapters_from_description(description, duration)
    return chapters


def fetch_youtube_metadata(
    url: str,
    timeout: int = 20,
    save_sidecar_dir: Optional[str] = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """
    Fetch YouTube metadata (chapters, Most-Replayed heatmap, title, tags, description)
    using yt-dlp without downloading the video.
    """
    if not url or not url.strip():
        return {"success": False, "error": "Empty URL"}

    clean_url = re.sub(r'[?&](?:si|pp|feature)=[^&]+', '', url.strip()).rstrip('?&')
    vid_id = extract_youtube_video_id(clean_url)
    cache_key = vid_id or clean_url

    if not force_refresh:
        with _CACHE_LOCK:
            cached = _META_CACHE.get(cache_key)
            if cached:
                if save_sidecar_dir and vid_id:
                    _write_sidecar(save_sidecar_dir, vid_id, cached)
                return cached

    ydl_opts = {
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "socket_timeout": timeout,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(clean_url, download=False) or {}

        duration = float(info.get("duration") or 0.0)
        description = str(info.get("description") or "")
        chapters = _normalize_chapters(info.get("chapters"), description, duration)

        raw_heatmap = info.get("heatmap") or []
        heatmap = []
        if isinstance(raw_heatmap, list):
            for b in raw_heatmap:
                if isinstance(b, dict):
                    try:
                        heatmap.append({
                            "start": round(float(b.get("start_time", 0.0)), 2),
                            "end": round(float(b.get("end_time", 0.0)), 2),
                            "value": round(float(b.get("value", 0.0)), 4),
                        })
                    except (TypeError, ValueError):
                        continue

        hotspots = extract_heatmap_hotspots(heatmap, video_duration=duration)
        tags = [str(t) for t in (info.get("tags") or [])[:15] if t]
        categories = [str(c) for c in (info.get("categories") or [])[:5] if c]

        sub_langs = sorted(
            set(list((info.get("subtitles") or {}).keys()) + list((info.get("automatic_captions") or {}).keys()))
        )[:10]

        result: dict[str, Any] = {
            "success": True,
            "video_id": info.get("id") or vid_id or "",
            "url": info.get("webpage_url") or clean_url,
            "title": str(info.get("title") or "Untitled Video"),
            "channel": str(info.get("channel") or info.get("uploader") or "Unknown Channel"),
            "duration": duration,
            "view_count": int(info.get("view_count") or 0),
            "like_count": int(info.get("like_count") or 0),
            "categories": categories,
            "tags": tags,
            "description_snippet": description[:800],
            "chapters": chapters,
            "heatmap": heatmap,
            "hotspots": hotspots,
            "subtitle_languages": sub_langs,
        }

        with _CACHE_LOCK:
            if cache_key in _META_CACHE:
                _META_CACHE.pop(cache_key)
            _META_CACHE[cache_key] = result
            while len(_META_CACHE) > _MAX_CACHE_ENTRIES:
                _META_CACHE.pop(next(iter(_META_CACHE)), None)

        if save_sidecar_dir and result["video_id"]:
            _write_sidecar(save_sidecar_dir, result["video_id"], result)

        return result

    except Exception as e:
        logging.warning(f"[YouTubeMetadata] Failed to fetch metadata for {clean_url}: {e}")
        return {"success": False, "error": str(e), "url": clean_url, "video_id": vid_id or ""}


def _write_sidecar(directory: str, vid_id: str, meta: dict[str, Any]) -> None:
    try:
        p = Path(directory) / f"{vid_id}_meta.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def load_youtube_metadata_for_video(
    video_path: Optional[str] = None,
    url: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """
    Resolve YouTube metadata from in-memory cache or sidecar `<vid_id>_meta.json` next to video_path.
    Does not block on network unless `url` is explicitly provided and cached/sidecar is missing.
    """
    vid_id = extract_youtube_video_id(url or "") or extract_youtube_video_id(video_path or "")

    if vid_id:
        with _CACHE_LOCK:
            if vid_id in _META_CACHE:
                return _META_CACHE[vid_id]

        if video_path:
            sidecar = Path(video_path).parent / f"{vid_id}_meta.json"
            if sidecar.exists():
                try:
                    data = json.loads(sidecar.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("success"):
                        with _CACHE_LOCK:
                            _META_CACHE[vid_id] = data
                        return data
                except Exception:
                    pass

    if url and is_youtube_url(url):
        save_dir = str(Path(video_path).parent) if video_path else None
        fetched = fetch_youtube_metadata(url, save_sidecar_dir=save_dir)
        return fetched if fetched.get("success") else None

    return None


def get_heatmap_score_for_range(
    heatmap: list[dict[str, Any]],
    start: float,
    end: float,
) -> float:
    """Return peak/mean Most-Replayed intensity (0.0 - 1.0) inside [start, end]."""
    if not heatmap or end <= start:
        return 0.0
    vals = [
        float(b.get("value", 0.0))
        for b in heatmap
        if float(b.get("end", 0.0)) > start and float(b.get("start", 0.0)) < end
    ]
    if not vals:
        return 0.0
    # Blend peak (70%) and mean (30%) so a single viral spike inside a 30s clip scores well
    return round(0.7 * max(vals) + 0.3 * (sum(vals) / len(vals)), 4)


def format_metadata_for_ai_prompt(meta: Optional[dict[str, Any]]) -> str:
    """Format YouTube metadata into concise scene-selection guidance for Gemini AI."""
    if not meta or not meta.get("success"):
        return ""

    lines = ["YouTube Video Metadata Context (use this to align scenes & avoid intros/sponsors):"]
    if meta.get("title"):
        lines.append(f"- Title: {meta['title']}")
    if meta.get("channel"):
        lines.append(f"- Channel: {meta['channel']}")
    if meta.get("tags"):
        lines.append(f"- Topics/Tags: {', '.join(meta['tags'][:10])}")

    chapters = meta.get("chapters") or []
    if chapters:
        lines.append("- Video Chapters (prefer starting/ending cleanly inside strong topic chapters; skip intro/outro/sponsor chapters):")
        for ch in chapters[:25]:
            skip_tag = " [SKIP: intro/outro/sponsor]" if ch.get("skippable") else ""
            lines.append(f"  * {ch['start']:.1f}s - {ch['end']:.1f}s: {ch['title']}{skip_tag}")

    hotspots = meta.get("hotspots") or []
    if hotspots:
        lines.append("- YouTube Most-Replayed Viewer Hotspots (high audience replay spikes — prioritize these moments if speech is strong):")
        for hs in hotspots[:6]:
            lines.append(
                f"  * {hs['start']:.1f}s - {hs['end']:.1f}s (peak at {hs['peak_time']:.1f}s, replay intensity: {int(hs['replay_score'] * 100)}%)"
            )

    return "\n".join(lines)


def find_matching_chapter(
    chapters: list[dict[str, Any]],
    start: float,
    end: float,
) -> Optional[dict[str, Any]]:
    """Return the chapter with maximum temporal overlap with [start, end]."""
    best_ch = None
    best_overlap = 0.0
    for ch in chapters or []:
        cs = float(ch.get("start", 0.0))
        ce = float(ch.get("end", 0.0))
        overlap = max(0.0, min(end, ce) - max(start, cs))
        if overlap > best_overlap:
            best_overlap = overlap
            best_ch = ch
    return best_ch


def extract_metadata_clip_candidates(
    meta: Optional[dict[str, Any]],
    num_clips: int = 5,
    min_dur: float = 15.0,
    max_dur: float = 60.0,
    skip_intro: float = 0.0,
    skip_outro: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Build ready-to-clip timestamp candidates directly from YouTube metadata
    (Most-Replayed heatmap peaks + non-skippable chapters).
    """
    if not meta or not meta.get("success"):
        return []

    duration = float(meta.get("duration") or 0.0)
    valid_end = max(0.0, duration - skip_outro) if duration > 0 else 1e9
    heatmap = meta.get("heatmap") or []
    chapters = meta.get("chapters") or []
    hotspots = extract_heatmap_hotspots(
        heatmap,
        min_dur=min_dur,
        max_dur=max_dur,
        top_k=max(num_clips * 2, 6),
        video_duration=duration,
        skip_intro=skip_intro,
        skip_outro=skip_outro,
    )

    candidates: list[dict[str, Any]] = []

    # 1. Most-Replayed viewer hotspots (highest audience engagement signal)
    for idx, hs in enumerate(hotspots):
        s, e = float(hs["start"]), float(hs["end"])
        ch = find_matching_chapter(chapters, s, e)
        if ch and ch.get("skippable"):
            continue
        ch_title = ch.get("title", "") if ch else ""
        title = ch_title or f"Most Replayed Peak #{idx + 1}"
        replay = float(hs.get("replay_score", 0.5))
        candidates.append({
            "start": round(s, 2),
            "end": round(e, 2),
            "score": round(min(0.98, 0.72 + 0.25 * replay), 4),
            "title": title,
            "hook": title.upper()[:50],
            "reason": f"YouTube Most-Replayed viewer spike ({int(replay * 100)}% replay intensity)" + (f" in chapter '{ch_title}'" if ch_title else ""),
            "chapter_title": ch_title,
            "youtube_replay_score": round(replay, 3),
            "source": "youtube_metadata",
            "enabled_features": ["karaoke_subtitles", "hook_badge", "face_tracking"],
            "subtitle_theme": "bold_pop",
            "suggested_framing": "auto",
            "pacing": "fast",
            "editing_style": "Hormozi High-Energy",
            "editing_style_description": (
                "High-retention vertical edit anchored on YouTube's Most-Replayed viewer peak "
                "with bold pop karaoke captions, an opening hook badge, and speaker face-tracking."
            ),
            "editing_guidelines": "Anchored on YouTube Most-Replayed peak with dynamic karaoke captions and opening hook badge.",
            "words": [],
        })

    # 2. Non-skippable chapters (aligned to creator topic sections, centered on best replay bucket inside chapter)
    target_win = min(max_dur, max(min_dur, 40.0))
    for ch in chapters:
        if ch.get("skippable"):
            continue
        cs = max(skip_intro, float(ch.get("start", 0.0)))
        ce = min(valid_end, float(ch.get("end", 0.0)))
        if (ce - cs) < min_dur:
            continue

        if (ce - cs) <= max_dur:
            ws, we = cs, ce
        else:
            # Find highest-replay bucket inside this long chapter to center the clip window
            ch_buckets = [
                b for b in heatmap
                if float(b.get("end", 0.0)) > cs and float(b.get("start", 0.0)) < ce
            ]
            if ch_buckets:
                best_b = max(ch_buckets, key=lambda b: float(b.get("value", 0.0)))
                center = (float(best_b.get("start", cs)) + float(best_b.get("end", cs))) / 2.0
                ws = max(cs, center - target_win / 2.0)
                we = min(ce, ws + target_win)
                ws = max(cs, we - target_win)
            else:
                ws = cs
                we = min(ce, cs + target_win)

        if (we - ws) < min_dur:
            continue

        replay = get_heatmap_score_for_range(heatmap, ws, we) if heatmap else 0.35
        ch_title = str(ch.get("title") or "Key Chapter").strip()
        candidates.append({
            "start": round(ws, 2),
            "end": round(we, 2),
            "score": round(min(0.95, 0.65 + 0.25 * replay), 4),
            "title": ch_title,
            "hook": ch_title.upper()[:50],
            "reason": f"YouTube chapter '{ch_title}'" + (f" (replay score {int(replay * 100)}%)" if heatmap else ""),
            "chapter_title": ch_title,
            "youtube_replay_score": round(replay, 3),
            "source": "youtube_metadata",
            "enabled_features": ["karaoke_subtitles", "hook_badge", "face_tracking"],
            "subtitle_theme": "bold_pop",
            "suggested_framing": "auto",
            "pacing": "moderate" if (we - ws) > 40 else "fast",
            "editing_style": "Cinematic Storytelling" if (we - ws) > 40 else "Hormozi High-Energy",
            "editing_style_description": (
                f"Chapter-aligned cut covering '{ch_title}' with clean topic boundaries, "
                f"word-by-word karaoke subtitles, and speaker-centered framing."
            ),
            "editing_guidelines": f"Chapter-anchored segment from '{ch_title}' with clean narrative arc.",
            "words": [],
        })

    # Deduplicate overlapping metadata candidates, preferring highest score
    candidates.sort(key=lambda x: x["score"], reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in candidates:
        cs, ce = cand["start"], cand["end"]
        if not any(min(ce, k["end"]) > max(cs, k["start"]) and (min(ce, k["end"]) - max(cs, k["start"])) / max(0.1, min(ce - cs, k["end"] - k["start"])) > 0.4 for k in kept):
            kept.append(cand)
        if len(kept) >= num_clips * 2:
            break

    kept.sort(key=lambda x: x["start"])
    return kept


def annotate_and_align_clips_with_metadata(
    clips: list[dict[str, Any]],
    meta: Optional[dict[str, Any]],
    min_dur: float = 15.0,
    max_dur: float = 60.0,
) -> list[dict[str, Any]]:
    """
    Snap curated clip timestamps gently (<= 2.5s) to YouTube chapter boundaries when close,
    and attach matched chapter titles + Most-Replayed scores.
    """
    if not clips or not meta or not meta.get("success"):
        return clips

    chapters = meta.get("chapters") or []
    heatmap = meta.get("heatmap") or []

    for c in clips:
        s = float(c.get("start", 0.0))
        e = float(c.get("end", 0.0))

        # Gently snap start/end to nearby chapter boundary (only if duration stays valid and no words offset risk)
        if chapters and not c.get("words"):
            for ch in chapters:
                cs, ce = float(ch.get("start", 0.0)), float(ch.get("end", 0.0))
                if not ch.get("skippable"):
                    if abs(s - cs) <= 2.5 and min_dur <= (e - cs) <= max_dur:
                        s = cs
                    if abs(e - ce) <= 2.5 and min_dur <= (ce - s) <= max_dur:
                        e = ce

        c["start"] = round(s, 2)
        c["end"] = round(e, 2)

        ch = find_matching_chapter(chapters, s, e)
        if ch:
            c["chapter_title"] = ch.get("title", "")
        if heatmap:
            replay = get_heatmap_score_for_range(heatmap, s, e)
            c["youtube_replay_score"] = replay
            if replay >= 0.55:
                c["score"] = round(min(1.0, float(c.get("score", 0.8)) + 0.05 * replay), 4)

    return clips
