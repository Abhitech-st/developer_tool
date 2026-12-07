"""
clipper/subtitles.py — Alex Hormozi-style viral karaoke subtitles generator (.ass).

Generates high-retention, word-by-word highlighted subtitles with:
  - Active spoken word in bright Neon Yellow / Gold
  - Word bounce animation
  - Bold black border & drop shadow (Impact / Arial Black font)
  - 3-5 words per screen to maximize viewer retention
"""

import math
import re
from pathlib import Path
from typing import Optional


ASS_HEADER_TEMPLATE = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: HormoziBase,Impact,72,&H00FFFFFF,&H0000FFFF,&H00000000,&H90000000,-1,0,0,0,100,100,2,0,1,6,3,2,60,60,420,1
Style: HormoziSplit,Impact,70,&H00FFFFFF,&H0000FFFF,&H00000000,&H90000000,-1,0,0,0,100,100,2,0,1,6,3,5,60,60,0,1
Style: HormoziHook,Impact,78,&H0000FFFF,&H0000FFFF,&H00000000,&H90000000,-1,0,0,0,105,105,2,0,1,7,4,2,60,60,460,1
Style: CinematicBase,Arial,58,&H00FFFFFF,&H0000FFFF,&H00000000,&H90000000,1,0,0,0,100,100,1,0,1,4,2,2,80,80,360,1
Style: CinematicSplit,Arial,56,&H00FFFFFF,&H0000FFFF,&H00000000,&H90000000,1,0,0,0,100,100,1,0,1,4,2,5,80,80,0,1
Style: MinimalistBase,Arial,50,&H00FFFFFF,&H0000FFFF,&H00000000,&H70000000,0,0,0,0,100,100,1,0,1,2,1,2,80,80,280,1
Style: MinimalistSplit,Arial,48,&H00FFFFFF,&H0000FFFF,&H00000000,&H70000000,0,0,0,0,100,100,1,0,1,2,1,5,80,80,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _safe_float(val, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _sanitize_ass_text(text: str) -> str:
    """Strip ASS override braces and newlines from spoken text."""
    cleaned = re.sub(r'[\r\n]+', ' ', str(text or ""))
    cleaned = cleaned.replace("{", "(").replace("}", ")")
    return cleaned.strip().upper()


def format_ass_time(seconds: float) -> str:
    """Format seconds into ASS timestamp format: H:MM:SS.cs"""
    seconds = max(0.0, _safe_float(seconds, 0.0))
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def create_teaser_ass(
    output_ass_path: str,
    text: str,
    duration: float,
    style: str = "HormoziHook",
) -> str:
    """
    Create a high-impact opening hook headline subtitle for the first 3.5 seconds.
    """
    start_str = format_ass_time(0.0)
    end_str = format_ass_time(min(max(0.5, _safe_float(duration, 3.5)), 3.5))

    clean_text = _sanitize_ass_text(text)
    event_line = (
        f"Dialogue: 0,{start_str},{end_str},{style},,0,0,0,,"
        f"{{\\fad(200,200)}}{clean_text}"
    )

    content = ASS_HEADER_TEMPLATE + event_line + "\n"

    p = Path(output_ass_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)

    return str(p)


def create_karaoke_ass(
    output_ass_path: str,
    words: list[dict],
    clip_duration: float,
    words_per_group: int = 4,
    highlight_color: str = "&H0000FFFF&",  # Bright Yellow (BGR)
    normal_color: str = "&H00FFFFFF&",     # Pure White
    style: str = "HormoziBase",
    hook_title: Optional[str] = None,
    is_split: bool = False,
) -> str:
    """
    Generate complete word-by-word highlighted Alex Hormozi-style subtitles.
    If is_split=True, subtitle alignment is centered right on the 960px middle seam.
    """
    if is_split:
        if "Cinematic" in style:
            style = "CinematicSplit"
        else:
            style = "HormoziSplit"
    if not words:
        # If no words given, create a hook title fallback
        if hook_title:
            return create_teaser_ass(output_ass_path, hook_title, clip_duration, style)
        return ""

    events = []

    # Optional opening hook headline for the first 2.5s on Layer 1
    if hook_title:
        h_start = format_ass_time(0.0)
        h_end = format_ass_time(min(2.5, max(0.5, _safe_float(clip_duration, 2.5))))
        clean_hook = _sanitize_ass_text(hook_title)
        events.append(
            f"Dialogue: 1,{h_start},{h_end},HormoziHook,,0,0,0,,{{\\fad(150,150)}}{clean_hook}"
        )

    # Group words into 3-5 word readable chunks
    groups = []
    current_group = []

    for w in words:
        if not isinstance(w, dict):
            continue
        word_text = _sanitize_ass_text(w.get("word", ""))
        if not word_text:
            continue

        w_start = max(0.0, _safe_float(w.get("start"), 0.0))
        w_end = _safe_float(w.get("end"), w_start + 0.3)
        if w_end <= w_start:
            w_end = w_start + 0.3
        clean_word = {"word": word_text, "start": w_start, "end": w_end}

        # Check pause gap to break groups naturally at sentence pauses
        if current_group:
            prev_end = current_group[-1]["end"]
            if (w_start - prev_end) > 0.7 or len(current_group) >= words_per_group:
                groups.append(current_group)
                current_group = []

        current_group.append(clean_word)

    if current_group:
        groups.append(current_group)

    # Render each group with word-by-word active highlights
    for grp in groups:
        for active_idx, target_word in enumerate(grp):
            # Active word duration window
            active_start = target_word["start"]
            active_end = target_word["end"]

            # Smooth boundary between words in same group
            if active_idx < len(grp) - 1:
                active_end = min(active_end, grp[active_idx + 1]["start"])

            if active_end <= active_start:
                active_end = active_start + 0.25

            t_start_str = format_ass_time(active_start)
            t_end_str = format_ass_time(active_end)

            # Build line text with the active word in highlight color + subtle scale bounce
            formatted_words = []
            for idx, w in enumerate(grp):
                txt = w["word"]
                if idx == active_idx:
                    # Active spoken word: Highlight Color + 110% Pop
                    formatted_words.append(
                        f"{{\\c{highlight_color}\\fscx110\\fscy110}}{txt}{{\\fscx100\\fscy100}}"
                    )
                else:
                    # Non-active word: White text
                    formatted_words.append(f"{{\\c{normal_color}}}{txt}")

            line_text = " ".join(formatted_words)
            event_line = f"Dialogue: 0,{t_start_str},{t_end_str},{style},,0,0,0,,{line_text}"
            events.append(event_line)

    content = ASS_HEADER_TEMPLATE + "\n".join(events) + "\n"

    p = Path(output_ass_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)

    return str(p)


def get_font_style_for_editing_style(theme_or_style: str, is_split: bool = False) -> str:
    """Map subtitle theme/style string to corresponding ASS subtitle style."""
    s = (theme_or_style or "").lower()
    if is_split:
        if "clean" in s or "cinematic" in s or "editorial" in s or "iman" in s:
            return "CinematicSplit"
        elif "minimal" in s:
            return "MinimalistSplit"
        return "HormoziSplit"
    else:
        if "clean" in s or "cinematic" in s or "editorial" in s or "iman" in s:
            return "CinematicBase"
        elif "minimal" in s:
            return "MinimalistBase"
        return "HormoziBase"


def get_highlight_bgr_for_preset(preset: Optional[dict]) -> str:
    """Return ASS BGR highlight color for a resolved style preset."""
    if isinstance(preset, dict) and preset.get("ass_highlight_bgr"):
        return str(preset["ass_highlight_bgr"])
    return "&H0000FFFF&"
