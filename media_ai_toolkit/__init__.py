"""media_ai_toolkit — Reusable media, AI, and YouTube automation utilities."""

from media_ai_toolkit.audio_signal import (
    analyze_energy,
    cleanup_temp_audio,
    compute_rms_numpy,
    detect_silence,
    extract_audio,
    extract_audio_chunked,
    get_peak_segments,
)
from media_ai_toolkit.face_framing import FaceTracker, auto_detect_framing
from media_ai_toolkit.io_utils import (
    atomic_write_json,
    check_ffmpeg,
    download_video_from_url,
    ensure_free_disk_space,
    probe_video,
)
from media_ai_toolkit.llm_resilience import (
    ensure_list_of_dicts,
    parse_llm_json,
    repair_truncated_json_array,
    retry_with_backoff,
)
from media_ai_toolkit.pipeline import analyze_media, plan_clips, prepare_clip_assets
from media_ai_toolkit.subtitles import (
    create_karaoke_ass,
    create_teaser_ass,
    format_ass_time,
)
from media_ai_toolkit.youtube_meta import (
    annotate_and_align_clips_with_metadata,
    extract_metadata_clip_candidates,
    extract_youtube_video_id,
    fetch_youtube_metadata,
    format_metadata_for_ai_prompt,
    is_skippable_chapter,
    load_youtube_metadata_for_video,
)
from media_ai_toolkit.youtube_upload import generate_metadata_for_clip, upload_to_youtube

__all__ = [
    "atomic_write_json",
    "check_ffmpeg",
    "download_video_from_url",
    "ensure_free_disk_space",
    "probe_video",
    "analyze_energy",
    "cleanup_temp_audio",
    "compute_rms_numpy",
    "detect_silence",
    "extract_audio",
    "extract_audio_chunked",
    "get_peak_segments",
    "ensure_list_of_dicts",
    "parse_llm_json",
    "repair_truncated_json_array",
    "retry_with_backoff",
    "FaceTracker",
    "auto_detect_framing",
    "create_karaoke_ass",
    "create_teaser_ass",
    "format_ass_time",
    "annotate_and_align_clips_with_metadata",
    "extract_metadata_clip_candidates",
    "extract_youtube_video_id",
    "fetch_youtube_metadata",
    "format_metadata_for_ai_prompt",
    "is_skippable_chapter",
    "load_youtube_metadata_for_video",
    "generate_metadata_for_clip",
    "upload_to_youtube",
    "analyze_media",
    "plan_clips",
    "prepare_clip_assets",
]
