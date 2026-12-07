# media-ai-toolkit

Standalone, production-hardened Python utilities extracted from `video-clipper` for reuse across media, AI, and video automation projects.

## Modules

- **`media_ai_toolkit.io_utils`**: `atomic_write_json`, `ensure_free_disk_space`, `check_ffmpeg`, `probe_video`, `download_video_from_url` (isolated temp staging, no leftover `.part` streams).
- **`media_ai_toolkit.audio_signal`**: Pure-NumPy streaming RMS (`compute_rms_numpy` — avoids `numba` cache hangs), silent-WAV fallback (`extract_audio`), fault-tolerant chunked extraction (`extract_audio_chunked`), `detect_silence`, `get_peak_segments`.
- **`media_ai_toolkit.youtube_meta`**: Zero-download `yt-dlp` YouTube chapter & Most-Replayed heatmap extractor, `[SKIP]` sponsor/intro filtering, and AI prompt formatting.
- **`media_ai_toolkit.llm_resilience`**: Exponential backoff (`retry_with_backoff`) and 5-tier JSON repair (`parse_llm_json`, `repair_truncated_json_array`, `ensure_list_of_dicts`).
- **`media_ai_toolkit.face_framing`**: CPU YuNet/Haar `FaceTracker` with smoothed panning and `auto_detect_framing` (simultaneous & alternating L/R speaker detection).
- **`media_ai_toolkit.subtitles`**: Hardened `.ass` karaoke & teaser subtitle generator (`NaN`/`None`/brace sanitization).
- **`media_ai_toolkit.youtube_upload`**: Resumable + multipart fallback YouTube Data API v3 uploader with atomic OAuth token refresh and Windows handle cleanup.

## Installation

```bash
pip install -e .
```

## Quick Verification

```bash
python -m unittest tests/test_toolkit.py -v
```
