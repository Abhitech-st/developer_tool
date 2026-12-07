"""
clipper/uploader.py — Auto-uploader for YouTube Shorts & Social Media.

Supports direct YouTube Data API v3 uploads (with OAuth) and staging
clips with viral titles, descriptions, and hashtags.
"""

import os
import ssl
import json
import time
import random
import threading
import http.client
from pathlib import Path
from typing import Optional

import httplib2
from google_auth_httplib2 import AuthorizedHttp

_token_lock = threading.Lock()


def generate_metadata_for_clip(clip_title: str, index: int, total: int) -> dict:
    """
    Generate viral YouTube Shorts metadata (Title, Description, Tags, Hashtags).
    """
    base_title = clip_title.strip() if clip_title else f"Viral Moment #{index}"
    # YouTube Shorts titles work best when under 70 characters with #Shorts
    clean_title = f"{base_title} #Shorts"
    if len(clean_title) > 95:
        clean_title = clean_title[:90] + "... #Shorts"

    description = f"""{base_title}

🔥 Best moments & highlights!
👉 Subscribe for more daily shorts!

#Shorts #Viral #Trending #Reels #TikTok #Clip #{index}
"""

    tags = [
        "Shorts",
        "YouTube Shorts",
        "Viral",
        "Trending",
        "Clip",
        "Best Moments",
        "Highlights",
        base_title[:30],
    ]

    return {
        "title": clean_title,
        "description": description,
        "tags": tags,
        "category_id": "22",  # People & Blogs / Entertainment
        "privacy_status": "private",  # Safe default: private or unlisted until user approves
    }


def upload_to_youtube(
    video_path: str,
    title: str,
    description: str,
    tags: list[str],
    credentials_file: Optional[str] = None,
    privacy_status: str = "private",
    publish_at: Optional[str] = None,
) -> dict:
    """
    Upload a clip to YouTube Shorts using YouTube Data API v3.
    """
    try:
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
        from googleapiclient.errors import HttpError
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import Request
    except ImportError:
        return {
            "success": False,
            "error": "google-api-python-client is required for direct YouTube uploads.",
        }

    base_dir = Path(__file__).resolve().parent.parent

    # Locate the credentials file across all likely paths
    search_paths = []
    if credentials_file:
        search_paths.extend([
            Path(credentials_file),
            Path.cwd() / credentials_file,
            base_dir / credentials_file,
        ])
    default_token_name = os.environ.get("YOUTUBE_TOKEN_PATH", "youtube_token.json")
    search_paths.extend([
        Path(default_token_name),
        Path.cwd() / default_token_name,
        base_dir / default_token_name,
        base_dir / "video-clipper" / default_token_name,
    ])

    found_path = None
    for p in search_paths:
        if p.exists() and p.is_file():
            found_path = p.resolve()
            break

    if not found_path:
        return {
            "success": False,
            "error": f"YouTube credentials file '{credentials_file or default_token_name}' not found. Please run 'python setup_youtube.py' first.",
        }

    try:
        # Load and auto-refresh credentials under lock to prevent concurrent refresh races
        with _token_lock:
            creds = Credentials.from_authorized_user_file(str(found_path))
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                except Exception as refresh_err:
                    raise RuntimeError(
                        f"Failed to refresh YouTube OAuth token: {refresh_err}. "
                        "Please run 'python setup_youtube.py' to re-authenticate."
                    ) from refresh_err
                tmp_tok = found_path.with_suffix(".tmp")
                with open(tmp_tok, "w", encoding="utf-8") as f:
                    f.write(creds.to_json())
                os.replace(tmp_tok, found_path)

        if not creds.valid:
            return {
                "success": False,
                "error": "YouTube token is invalid. Please run 'python setup_youtube.py' to re-authenticate.",
            }

        http_transport = httplib2.Http(timeout=300)
        authed_http = AuthorizedHttp(creds, http=http_transport)
        youtube = build("youtube", "v3", http=authed_http)

        # Enforce YouTube title limit (<= 100 characters)
        safe_title = (title or "Viral Highlight #Shorts").strip()
        if len(safe_title) > 95:
            safe_title = safe_title[:90] + "... #Shorts"
        elif "#Shorts" not in safe_title and len(safe_title) <= 85:
            safe_title = f"{safe_title} #Shorts"

        status_dict = {
            "privacyStatus": "private" if publish_at else privacy_status.lower(),
            "selfDeclaredMadeForKids": False,
        }
        if publish_at:
            status_dict["publishAt"] = publish_at

        body = {
            "snippet": {
                "title": safe_title,
                "description": description or safe_title,
                "tags": tags or ["Shorts", "Viral"],
                "categoryId": "22",
            },
            "status": status_dict,
        }

        if not Path(video_path).exists():
            return {
                "success": False,
                "error": f"Video file not found: {video_path}",
            }

        media = None
        try:
            media = MediaFileUpload(
                video_path,
                chunksize=1024 * 1024 * 2,  # 2MB chunks for robust resumable upload
                resumable=True,
                mimetype="video/mp4",
            )

            request = youtube.videos().insert(
                part="snippet,status",
                body=body,
                media_body=media,
            )

            response = None
            retries = 0
            max_retries = 5
            while response is None:
                try:
                    _, response = request.next_chunk()
                except HttpError as e:
                    if e.resp.status in [500, 502, 503, 504]:
                        retries += 1
                        if retries > max_retries:
                            raise e
                        sleep_time = random.uniform(1.5, 2 ** retries)
                        time.sleep(sleep_time)
                    else:
                        raise e
                except (
                    http.client.HTTPException,
                    httplib2.HttpLib2Error,
                    ssl.SSLError,
                    ConnectionResetError,
                    TimeoutError,
                    OSError,
                ) as e:
                    err_low = str(e).lower()
                    if isinstance(e, httplib2.RedirectMissingLocation) or "missing a location" in err_low or "location: header" in err_low:
                        # Fallback to direct multipart upload (bypasses resumable Location header handshake)
                        if Path(video_path).stat().st_size <= 128 * 1024 * 1024:
                            if media is not None:
                                try:
                                    s = media.stream()
                                    if s is not None and not getattr(s, "closed", False):
                                        s.close()
                                except Exception:
                                    pass
                            media = MediaFileUpload(video_path, resumable=False, mimetype="video/mp4")
                            response = youtube.videos().insert(
                                part="snippet,status",
                                body=body,
                                media_body=media,
                            ).execute()
                            break
                    retries += 1
                    if retries > max_retries:
                        raise e
                    sleep_time = random.uniform(1.5, 2 ** retries)
                    time.sleep(sleep_time)
        finally:
            if media is not None:
                try:
                    stream = media.stream()
                    if stream is not None and not getattr(stream, "closed", False):
                        stream.close()
                except Exception:
                    pass
                try:
                    fd = getattr(media, "_fd", None)
                    if fd is not None and not getattr(fd, "closed", False):
                        fd.close()
                except Exception:
                    pass

        video_id = response.get("id")

        return {
            "success": True,
            "video_id": video_id,
            "url": f"https://youtube.com/shorts/{video_id}",
            "title": safe_title,
        }

    except Exception as e:
        import logging
        logging.error(f"[YouTube Uploader] Upload failed: {e}", exc_info=True)
        err_str = str(e)
        if "uploadLimitExceeded" in err_str:
            friendly_err = (
                "🛑 YouTube Channel Daily Limit Reached: YouTube allows a limited number of video uploads per day "
                "(usually 3-10 for channels without Advanced Features). To upload more, enable 'Advanced features' in "
                "YouTube Studio (Settings → Channel → Feature eligibility) or wait for the 24-hour reset. "
                "You can still download your clips directly as a ZIP!"
            )
        elif "quotaExceeded" in err_str:
            friendly_err = (
                "🛑 Google Cloud YouTube API Daily Quota Exceeded (10,000 units/day). Each upload costs 1,600 units. "
                "The API quota resets at midnight Pacific Time (1:30 PM IST). You can download your clips as ZIP or upload manually."
            )
        else:
            friendly_err = err_str

        return {
            "success": False,
            "error": friendly_err,
            "raw_error": err_str,
        }
