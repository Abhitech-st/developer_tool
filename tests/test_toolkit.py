import json
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httplib2
import numpy as np

from media_ai_toolkit.audio_signal import compute_rms_numpy
from media_ai_toolkit.face_framing import FaceTracker
from media_ai_toolkit.io_utils import atomic_write_json, ensure_free_disk_space
from media_ai_toolkit.llm_resilience import parse_llm_json
from media_ai_toolkit.subtitles import create_karaoke_ass, format_ass_time
from media_ai_toolkit.youtube_meta import is_skippable_chapter
from media_ai_toolkit.youtube_upload import upload_to_youtube


class TestToolkit(unittest.TestCase):
    def test_atomic_write_and_disk_guard(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "state.json"
            atomic_write_json(p, {"ok": True, "count": 3})
            self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["count"], 3)
            with patch("shutil.disk_usage", return_value=SimpleNamespace(free=1024)):
                with self.assertRaises(RuntimeError):
                    ensure_free_disk_space(td, min_mb=10)

    def test_compute_rms_numpy(self):
        y = np.ones(22050, dtype=np.float32) * 0.5
        rms = compute_rms_numpy(y, frame_length=2048, hop_length=512)
        self.assertGreater(len(rms), 10)
        self.assertAlmostEqual(float(np.median(rms)), 0.5, places=2)

    def test_llm_json_repair(self):
        broken = '[{"start": 1, "end": 20, "title": "A"}, {"start": 25, "end":'
        parsed = parse_llm_json(broken)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["title"], "A")

    def test_subtitles_and_youtube_meta(self):
        self.assertEqual(format_ass_time(float("nan")), "0:00:00.00")
        self.assertTrue(is_skippable_chapter("Sponsor Break"))
        self.assertFalse(is_skippable_chapter("Main Deep Dive"))
        with tempfile.TemporaryDirectory() as td:
            ass = pathlib.Path(td) / "out.ass"
            create_karaoke_ass(str(ass), [{"word": "{bad}\nword", "start": None, "end": float("inf")}], 5.0)
            self.assertIn("BAD", ass.read_text(encoding="utf-8"))

    def test_face_tracker_missing_model_and_upload_fallback(self):
        ft = FaceTracker(model_path="/nonexistent/yunet.onnx")
        self.assertIsNone(ft.yunet)
        with tempfile.TemporaryDirectory() as td:
            tok = pathlib.Path(td) / "tok.json"
            tok.write_text('{"token":"x","refresh_token":"r","client_id":"c","client_secret":"s"}', encoding="utf-8")
            vid = pathlib.Path(td) / "clip.mp4"
            vid.write_bytes(b"0" * 10000)
            req_resumable = MagicMock()
            req_resumable.next_chunk.side_effect = httplib2.RedirectMissingLocation("missing Location", {}, b"")
            req_direct = MagicMock()
            req_direct.execute.return_value = {"id": "vid123"}
            fake_yt = MagicMock()
            fake_yt.videos.return_value.insert.side_effect = [req_resumable, req_direct]
            with patch("google.oauth2.credentials.Credentials.from_authorized_user_file", return_value=MagicMock(valid=True, expired=False)), \
                 patch("googleapiclient.discovery.build", return_value=fake_yt):
                res = upload_to_youtube(str(vid), "Test", "Desc", ["Shorts"], credentials_file=str(tok))
            self.assertTrue(res["success"])
            self.assertEqual(res["video_id"], "vid123")

    def test_end_to_end_pipeline_integration(self):
        import subprocess
        import media_ai_toolkit as mat
        if not mat.check_ffmpeg():
            self.skipTest("FFmpeg not available")
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            vid = td_p / "dQw4w9WgXcQ_sample.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc=duration=4:size=320x240:rate=15",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(vid),
            ], check=True, timeout=20)
            # Write sidecar YouTube metadata to verify automatic sidecar loading + alignment
            mat.atomic_write_json(td_p / "dQw4w9WgXcQ_meta.json", {
                "success": True,
                "video_id": "dQw4w9WgXcQ",
                "title": "Sample Talk",
                "chapters": [{"start": 0.0, "end": 4.0, "title": "Main Idea", "skippable": False}],
                "heatmap": [{"start_time": 0.5, "end_time": 3.5, "value": 0.9}],
                "hotspots": [{"start": 0.5, "end": 3.5, "score": 0.9}],
                "tags": ["talk"], "categories": ["Education"],
            })
            analysis = mat.analyze_media(str(vid))
            self.assertGreater(analysis["duration"], 3.0)
            self.assertTrue(analysis["youtube_metadata"]["success"])
            clips = mat.plan_clips(analysis, num_clips=2, min_dur=1.5, max_dur=4.0)
            self.assertGreaterEqual(len(clips), 1)
            assets = mat.prepare_clip_assets(str(vid), clips[0], td_p / "assets")
            self.assertIn(assets["framing"], ("blur", "wide", "split"))
            self.assertTrue(pathlib.Path(assets["subtitle_path"]).exists())
            self.assertIn("#Shorts", assets["youtube_metadata"]["title"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
