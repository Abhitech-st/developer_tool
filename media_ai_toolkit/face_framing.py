"""media_ai_toolkit.face_framing — CPU YuNet/Haar face tracking and content-aware auto-framing."""

from pathlib import Path
from typing import Optional
import cv2


class FaceTracker:
    """Detect and track speaker faces across frames with optional YuNet ONNX or Haar cascade."""

    def __init__(self, sample_fps: float = 2.0, model_path: Optional[str | Path] = None):
        self.sample_fps = sample_fps
        self.yunet = None
        if model_path:
            mp = Path(model_path)
            if mp.exists():
                try:
                    self.yunet = cv2.FaceDetectorYN.create(
                        model=str(mp), config="", input_size=(320, 320),
                        score_threshold=0.55, nms_threshold=0.3, top_k=5000,
                    )
                except Exception:
                    self.yunet = None

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def detect_faces(self, frame) -> list[tuple[int, int, int, int]]:
        h, w = frame.shape[:2]
        if self.yunet is not None:
            try:
                self.yunet.setInputSize((w, h))
                _, raw = self.yunet.detect(frame)
                if raw is not None and len(raw) > 0:
                    return [(int(d[0]), int(d[1]), int(d[2]), int(d[3])) for d in raw]
            except Exception:
                pass
        if self.face_cascade is None or self.face_cascade.empty():
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
        return [(int(x), int(y), int(fw), int(fh)) for (x, y, fw, fh) in faces] if len(faces) > 0 else []

    def detect_face_centers(self, video_path: str, start: float, end: float) -> list[tuple[float, float]]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_interval = max(1, int(fps / max(0.5, self.sample_fps)))
            cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
            centers = []
            frame_idx = 0
            current_time = start
            while current_time <= end:
                if frame_idx % frame_interval == 0:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    h, w = frame.shape[:2]
                    small = cv2.resize(frame, (320, max(1, int(h * (320 / max(1, w))))))
                    sh, sw = small.shape[:2]
                    faces = self.detect_faces(small)
                    if faces:
                        x, _, fw, _ = max(faces, key=lambda f: f[2] * f[3])
                        centers.append((current_time, max(0.0, min(1.0, (x + fw / 2.0) / sw))))
                elif not cap.grab():
                    break
                frame_idx += 1
                current_time = start + (frame_idx / fps)
            return centers
        finally:
            cap.release()

    def compute_smoothed_pan(self, face_centers: list[tuple[float, float]], target_w: int = 9, target_h: int = 16) -> float:
        if not face_centers:
            return 0.5
        xs = sorted(x for _, x in face_centers)
        median_x = xs[len(xs) // 2]
        return float(max(0.15, min(0.85, median_x)))


def auto_detect_framing(video_path: str, start: float, end: float, model_path: Optional[str | Path] = None) -> str:
    """Detect optimal 9:16 layout ('split', 'wide', or 'blur') across the full [start, end] clip."""
    cap = None
    try:
        tracker = FaceTracker(sample_fps=3.0, model_path=model_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return "blur"
        clip_dur = max(1.0, float(end) - float(start))
        num_samples = min(25, max(8, int(clip_dur * 1.5)))
        total = dual = single = left_s = right_s = 0
        for i in range(num_samples):
            t_sec = float(start) + (clip_dur * (i + 0.5) / num_samples)
            cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ret, frame = cap.read()
            if not ret:
                continue
            total += 1
            h, w = frame.shape[:2]
            small_w = 480
            small = cv2.resize(frame, (small_w, max(1, int(h * small_w / max(1, w)))))
            faces = tracker.detect_faces(small)
            if len(faces) >= 2:
                sf = sorted(faces, key=lambda f: f[0])
                lx = (sf[0][0] + sf[0][2] / 2.0) / small_w
                rx = (sf[-1][0] + sf[-1][2] / 2.0) / small_w
                if (rx - lx) >= 0.18:
                    dual += 1
                else:
                    single += 1
            elif len(faces) == 1:
                single += 1
                cx = (faces[0][0] + faces[0][2] / 2.0) / small_w
                if cx < 0.42:
                    left_s += 1
                elif cx > 0.58:
                    right_s += 1
        if total > 0:
            if (dual / total) >= 0.20 or ((left_s / total) >= 0.15 and (right_s / total) >= 0.15):
                return "split"
            if (single / total) >= 0.30:
                return "wide"
        return "blur"
    except Exception:
        return "blur"
    finally:
        if cap is not None:
            cap.release()
