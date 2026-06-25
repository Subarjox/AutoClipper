"""
modules/people_tracker/face_detector.py
─────────────────────────────────────────
Deteksi wajah menggunakan YOLOv8-face.
Output: bounding boxes semua wajah di setiap frame.

Model yang digunakan: yolov8n-face.pt (nano = cepat)
Otomatis download dari Hugging Face saat pertama kali dijalankan.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger


# ─── Data Models ──────────────────────────────────────────────────────────────

@dataclass
class FaceDetection:
    """Hasil deteksi satu wajah dalam satu frame."""
    bbox:       tuple[int, int, int, int]   # (x1, y1, x2, y2) pixel coords
    confidence: float                        # 0.0 - 1.0
    landmarks:  Optional[np.ndarray] = None  # 5 keypoints (nose, eyes, mouth)

    @property
    def x1(self) -> int: return self.bbox[0]
    @property
    def y1(self) -> int: return self.bbox[1]
    @property
    def x2(self) -> int: return self.bbox[2]
    @property
    def y2(self) -> int: return self.bbox[3]

    @property
    def width(self)  -> int: return self.x2 - self.x1
    @property
    def height(self) -> int: return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_tlwh(self) -> tuple[int, int, int, int]:
        """Convert ke format (top, left, width, height) untuk DeepSORT."""
        return (self.x1, self.y1, self.width, self.height)

    def to_xyxy_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


# ─── Face Detector Class ──────────────────────────────────────────────────────

# Path model YOLO face
MODEL_DIR  = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "yolov8n-face.pt"

# URL download alternatif
MODEL_URLS = [
    "https://github.com/akanametov/yolov8-face/releases/download/v0.0.0/yolov8n-face.pt",
    "https://huggingface.co/arnabdhar/YOLOv8-Face-Detection/resolve/main/model.pt",
]


class FaceDetector:
    """
    Deteksi wajah menggunakan YOLOv8-face.

    Usage:
        detector = FaceDetector()
        faces = detector.detect(frame)   # frame = numpy array BGR
    """

    def __init__(
        self,
        model_path:  Optional[Path] = None,
        confidence:  float = 0.45,
        device:      str   = "auto",    # "auto", "cpu", "cuda", "mps"
        img_size:    int   = 640,
    ):
        self.confidence = confidence
        self.img_size   = img_size
        self.model      = None

        # Auto-detect device
        if device == "auto":
            import torch
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self._load_model(model_path or MODEL_PATH)

    def _download_model(self, path: Path) -> bool:
        """Download model YOLOv8-face jika belum ada."""
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)

        for url in MODEL_URLS:
            try:
                logger.info(f"⬇️  Download YOLOv8-face model dari: {url}")
                urllib.request.urlretrieve(url, path)
                if path.stat().st_size > 1_000_000:  # > 1MB
                    logger.success(f"✅ Model berhasil didownload: {path}")
                    return True
                else:
                    path.unlink(missing_ok=True)
            except Exception as e:
                logger.warning(f"⚠️ Gagal download dari {url}: {e}")

        return False

    def _load_model(self, model_path: Path) -> None:
        """Load YOLO model."""
        try:
            from ultralytics import YOLO

            # Download jika belum ada
            if not model_path.exists():
                logger.info("📦 Model YOLOv8-face belum ada, mencoba download...")
                if not self._download_model(model_path):
                    # Fallback: gunakan YOLOv8n biasa + filter class 'person'
                    logger.warning("⚠️ Gagal download face model, gunakan YOLOv8n standard")
                    self.model = YOLO("yolov8n.pt")
                    self._use_standard_yolo = True
                    return

            self.model = YOLO(str(model_path))
            self.model.to(self.device)
            self._use_standard_yolo = False
            logger.success(f"✅ YOLOv8-face loaded (device: {self.device})")

        except ImportError:
            raise RuntimeError(
                "❌ ultralytics tidak terinstall!\n"
                "   Jalankan: pip install ultralytics"
            )

    def detect(
        self,
        frame: np.ndarray,
        min_face_size: int = 30,        # Abaikan wajah < N pixel (terlalu jauh/kecil)
    ) -> list[FaceDetection]:
        """
        Deteksi semua wajah dalam satu frame.

        Args:
            frame:         BGR frame dari OpenCV.
            min_face_size: Abaikan deteksi wajah lebih kecil dari ini (pixel).

        Returns:
            List FaceDetection, diurutkan berdasarkan area (terbesar dulu).
        """
        if self.model is None:
            return []

        try:
            results = self.model(
                frame,
                conf=self.confidence,
                imgsz=self.img_size,
                verbose=False,
                device=self.device,
            )

            detections = []

            for result in results:
                boxes = result.boxes

                if boxes is None or len(boxes) == 0:
                    continue

                # Filter jika pakai YOLOv8 standard (ambil class 0 = person)
                if self._use_standard_yolo:
                    # Gunakan upper-body heuristic: ambil head region dari person bbox
                    for box in boxes:
                        if int(box.cls[0]) != 0:  # bukan 'person'
                            continue
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        conf = float(box.conf[0])
                        # Estimasi kepala = 1/4 atas dari bounding box person
                        face_h  = (y2 - y1) // 4
                        face_x1 = x1 + (x2 - x1) // 4
                        face_x2 = x2 - (x2 - x1) // 4
                        face_y1 = y1
                        face_y2 = y1 + face_h
                        w = face_x2 - face_x1
                        h = face_y2 - face_y1
                        if w < min_face_size or h < min_face_size:
                            continue
                        detections.append(FaceDetection(
                            bbox=(face_x1, face_y1, face_x2, face_y2),
                            confidence=conf * 0.7,  # sedikit penalty karena estimasi
                        ))
                else:
                    # YOLOv8-face native: langsung wajah
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        conf = float(box.conf[0])

                        w = x2 - x1
                        h = y2 - y1

                        if w < min_face_size or h < min_face_size:
                            continue

                        # Clip ke ukuran frame
                        fh, fw = frame.shape[:2]
                        x1 = max(0, min(x1, fw - 1))
                        y1 = max(0, min(y1, fh - 1))
                        x2 = max(0, min(x2, fw))
                        y2 = max(0, min(y2, fh))

                        # Keypoints jika tersedia (YOLOv8-face punya 5 landmarks)
                        landmarks = None
                        if hasattr(result, "keypoints") and result.keypoints is not None:
                            try:
                                kp = result.keypoints.xy[0].cpu().numpy()
                                landmarks = kp
                            except Exception:
                                pass

                        detections.append(FaceDetection(
                            bbox=(x1, y1, x2, y2),
                            confidence=conf,
                            landmarks=landmarks,
                        ))

            # Sort by area (wajah terbesar = kemungkinan paling dekat ke kamera)
            detections.sort(key=lambda d: d.area, reverse=True)
            return detections

        except Exception as e:
            logger.warning(f"⚠️ Face detection error: {e}")
            return []

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: list[FaceDetection],
        track_ids: Optional[dict[int, int]] = None,  # face_idx → track_id
        active_speaker_id: Optional[int] = None,
    ) -> np.ndarray:
        """
        Gambar bounding boxes di frame untuk debugging/preview.

        Args:
            frame:             Frame asli BGR.
            detections:        List FaceDetection.
            track_ids:         Mapping index deteksi → track ID.
            active_speaker_id: Track ID speaker aktif (box berwarna hijau terang).

        Returns:
            Frame dengan anotasi.
        """
        import cv2
        frame = frame.copy()

        for i, det in enumerate(detections):
            tid = track_ids.get(i) if track_ids else i
            is_speaker = (tid == active_speaker_id)

            color = (0, 255, 100) if is_speaker else (200, 200, 200)
            thickness = 3 if is_speaker else 1

            cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, thickness)

            label = f"ID:{tid}" if tid is not None else f"Face {i}"
            if is_speaker:
                label += " 🎤 SPEAKING"

            cv2.putText(
                frame, label,
                (det.x1, max(det.y1 - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
            )

            # Gambar landmarks jika ada
            if det.landmarks is not None:
                for pt in det.landmarks:
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), 3, (0, 165, 255), -1)

        return frame
