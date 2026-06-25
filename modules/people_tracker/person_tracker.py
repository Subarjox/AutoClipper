"""
modules/people_tracker/person_tracker.py
─────────────────────────────────────────
Multi-person tracking menggunakan DeepSORT.
Memberikan persistent ID ke setiap orang yang terdeteksi,
bahkan saat mereka bergerak atau keluar-masuk frame.

DeepSORT = SORT (Kalman Filter + Hungarian Algorithm) + 
           Deep Appearance Features (Re-ID CNN)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from loguru import logger

from modules.people_tracker.face_detector import FaceDetection


# ─── Data Models ──────────────────────────────────────────────────────────────

@dataclass
class TrackedPerson:
    """
    Seorang person yang sedang di-track dengan ID persisten.
    ID tetap sama selama orang tersebut ada di frame (atau briefly hilang).
    """
    track_id:       int
    bbox:           tuple[int, int, int, int]   # (x1, y1, x2, y2)
    confidence:     float
    age:            int = 0          # Berapa frame sudah di-track
    hits:           int = 0          # Berapa kali berhasil di-match
    time_since_update: int = 0       # Frame sejak terakhir di-update
    face_detection: Optional[FaceDetection] = None

    @property
    def x1(self) -> int: return self.bbox[0]
    @property
    def y1(self) -> int: return self.bbox[1]
    @property
    def x2(self) -> int: return self.bbox[2]
    @property
    def y2(self) -> int: return self.bbox[3]

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def width(self)  -> int: return self.x2 - self.x1
    @property
    def height(self) -> int: return self.y2 - self.y1

    @property
    def area(self) -> int: return self.width * self.height

    def is_confirmed(self) -> bool:
        """Track dianggap confirmed setelah muncul minimal 3 frame."""
        return self.hits >= 3

    def face_center(self) -> Optional[tuple[float, float]]:
        """Center wajah jika ada face detection."""
        if self.face_detection:
            return self.face_detection.center
        return self.center  # Fallback ke center bbox

    def to_dict(self) -> dict:
        return {
            "track_id":   self.track_id,
            "bbox":       list(self.bbox),
            "center":     list(self.center),
            "confidence": self.confidence,
            "age":        self.age,
        }


# ─── Person Tracker Class ─────────────────────────────────────────────────────

class PersonTracker:
    """
    Multi-person tracker berbasis DeepSORT.

    Cara kerja:
    1. Terima list FaceDetection dari FaceDetector
    2. Cocokkan dengan track yang ada (Kalman predict + Hungarian match)
    3. Buat track baru untuk deteksi yang tidak match
    4. Hapus track yang sudah lama tidak ter-update

    Usage:
        tracker = PersonTracker()
        for frame in frames:
            detections = detector.detect(frame)
            tracked = tracker.update(detections, frame)
            for person in tracked:
                print(person.track_id, person.center)
    """

    def __init__(
        self,
        max_age:         int   = 30,    # Frame sebelum track dihapus jika tidak terdeteksi
        min_hits:        int   = 3,     # Minimal deteksi sebelum track dikonfirmasi
        iou_threshold:   float = 0.3,   # IoU untuk matching
        max_cosine_dist: float = 0.4,   # Similarity threshold untuk Re-ID
    ):
        self.max_age         = max_age
        self.min_hits        = min_hits
        self.iou_threshold   = iou_threshold
        self.max_cosine_dist = max_cosine_dist
        self._tracker        = None
        self._initialized    = False
        self._load_tracker()

    def _load_tracker(self) -> None:
        """Inisialisasi DeepSORT tracker."""
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort

            self._tracker = DeepSort(
                max_age=self.max_age,
                n_init=self.min_hits,
                nms_max_overlap=1.0,
                max_cosine_distance=self.max_cosine_dist,
                nn_budget=None,
                override_track_class=None,
                embedder="mobilenet",          # Lightweight Re-ID model
                half=True,                     # FP16 untuk kecepatan
                bgr=True,                      # Input frame dalam BGR (OpenCV default)
                embedder_gpu=True,
                embedder_model_name=None,
                embedder_wts=None,
                polygon=False,
                today=None,
            )
            self._initialized = True
            logger.success("✅ DeepSORT tracker initialized")

        except ImportError:
            logger.warning(
                "⚠️ deep_sort_realtime tidak terinstall, gunakan SimpleTracker.\n"
                "   Install: pip install deep-sort-realtime"
            )
            self._tracker     = None
            self._initialized = False

        except Exception as e:
            logger.warning(f"⚠️ DeepSORT init error: {e}. Fallback ke SimpleTracker.")
            self._tracker     = None
            self._initialized = False

    def update(
        self,
        detections: list[FaceDetection],
        frame:      np.ndarray,
    ) -> list[TrackedPerson]:
        """
        Update tracker dengan deteksi terbaru.

        Args:
            detections: List FaceDetection dari FaceDetector.
            frame:      Frame BGR untuk feature extraction Re-ID.

        Returns:
            List TrackedPerson yang sedang aktif di-track.
        """
        if not detections:
            # Masih update tracker dengan empty list agar track tidak langsung hilang
            if self._initialized and self._tracker:
                try:
                    self._tracker.update_tracks([], frame=frame)
                except Exception:
                    pass
            return []

        if self._initialized and self._tracker:
            return self._update_deepsort(detections, frame)
        else:
            return self._update_simple(detections, frame)

    def _update_deepsort(
        self,
        detections: list[FaceDetection],
        frame: np.ndarray,
    ) -> list[TrackedPerson]:
        """Update menggunakan DeepSORT."""
        try:
            # Format untuk DeepSORT: list of ([x1,y1,w,h], confidence, class_id)
            raw_detections = []
            for det in detections:
                tlwh = list(det.to_tlwh())   # [top, left, width, height]
                raw_detections.append((tlwh, det.confidence, "face"))

            tracks = self._tracker.update_tracks(raw_detections, frame=frame)

            tracked_persons = []
            for track in tracks:
                if not track.is_confirmed():
                    continue

                try:
                    ltrb = track.to_ltrb()  # [left, top, right, bottom]
                    x1, y1, x2, y2 = map(int, ltrb)
                except Exception:
                    continue

                # Cari face detection yang paling dekat dengan track ini
                track_center = ((x1 + x2) / 2, (y1 + y2) / 2)
                closest_det  = self._find_closest_detection(track_center, detections)

                tracked_persons.append(TrackedPerson(
                    track_id=track.track_id,
                    bbox=(x1, y1, x2, y2),
                    confidence=track.get_det_conf() or 0.5,
                    age=track.age,
                    hits=track.hits,
                    time_since_update=track.time_since_update,
                    face_detection=closest_det,
                ))

            return tracked_persons

        except Exception as e:
            logger.warning(f"⚠️ DeepSORT update error: {e}")
            return self._update_simple(detections, frame)

    def _update_simple(
        self,
        detections: list[FaceDetection],
        frame: np.ndarray,
    ) -> list[TrackedPerson]:
        """
        Fallback tracker sederhana berbasis IoU matching.
        Digunakan jika DeepSORT tidak tersedia.
        """
        if not hasattr(self, "_simple_tracks"):
            self._simple_tracks: dict[int, dict] = {}
            self._next_id = 1

        # Predict: update frame count
        for tid in list(self._simple_tracks.keys()):
            self._simple_tracks[tid]["age"] += 1
            self._simple_tracks[tid]["time_since_update"] += 1
            if self._simple_tracks[tid]["time_since_update"] > self.max_age:
                del self._simple_tracks[tid]

        # Match detections ke existing tracks via IoU
        matched      = {}  # det_idx → track_id
        used_tracks  = set()

        for det_idx, det in enumerate(detections):
            best_iou = self.iou_threshold
            best_tid = None

            for tid, track in self._simple_tracks.items():
                if tid in used_tracks:
                    continue
                iou = self._compute_iou(det.bbox, track["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is not None:
                matched[det_idx]  = best_tid
                used_tracks.add(best_tid)
                self._simple_tracks[best_tid].update({
                    "bbox":              det.bbox,
                    "confidence":        det.confidence,
                    "time_since_update": 0,
                    "hits":              self._simple_tracks[best_tid]["hits"] + 1,
                })
            else:
                # Buat track baru
                new_id = self._next_id
                self._next_id += 1
                self._simple_tracks[new_id] = {
                    "bbox":              det.bbox,
                    "confidence":        det.confidence,
                    "age":               0,
                    "hits":              1,
                    "time_since_update": 0,
                }
                matched[det_idx] = new_id

        # Build result
        result = []
        for det_idx, det in enumerate(detections):
            tid = matched.get(det_idx)
            if tid is None:
                continue
            track = self._simple_tracks.get(tid)
            if track and track["hits"] >= self.min_hits:
                result.append(TrackedPerson(
                    track_id=tid,
                    bbox=track["bbox"],
                    confidence=track["confidence"],
                    age=track["age"],
                    hits=track["hits"],
                    time_since_update=track["time_since_update"],
                    face_detection=det,
                ))

        return result

    @staticmethod
    def _compute_iou(box_a: tuple, box_b: tuple) -> float:
        """Hitung Intersection over Union antara dua bbox."""
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        intersection = (ix2 - ix1) * (iy2 - iy1)
        area_a       = (ax2 - ax1) * (ay2 - ay1)
        area_b       = (bx2 - bx1) * (by2 - by1)
        union        = area_a + area_b - intersection

        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _find_closest_detection(
        center: tuple[float, float],
        detections: list[FaceDetection],
        max_dist: float = 150.0,
    ) -> Optional[FaceDetection]:
        """Cari FaceDetection terdekat dari titik center."""
        if not detections:
            return None

        cx, cy = center
        best_det  = None
        best_dist = max_dist

        for det in detections:
            dx, dy = det.center
            dist   = ((cx - dx) ** 2 + (cy - dy) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_det  = det

        return best_det

    def reset(self) -> None:
        """Reset tracker (untuk video baru)."""
        self._load_tracker()
        if hasattr(self, "_simple_tracks"):
            self._simple_tracks = {}
            self._next_id = 1
        logger.info("🔄 PersonTracker di-reset")
