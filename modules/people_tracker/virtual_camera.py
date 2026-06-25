"""
modules/people_tracker/virtual_camera.py
──────────────────────────────────────────
Virtual Camera — menghasilkan efek "kamera mengikuti speaker".

Cara kerja:
  1. Tentukan "target region" berdasarkan posisi speaker (dengan padding)
  2. Smooth pergerakan menggunakan exponential moving average (EMA)
  3. Crop & resize frame ke output resolution

Mendukung:
  - Auto aspect ratio (16:9 landscape, 9:16 portrait/Shorts, 1:1 square)
  - Smooth zoom-in ke speaker tunggal
  - Multi-speaker: zoom-out agar semua kelihatan
  - Deadzone: tidak bergerak jika pergerakan sangat kecil (mengurangi jitter)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from loguru import logger

from modules.people_tracker.person_tracker import TrackedPerson


# ─── Data Models ──────────────────────────────────────────────────────────────

@dataclass
class CropRegion:
    """Region crop dalam pixel coordinates (float untuk smooth interpolation)."""
    x: float       # Left
    y: float       # Top
    w: float       # Width
    h: float       # Height

    @property
    def cx(self) -> float: return self.x + self.w / 2
    @property
    def cy(self) -> float: return self.y + self.h / 2
    @property
    def x2(self) -> float: return self.x + self.w
    @property
    def y2(self) -> float: return self.y + self.h

    def to_int(self) -> tuple[int, int, int, int]:
        """(x1, y1, x2, y2) sebagai int."""
        return (int(self.x), int(self.y), int(self.x + self.w), int(self.y + self.h))

    def clamped(self, frame_w: int, frame_h: int) -> "CropRegion":
        """Pastikan crop region tidak keluar batas frame."""
        x  = max(0.0, min(self.x, frame_w - self.w))
        y  = max(0.0, min(self.y, frame_h - self.h))
        w  = min(self.w,  float(frame_w))
        h  = min(self.h,  float(frame_h))
        return CropRegion(x, y, w, h)


# ─── Output Presets ───────────────────────────────────────────────────────────

OUTPUT_PRESETS = {
    "shorts":    (1080, 1920),  # 9:16 — YouTube Shorts / TikTok / Reels
    "landscape": (1920, 1080),  # 16:9 — YouTube Standard
    "square":    (1080, 1080),  # 1:1  — Instagram Post
    "portrait":  (1080, 1350),  # 4:5  — Instagram Portrait
}


# ─── Virtual Camera ───────────────────────────────────────────────────────────

class VirtualCamera:
    """
    Menghasilkan efek kamera virtual yang mengikuti speaker.

    Algoritma:
    - Target crop dihitung dari bbox speaker + contextual padding
    - Posisi kamera di-smooth menggunakan EMA untuk menghilangkan jitter
    - Deadzone: tidak bergerak jika target < deadzone_px dari posisi saat ini
    """

    def __init__(
        self,
        output_preset:    str   = "shorts",       # "shorts", "landscape", "square"
        smooth_factor:    float = 0.08,            # EMA alpha: kecil = lebih lambat/smooth
        zoom_speed:       float = 0.05,            # Kecepatan zoom in/out
        padding_ratio:    float = 0.35,            # Padding sekitar wajah (35%)
        min_zoom:         float = 0.4,             # Minimal 40% dari frame (max zoom in)
        max_zoom:         float = 1.0,             # Maksimal 100% dari frame (no zoom)
        deadzone_px:      float = 8.0,             # Tidak bergerak jika < N px
        multi_speaker_padding: float = 0.20,       # Ekstra padding untuk multi-orang
    ):
        w, h = OUTPUT_PRESETS.get(output_preset, (1080, 1920))
        self.out_w            = w
        self.out_h            = h
        self.target_ratio     = w / h              # Output aspect ratio

        self.smooth_factor    = smooth_factor
        self.zoom_speed       = zoom_speed
        self.padding_ratio    = padding_ratio
        self.min_zoom         = min_zoom
        self.max_zoom         = max_zoom
        self.deadzone_px      = deadzone_px
        self.multi_padding    = multi_speaker_padding

        # State
        self._current_crop:  Optional[CropRegion] = None
        self._target_crop:   Optional[CropRegion] = None
        self._frame_count:   int   = 0
        self._last_speaker:  Optional[int] = None

        logger.info(
            f"🎥 VirtualCamera init: output={output_preset} ({w}x{h}), "
            f"smooth={smooth_factor}, zoom_range=[{min_zoom:.0%},{max_zoom:.0%}]"
        )

    def _compute_target_crop(
        self,
        frame_w:          int,
        frame_h:          int,
        speaker:          Optional[TrackedPerson],
        all_persons:      list[TrackedPerson],
    ) -> CropRegion:
        """
        Hitung target crop region berdasarkan posisi speaker.

        Logic:
        - Jika ada 1 speaker → zoom in ke wajahnya
        - Jika tidak ada speaker → zoom out tampilkan semua orang
        - Jika tidak ada siapapun → center frame
        """
        out_ratio = self.out_w / self.out_h

        if speaker is not None:
            # ── Mode: Fokus ke speaker ────────────────────────────────────
            sx1, sy1, sx2, sy2 = speaker.bbox
            sw = sx2 - sx1
            sh = sy2 - sy1

            # Center pada wajah
            cx = (sx1 + sx2) / 2.0
            cy = (sy1 + sy2) / 2.0

            # Padding sekitar wajah
            pad_x = sw * (0.5 + self.padding_ratio)
            pad_y = sh * (1.0 + self.padding_ratio * 1.5)  # Lebih banyak di atas/bawah

            # Hitung crop size dengan mempertahankan aspect ratio output
            crop_h = pad_y * 2.0
            crop_w = crop_h * out_ratio

            # Pastikan tidak terlalu kecil (zoom terlalu dalam)
            min_crop_w = frame_w * self.min_zoom
            min_crop_h = frame_h * self.min_zoom
            crop_w = max(crop_w, min_crop_w)
            crop_h = max(crop_h, min_crop_h)

            # Sesuaikan ke aspect ratio output
            if crop_w / crop_h > out_ratio:
                crop_h = crop_w / out_ratio
            else:
                crop_w = crop_h * out_ratio

            # Posisi crop (center pada speaker)
            cx_target = cx - crop_w / 2
            cy_target = cy - crop_h / 2

        elif all_persons:
            # ── Mode: Tampilkan semua orang ───────────────────────────────
            all_x1 = min(p.x1 for p in all_persons)
            all_y1 = min(p.y1 for p in all_persons)
            all_x2 = max(p.x2 for p in all_persons)
            all_y2 = max(p.y2 for p in all_persons)

            group_w = all_x2 - all_x1
            group_h = all_y2 - all_y1

            cx = (all_x1 + all_x2) / 2.0
            cy = (all_y1 + all_y2) / 2.0

            pad    = 1.0 + self.multi_padding
            crop_h = group_h * pad * 1.5
            crop_w = crop_h * out_ratio

            # Tidak lebih besar dari frame asli
            crop_w = min(crop_w, float(frame_w))
            crop_h = min(crop_h, float(frame_h))

            # Sesuaikan aspect ratio
            if crop_w / crop_h > out_ratio:
                crop_h = crop_w / out_ratio
            else:
                crop_w = crop_h * out_ratio

            cx_target = cx - crop_w / 2
            cy_target = cy - crop_h / 2

        else:
            # ── Mode: Center frame (tidak ada orang) ──────────────────────
            crop_w = frame_w * self.max_zoom
            crop_h = frame_h * self.max_zoom
            if crop_w / crop_h > out_ratio:
                crop_h = crop_w / out_ratio
            else:
                crop_w = crop_h * out_ratio
            cx_target = (frame_w - crop_w) / 2.0
            cy_target = (frame_h - crop_h) / 2.0

        # Clamp agar tidak keluar frame
        region = CropRegion(cx_target, cy_target, crop_w, crop_h)
        return region.clamped(frame_w, frame_h)

    def _smooth_crop(
        self,
        target: CropRegion,
        frame_w: int,
        frame_h: int,
    ) -> CropRegion:
        """
        Smooth interpolasi antara posisi saat ini dan target.
        Menggunakan Exponential Moving Average (EMA).
        """
        if self._current_crop is None:
            # Inisialisasi pertama
            self._current_crop = target
            return target

        cx, cy = self._current_crop.cx, self._current_crop.cy
        tx, ty = target.cx,             target.cy

        # Deadzone check — tidak bergerak jika sudah sangat dekat ke target
        dist = ((tx - cx) ** 2 + (ty - cy) ** 2) ** 0.5
        if dist < self.deadzone_px:
            # Hanya update zoom (w,h), tidak posisi
            new_w = self._current_crop.w + self.zoom_speed * (target.w - self._current_crop.w)
            new_h = self._current_crop.h + self.zoom_speed * (target.h - self._current_crop.h)
            new_x = self._current_crop.cx - new_w / 2
            new_y = self._current_crop.cy - new_h / 2
        else:
            alpha = self.smooth_factor
            new_cx = cx + alpha * (tx - cx)
            new_cy = cy + alpha * (ty - cy)
            new_w  = self._current_crop.w + self.zoom_speed * (target.w - self._current_crop.w)
            new_h  = self._current_crop.h + self.zoom_speed * (target.h - self._current_crop.h)
            new_x  = new_cx - new_w / 2
            new_y  = new_cy - new_h / 2

        new_crop = CropRegion(new_x, new_y, new_w, new_h).clamped(frame_w, frame_h)
        self._current_crop = new_crop
        return new_crop

    def process_frame(
        self,
        frame:           np.ndarray,
        speaker:         Optional[TrackedPerson],
        all_persons:     list[TrackedPerson],
        debug_overlay:   bool = False,
    ) -> np.ndarray:
        """
        Proses satu frame: crop + resize ke output resolution.

        Args:
            frame:         Input BGR frame.
            speaker:       TrackedPerson yang sedang berbicara (atau None).
            all_persons:   Semua orang yang terdeteksi.
            debug_overlay: Tambahkan overlay debug (bbox, tracking info).

        Returns:
            Output frame BGR dengan resolusi self.out_w × self.out_h.
        """
        frame_h, frame_w = frame.shape[:2]
        self._frame_count += 1

        # ── Hitung target crop ────────────────────────────────────────────
        target = self._compute_target_crop(frame_w, frame_h, speaker, all_persons)

        # ── Smooth interpolasi ────────────────────────────────────────────
        smooth = self._smooth_crop(target, frame_w, frame_h)

        # ── Crop ──────────────────────────────────────────────────────────
        x1, y1, x2, y2 = smooth.to_int()

        # Safety clamp (int conversion bisa bikin edge case)
        x1 = max(0, min(x1, frame_w - 2))
        y1 = max(0, min(y1, frame_h - 2))
        x2 = max(x1 + 2, min(x2, frame_w))
        y2 = max(y1 + 2, min(y2, frame_h))

        cropped = frame[y1:y2, x1:x2]

        # ── Resize ke output resolution ───────────────────────────────────
        if cropped.size == 0:
            # Fallback: return center crop
            cropped = frame[frame_h//4:3*frame_h//4, frame_w//4:3*frame_w//4]

        output = cv2.resize(cropped, (self.out_w, self.out_h), interpolation=cv2.INTER_LANCZOS4)

        # ── Debug overlay ─────────────────────────────────────────────────
        if debug_overlay:
            output = self._add_debug_overlay(output, speaker, all_persons, smooth)

        return output

    def _add_debug_overlay(
        self,
        frame:       np.ndarray,
        speaker:     Optional[TrackedPerson],
        all_persons: list[TrackedPerson],
        crop:        CropRegion,
    ) -> np.ndarray:
        """Tambahkan informasi debug di sudut frame."""
        frame = frame.copy()
        h, w  = frame.shape[:2]

        # Background panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (350, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        lines = [
            f"Frame: #{self._frame_count}",
            f"Persons: {len(all_persons)}",
            f"Speaker ID: {speaker.track_id if speaker else 'None'}",
            f"Crop: ({crop.x:.0f},{crop.y:.0f}) {crop.w:.0f}x{crop.h:.0f}",
        ]

        for i, line in enumerate(lines):
            cv2.putText(
                frame, line,
                (10, 22 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 180), 1, cv2.LINE_AA,
            )

        # Speaker label di bawah
        if speaker:
            label = f"🎤 SPEAKER: ID {speaker.track_id}"
            cv2.putText(
                frame, label,
                (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 255, 100), 2, cv2.LINE_AA,
            )

        return frame

    def reset(self) -> None:
        """Reset state untuk video baru."""
        self._current_crop  = None
        self._target_crop   = None
        self._frame_count   = 0
        self._last_speaker  = None
        logger.info("🔄 VirtualCamera di-reset")
