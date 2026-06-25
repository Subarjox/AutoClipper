"""
modules/people_tracker/tracker_pipeline.py
────────────────────────────────────────────
Pipeline utama People Tracker.
Mengorkestrasi: FaceDetector → PersonTracker → ActiveSpeakerDetector → VirtualCamera

Alur per-frame:
  1. Baca frame dari video
  2. Deteksi wajah (YOLOv8-face)
  3. Track identitas (DeepSORT) → persistent ID
  4. Tentukan siapa yang berbicara (VAD + lip movement)
  5. Virtual camera mengikuti speaker
  6. Tulis frame ke output video
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Callable

import cv2
import numpy as np
from loguru import logger

from modules.people_tracker.face_detector   import FaceDetector
from modules.people_tracker.person_tracker  import PersonTracker, TrackedPerson
from modules.people_tracker.speaker_detector import ActiveSpeakerDetector
from modules.people_tracker.virtual_camera  import VirtualCamera, OUTPUT_PRESETS


# ─── Config ───────────────────────────────────────────────────────────────────

@dataclass
class TrackerConfig:
    """Konfigurasi lengkap pipeline People Tracker."""

    # Output
    output_preset:     str   = "shorts"     # "shorts", "landscape", "square"
    output_fps:        Optional[float] = None  # None = sama dengan input

    # Detection
    face_confidence:   float = 0.45
    face_min_size:     int   = 30           # Abaikan wajah < 30px

    # Tracking
    tracker_max_age:   int   = 30
    tracker_min_hits:  int   = 3

    # Camera
    camera_smooth:     float = 0.08        # EMA alpha (kecil = lebih smooth)
    camera_zoom_speed: float = 0.05
    padding:           float = 0.35
    min_zoom:          float = 0.35        # Max zoom in (35% frame width)
    max_zoom:          float = 1.0

    # Speaker
    speaker_smooth_window: int   = 15
    min_lip_score:         float = 0.05

    # Processing
    skip_frames:       int   = 0           # Proses 1 dari N+1 frame (0 = semua)
    debug_overlay:     bool  = False        # Tambahkan overlay debug
    show_preview:      bool  = False        # Tampilkan preview window

    # Device
    device:            str   = "auto"      # "auto", "cpu", "cuda"


@dataclass
class TrackerStats:
    """Statistik hasil processing."""
    total_frames:     int   = 0
    processed_frames: int   = 0
    frames_with_face: int   = 0
    unique_persons:   set   = field(default_factory=set)
    speaker_changes:  int   = 0
    processing_time:  float = 0.0

    @property
    def fps_actual(self) -> float:
        return self.processed_frames / max(self.processing_time, 0.001)

    @property
    def unique_count(self) -> int:
        return len(self.unique_persons)

    def summary(self) -> str:
        return (
            f"Frames: {self.total_frames} total, {self.processed_frames} diproses\n"
            f"Wajah ditemukan: {self.frames_with_face} frames\n"
            f"Orang unik terdeteksi: {self.unique_count}\n"
            f"Speaker switches: {self.speaker_changes}\n"
            f"Processing speed: {self.fps_actual:.1f} fps"
        )


# ─── Main Pipeline ────────────────────────────────────────────────────────────

class PeopleTrackerPipeline:
    """
    Pipeline lengkap People Tracker.

    Usage:
        pipeline = PeopleTrackerPipeline(TrackerConfig(output_preset="shorts"))
        pipeline.process_video("input.mp4", "output.mp4")
    """

    def __init__(self, config: Optional[TrackerConfig] = None):
        self.config = config or TrackerConfig()
        self._init_components()

    def _init_components(self) -> None:
        """Inisialisasi semua komponen pipeline."""
        logger.info("🚀 Inisialisasi People Tracker Pipeline...")

        self.face_detector = FaceDetector(
            confidence=self.config.face_confidence,
            device=self.config.device,
        )

        self.person_tracker = PersonTracker(
            max_age=self.config.tracker_max_age,
            min_hits=self.config.tracker_min_hits,
        )

        self.speaker_detector = ActiveSpeakerDetector(
            smoothing_window=self.config.speaker_smooth_window,
            min_lip_score=self.config.min_lip_score,
        )

        self.virtual_cam = VirtualCamera(
            output_preset=self.config.output_preset,
            smooth_factor=self.config.camera_smooth,
            zoom_speed=self.config.camera_zoom_speed,
            padding_ratio=self.config.padding,
            min_zoom=self.config.min_zoom,
            max_zoom=self.config.max_zoom,
        )

        logger.success("✅ Semua komponen berhasil diinisialisasi")

    def process_video(
        self,
        input_path:        Path,
        output_path:       Path,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> TrackerStats:
        """
        Proses video lengkap: track speaker & reframe.

        Args:
            input_path:        Path video input.
            output_path:       Path video output.
            progress_callback: Dipanggil dengan (frame_idx, total_frames, status_msg).

        Returns:
            TrackerStats berisi statistik pemrosesan.
        """
        input_path  = Path(input_path)
        output_path = Path(output_path)

        if not input_path.exists():
            raise FileNotFoundError(f"❌ Video tidak ditemukan: {input_path}")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # ── Buka video input ──────────────────────────────────────────────
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"❌ Tidak bisa membuka video: {input_path}")

        input_fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
        input_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        input_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        output_fps   = self.config.output_fps or input_fps

        out_w, out_h = OUTPUT_PRESETS.get(self.config.output_preset, (1080, 1920))

        logger.info(
            f"📹 Input: {input_w}x{input_h} @ {input_fps:.1f}fps, {total_frames} frames\n"
            f"   Output: {out_w}x{out_h} @ {output_fps:.1f}fps ({self.config.output_preset})"
        )

        # ── Pre-process audio untuk speaker detection ─────────────────────
        logger.info("🎵 Pre-processing audio...")
        self.speaker_detector.prepare_audio(input_path, total_frames, input_fps)

        # ── Setup video writer (sementara tanpa audio) ────────────────────
        temp_video = output_path.with_suffix(".temp.mp4")
        fourcc     = cv2.VideoWriter_fourcc(*"mp4v")
        writer     = cv2.VideoWriter(str(temp_video), fourcc, output_fps, (out_w, out_h))

        if not writer.isOpened():
            raise RuntimeError("❌ Tidak bisa membuat video writer.")

        # ── Reset semua komponen ──────────────────────────────────────────
        self.person_tracker.reset()
        self.speaker_detector.reset()
        self.speaker_detector.prepare_audio(input_path, total_frames, input_fps)
        self.virtual_cam.reset()

        # ── State tracking ────────────────────────────────────────────────
        stats              = TrackerStats()
        start_time         = time.time()
        last_speaker_id    = None
        last_tracked       = []
        frame_idx          = 0

        logger.info(f"🎬 Memulai processing {total_frames} frames...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            stats.total_frames += 1

            # ── Skip frames untuk kecepatan ───────────────────────────────
            if self.config.skip_frames > 0 and frame_idx % (self.config.skip_frames + 1) != 0:
                # Gunakan tracking terakhir untuk frame yang di-skip
                output_frame = self.virtual_cam.process_frame(
                    frame,
                    speaker=self._find_person_by_id(last_speaker_id, last_tracked),
                    all_persons=last_tracked,
                    debug_overlay=self.config.debug_overlay,
                )
                writer.write(output_frame)
                frame_idx += 1
                continue

            stats.processed_frames += 1

            # ── Step 1: Deteksi wajah ─────────────────────────────────────
            face_detections = self.face_detector.detect(
                frame,
                min_face_size=self.config.face_min_size,
            )

            if face_detections:
                stats.frames_with_face += 1

            # ── Step 2: Track identitas ───────────────────────────────────
            tracked_persons = self.person_tracker.update(face_detections, frame)

            for p in tracked_persons:
                stats.unique_persons.add(p.track_id)

            last_tracked = tracked_persons

            # ── Step 3: Deteksi active speaker ────────────────────────────
            speaker_id = self.speaker_detector.detect_active_speaker(
                frame, frame_idx, tracked_persons
            )

            if speaker_id != last_speaker_id:
                stats.speaker_changes += 1
                last_speaker_id = speaker_id
                if speaker_id is not None:
                    logger.debug(f"   Frame {frame_idx}: Speaker → ID {speaker_id}")

            speaker = self._find_person_by_id(speaker_id, tracked_persons)

            # ── Step 4: Virtual camera reframe ────────────────────────────
            output_frame = self.virtual_cam.process_frame(
                frame,
                speaker=speaker,
                all_persons=tracked_persons,
                debug_overlay=self.config.debug_overlay,
            )

            # ── Step 5: Preview (opsional) ────────────────────────────────
            if self.config.show_preview:
                preview = cv2.resize(output_frame, (540, 960) if out_w < out_h else (960, 540))
                cv2.imshow("People Tracker Preview (Q to quit)", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Preview ditutup oleh user")
                    break

            writer.write(output_frame)
            frame_idx += 1

            # ── Progress callback ──────────────────────────────────────────
            if progress_callback and frame_idx % 30 == 0:
                pct = int(frame_idx / max(total_frames, 1) * 100)
                n_persons = len(tracked_persons)
                spk_info  = f"Speaker: ID {speaker_id}" if speaker_id else "Speaker: -"
                progress_callback(
                    frame_idx, total_frames,
                    f"Frame {frame_idx}/{total_frames} ({pct}%) | {n_persons} orang | {spk_info}"
                )

        # ── Cleanup ───────────────────────────────────────────────────────
        cap.release()
        writer.release()
        if self.config.show_preview:
            cv2.destroyAllWindows()

        stats.processing_time = time.time() - start_time

        logger.info(f"⏱️  Processing selesai dalam {stats.processing_time:.1f}s ({stats.fps_actual:.1f} fps)")

        # ── Gabungkan dengan audio asli menggunakan ffmpeg ────────────────
        self._merge_audio(input_path, temp_video, output_path)

        logger.success(f"✅ Output tersimpan: {output_path}")
        logger.info(f"\n{stats.summary()}")

        return stats

    @staticmethod
    def _find_person_by_id(
        track_id: Optional[int],
        persons: list[TrackedPerson],
    ) -> Optional[TrackedPerson]:
        """Cari TrackedPerson berdasarkan track_id."""
        if track_id is None:
            return None
        for p in persons:
            if p.track_id == track_id:
                return p
        return None

    @staticmethod
    def _merge_audio(
        original_video: Path,
        processed_video: Path,
        output_path: Path,
    ) -> None:
        """
        Gabungkan audio dari video asli dengan video hasil tracking.
        Video tracker tidak menyimpan audio, jadi kita ambil dari aslinya.
        """
        import subprocess

        logger.info("🎵 Menggabungkan audio ke output video...")

        cmd = [
            "ffmpeg", "-y",
            "-i", str(processed_video),    # Video hasil tracker (tanpa audio)
            "-i", str(original_video),      # Video asli (ambil audionya)
            "-c:v", "copy",                 # Copy video stream (tidak re-encode)
            "-c:a", "aac",
            "-b:a", "128k",
            "-map", "0:v:0",               # Video dari input pertama
            "-map", "1:a:0",               # Audio dari input kedua (original)
            "-shortest",                   # Stop saat track terpendek selesai
            str(output_path),
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if result.returncode != 0:
                logger.warning(f"⚠️ Audio merge failed, copy video saja: {result.stderr[-500:]}")
                import shutil
                shutil.copy2(processed_video, output_path)
        except Exception as e:
            logger.warning(f"⚠️ Audio merge error: {e}")
            import shutil
            shutil.copy2(processed_video, output_path)
        finally:
            # Hapus file temp
            try:
                processed_video.unlink(missing_ok=True)
            except Exception:
                pass


# ─── Convenience Function ─────────────────────────────────────────────────────

def track_and_reframe(
    input_video:   str | Path,
    output_video:  str | Path,
    preset:        str  = "shorts",
    smooth:        float = 0.08,
    debug:         bool  = False,
    progress_callback: Optional[Callable] = None,
) -> TrackerStats:
    """
    Shortcut untuk menjalankan pipeline dengan konfigurasi default.

    Args:
        input_video:  Path video input.
        output_video: Path video output.
        preset:       "shorts" (9:16), "landscape" (16:9), "square" (1:1).
        smooth:       Camera smoothness (0.03=sangat smooth, 0.15=responsif).
        debug:        Tampilkan debug overlay.
        progress_callback: Optional callback(frame, total, msg).

    Returns:
        TrackerStats.

    Example:
        stats = track_and_reframe("podcast.mp4", "podcast_shorts.mp4", preset="shorts")
        print(stats.summary())
    """
    config = TrackerConfig(
        output_preset=preset,
        camera_smooth=smooth,
        debug_overlay=debug,
    )
    pipeline = PeopleTrackerPipeline(config)
    return pipeline.process_video(
        Path(input_video),
        Path(output_video),
        progress_callback=progress_callback,
    )
