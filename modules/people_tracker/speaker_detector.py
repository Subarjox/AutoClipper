"""
modules/people_tracker/speaker_detector.py
───────────────────────────────────────────
Deteksi siapa yang sedang berbicara (Active Speaker Detection).

Strategi dual-layer:
  Layer 1: Audio VAD (Silero VAD) — deteksi KAPAN ada suara
  Layer 2: Lip Movement Analysis (MediaPipe) — deteksi SIAPA yang ngomong

Cara kerjanya:
  1. Ekstrak audio dari video
  2. Silero VAD → tau frame mana yang ada speech
  3. Untuk frame bersuara → MediaPipe cek lip movement semua wajah
  4. Wajah dengan lip movement terbesar = active speaker

Bonus: Gaze/head direction sebagai tiebreaker
"""

from __future__ import annotations
import io
import subprocess
import tempfile
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

from modules.people_tracker.person_tracker import TrackedPerson


# ─── Audio VAD ────────────────────────────────────────────────────────────────

class AudioVAD:
    """
    Voice Activity Detection menggunakan Silero VAD.
    Menghasilkan mask per-frame: True jika ada speech, False jika silence.
    """

    SAMPLE_RATE = 16000  # Silero VAD butuh 16kHz

    def __init__(self):
        self._model   = None
        self._utils   = None
        self._loaded  = False
        self._load()

    def _load(self) -> None:
        try:
            import torch
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
            self._model  = model
            self._utils  = utils
            self._loaded = True
            logger.success("✅ Silero VAD loaded")
        except Exception as e:
            logger.warning(f"⚠️ Silero VAD gagal load: {e}. Fallback ke energy-based VAD.")
            self._loaded = False

    def extract_audio_from_video(self, video_path: Path) -> Optional[np.ndarray]:
        """Ekstrak audio dari video dan resample ke 16kHz mono."""
        try:
            cmd = [
                "ffmpeg", "-y",
                "-i", str(video_path),
                "-vn",                          # No video
                "-acodec", "pcm_s16le",         # PCM 16-bit
                "-ar", str(self.SAMPLE_RATE),   # 16kHz
                "-ac", "1",                     # Mono
                "-f", "wav",
                "pipe:1",                       # Output ke stdout
            ]
            proc   = subprocess.run(cmd, capture_output=True, timeout=120)
            wav_data = proc.stdout

            if not wav_data or len(wav_data) < 100:
                logger.warning("⚠️ Tidak ada audio di video")
                return None

            import wave
            with wave.open(io.BytesIO(wav_data)) as wf:
                frames     = wf.readframes(wf.getnframes())
                audio_np   = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
                audio_np  /= 32768.0  # Normalize ke -1.0 .. 1.0

            logger.info(f"🎵 Audio diekstrak: {len(audio_np) / self.SAMPLE_RATE:.1f}s")
            return audio_np

        except Exception as e:
            logger.error(f"❌ Audio extraction error: {e}")
            return None

    def get_speech_mask_per_frame(
        self,
        audio: np.ndarray,
        total_frames: int,
        fps: float,
    ) -> np.ndarray:
        """
        Hasilkan boolean array berukuran total_frames.
        True = frame ini ada speech, False = silence.

        Args:
            audio:        Audio numpy array (float32, normalized).
            total_frames: Total frame di video.
            fps:          Frame rate video.

        Returns:
            np.ndarray of bool, shape (total_frames,)
        """
        if audio is None or len(audio) == 0:
            return np.ones(total_frames, dtype=bool)  # Asumsikan semua ada speech

        if self._loaded:
            return self._silero_mask(audio, total_frames, fps)
        else:
            return self._energy_mask(audio, total_frames, fps)

    def _silero_mask(
        self,
        audio: np.ndarray,
        total_frames: int,
        fps: float,
    ) -> np.ndarray:
        """Silero VAD-based mask."""
        import torch
        try:
            get_speech_timestamps = self._utils[0]

            audio_tensor = torch.from_numpy(audio)
            timestamps   = get_speech_timestamps(
                audio_tensor,
                self._model,
                sampling_rate=self.SAMPLE_RATE,
                threshold=0.5,
                min_speech_duration_ms=150,
                min_silence_duration_ms=100,
            )

            # Konversi timestamps audio ke frame mask
            mask = np.zeros(total_frames, dtype=bool)
            for ts in timestamps:
                start_s   = ts["start"] / self.SAMPLE_RATE
                end_s     = ts["end"]   / self.SAMPLE_RATE
                start_f   = max(0, int(start_s * fps))
                end_f     = min(total_frames, int(end_s * fps) + 1)
                mask[start_f:end_f] = True

            speech_pct = mask.mean() * 100
            logger.info(f"🎤 VAD: {speech_pct:.1f}% frames mengandung speech")
            return mask

        except Exception as e:
            logger.warning(f"⚠️ Silero mask error: {e}, fallback energy")
            return self._energy_mask(audio, total_frames, fps)

    def _energy_mask(
        self,
        audio: np.ndarray,
        total_frames: int,
        fps: float,
    ) -> np.ndarray:
        """
        Fallback: energy-based VAD.
        RMS energy > threshold → speech.
        """
        samples_per_frame = max(1, int(self.SAMPLE_RATE / fps))
        mask = np.zeros(total_frames, dtype=bool)

        # Hitung threshold adaptif (mean + 1 std)
        frame_energies = []
        for i in range(total_frames):
            start = i * samples_per_frame
            end   = min(start + samples_per_frame, len(audio))
            if start >= len(audio):
                break
            rms = np.sqrt(np.mean(audio[start:end] ** 2))
            frame_energies.append(rms)

        if not frame_energies:
            return np.ones(total_frames, dtype=bool)

        energies  = np.array(frame_energies)
        threshold = np.mean(energies) * 0.3  # 30% dari rata-rata

        for i, e in enumerate(energies):
            mask[i] = e > threshold

        logger.info(f"🎵 Energy VAD: {mask.mean()*100:.1f}% frames ada speech")
        return mask


# ─── Lip Movement Analyzer ────────────────────────────────────────────────────

class LipMovementAnalyzer:
    """
    Analisis gerakan bibir menggunakan MediaPipe Face Mesh.
    Wajah yang bibirnya paling bergerak = kemungkinan sedang berbicara.
    """

    # Indeks landmark bibir di MediaPipe Face Mesh (468 landmarks total)
    # Inner lip landmarks
    LIP_UPPER_INNER = [13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
    LIP_LOWER_INNER = [13, 14, 17, 84, 181, 91, 146, 61, 185, 40, 39, 37, 0, 267, 269, 270, 409]
    LIP_ALL_INNER   = list(set(LIP_UPPER_INNER + LIP_LOWER_INNER))

    def __init__(self):
        self._face_mesh  = None
        self._mp_drawing = None
        self._loaded     = False
        self._lip_history: dict[int, deque] = defaultdict(lambda: deque(maxlen=10))
        self._load()

    def _load(self) -> None:
        try:
            import mediapipe as mp
            self._mp_face_mesh = mp.solutions.face_mesh
            self._face_mesh = self._mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=10,           # Support sampai 10 orang
                refine_landmarks=True,      # Lebih akurat untuk bibir & mata
                min_detection_confidence=0.4,
                min_tracking_confidence=0.4,
            )
            self._mp_drawing = mp.solutions.drawing_utils
            self._loaded = True
            logger.success("✅ MediaPipe Face Mesh loaded")
        except ImportError:
            logger.warning("⚠️ MediaPipe tidak terinstall. pip install mediapipe")
        except Exception as e:
            logger.warning(f"⚠️ MediaPipe init error: {e}")

    def compute_lip_openness(self, face_region: np.ndarray) -> float:
        """
        Hitung seberapa 'terbuka' bibir di cropped face region.

        Args:
            face_region: Cropped BGR image berisi wajah.

        Returns:
            float: 0.0 (bibir tertutup/tidak ngomong) - 1.0 (bibir terbuka lebar)
        """
        if not self._loaded or face_region is None or face_region.size == 0:
            return 0.0

        try:
            import cv2
            import mediapipe as mp

            h, w = face_region.shape[:2]
            if h < 10 or w < 10:
                return 0.0

            rgb = cv2.cvtColor(face_region, cv2.COLOR_BGR2RGB)
            results = self._face_mesh.process(rgb)

            if not results.multi_face_landmarks:
                return 0.0

            # Ambil face pertama (diasumsikan hanya ada satu wajah di crop)
            landmarks = results.multi_face_landmarks[0].landmark

            # Ambil koordinat landmark bibir atas dan bawah tengah
            upper_lip_center = landmarks[13]   # Tengah bibir atas
            lower_lip_center = landmarks[14]   # Tengah bibir bawah

            # Hitung vertical distance (mouth openness)
            uy = upper_lip_center.y * h
            ly = lower_lip_center.y * h
            mouth_height = abs(ly - uy)

            # Normalisasi dengan tinggi wajah
            mouth_openness = mouth_height / h

            # Skala ke 0-1 (biasanya 0-0.15 range)
            normalized = min(1.0, mouth_openness / 0.12)
            return float(normalized)

        except Exception as e:
            logger.debug(f"Lip analysis error: {e}")
            return 0.0

    def analyze_frame(
        self,
        frame: np.ndarray,
        tracked_persons: list[TrackedPerson],
    ) -> dict[int, float]:
        """
        Analisis lip movement semua orang dalam frame.

        Args:
            frame:           Full BGR frame.
            tracked_persons: List orang yang di-track.

        Returns:
            Dict {track_id: lip_openness_score}
        """
        if not tracked_persons:
            return {}

        scores = {}
        h, w   = frame.shape[:2]

        for person in tracked_persons:
            x1, y1, x2, y2 = person.bbox

            # Padding sedikit untuk wajah
            pad = 10
            x1p = max(0, x1 - pad)
            y1p = max(0, y1 - pad)
            x2p = min(w, x2 + pad)
            y2p = min(h, y2 + pad)

            if x2p <= x1p or y2p <= y1p:
                scores[person.track_id] = 0.0
                continue

            face_crop = frame[y1p:y2p, x1p:x2p]
            openness  = self.compute_lip_openness(face_crop)

            # Tambahkan ke history untuk smoothing temporal
            self._lip_history[person.track_id].append(openness)

            # Gunakan rata-rata moving window
            history = list(self._lip_history[person.track_id])
            scores[person.track_id] = float(np.mean(history))

        return scores

    def reset_history(self) -> None:
        """Reset lip movement history (untuk video baru)."""
        self._lip_history.clear()


# ─── Active Speaker Detector ──────────────────────────────────────────────────

class ActiveSpeakerDetector:
    """
    Menggabungkan Audio VAD + Lip Movement untuk
    menentukan siapa yang sedang berbicara di setiap frame.

    Algoritma:
    1. Jika tidak ada speech (VAD = False) → speaker_id = None
    2. Jika ada speech → pilih orang dengan lip_score tertinggi
    3. Smoothing: speaker harus konsisten minimal N frame sebelum switch
    """

    def __init__(
        self,
        smoothing_window: int   = 15,    # Frame untuk smoothing speaker switch
        lip_weight:       float = 0.7,   # Weight lip movement
        size_weight:      float = 0.3,   # Weight ukuran wajah (lebih besar = lebih dekat)
        min_lip_score:    float = 0.05,  # Threshold minimum lip movement
    ):
        self.smoothing_window = smoothing_window
        self.lip_weight       = lip_weight
        self.size_weight      = size_weight
        self.min_lip_score    = min_lip_score

        self._vad          = AudioVAD()
        self._lip_analyzer = LipMovementAnalyzer()

        # State
        self._speech_mask:      Optional[np.ndarray] = None
        self._current_speaker:  Optional[int] = None
        self._speaker_history:  deque = deque(maxlen=smoothing_window)
        self._speaker_scores:   dict[int, deque] = defaultdict(lambda: deque(maxlen=20))

    def prepare_audio(self, video_path: Path, total_frames: int, fps: float) -> bool:
        """
        Pre-process audio sebelum video processing dimulai.
        Dipanggil sekali di awal.

        Returns:
            True jika berhasil, False jika video tidak punya audio.
        """
        logger.info("🎵 Memproses audio untuk speaker detection...")
        audio = self._vad.extract_audio_from_video(video_path)

        if audio is None:
            logger.warning("⚠️ Tidak ada audio — speaker detection pakai lip movement saja")
            self._speech_mask = np.ones(total_frames, dtype=bool)
            return False

        self._speech_mask = self._vad.get_speech_mask_per_frame(audio, total_frames, fps)
        return True

    def detect_active_speaker(
        self,
        frame:           np.ndarray,
        frame_idx:       int,
        tracked_persons: list[TrackedPerson],
    ) -> Optional[int]:
        """
        Tentukan siapa yang sedang berbicara di frame ini.

        Args:
            frame:           BGR frame.
            frame_idx:       Index frame (0-based).
            tracked_persons: Orang-orang yang sedang di-track.

        Returns:
            track_id speaker aktif, atau None jika tidak ada yang ngomong.
        """
        if not tracked_persons:
            return None

        # ── Cek VAD: ada speech di frame ini? ────────────────────────────
        has_speech = True
        if self._speech_mask is not None and frame_idx < len(self._speech_mask):
            has_speech = bool(self._speech_mask[frame_idx])

        if not has_speech:
            # Silence — tidak ada yang ngomong, tapi jangan reset langsung
            # agar tidak flickering
            self._speaker_history.append(None)
            return self._get_smoothed_speaker()

        # ── Hanya 1 orang → dia yang ngomong ─────────────────────────────
        if len(tracked_persons) == 1:
            speaker_id = tracked_persons[0].track_id
            self._speaker_history.append(speaker_id)
            return speaker_id

        # ── Multiple orang → pakai lip movement ──────────────────────────
        lip_scores = self._lip_analyzer.analyze_frame(frame, tracked_persons)

        # Hitung composite score untuk setiap orang
        composite_scores = {}
        max_area = max((p.area for p in tracked_persons), default=1)

        for person in tracked_persons:
            tid        = person.track_id
            lip_score  = lip_scores.get(tid, 0.0)
            size_score = person.area / max_area   # Normalisasi ukuran

            composite = (self.lip_weight * lip_score) + (self.size_weight * size_score)
            composite_scores[tid] = composite

            # Update rolling average
            self._speaker_scores[tid].append(lip_score)

        # Pilih yang tertinggi, tapi harus punya lip_score minimal
        best_tid    = None
        best_score  = 0.0

        for tid, score in composite_scores.items():
            avg_lip = np.mean(list(self._speaker_scores[tid]))
            if avg_lip >= self.min_lip_score and score > best_score:
                best_score = score
                best_tid   = tid

        # Fallback: jika tidak ada yang melewati threshold lip,
        # pilih yang paling besar (paling dekat kamera)
        if best_tid is None and tracked_persons:
            best_tid = max(tracked_persons, key=lambda p: p.area).track_id

        self._speaker_history.append(best_tid)
        return self._get_smoothed_speaker()

    def _get_smoothed_speaker(self) -> Optional[int]:
        """
        Smoothing: speaker yang paling sering muncul dalam window.
        Mencegah speaker flickering (switch terlalu cepat).
        """
        if not self._speaker_history:
            return None

        history = [x for x in self._speaker_history if x is not None]
        if not history:
            return None

        # Vote: siapa yang paling sering dalam window?
        counts = defaultdict(int)
        for tid in history:
            counts[tid] += 1

        winner = max(counts, key=counts.__getitem__)

        # Harus menang dengan margin jelas (>40% dari window)
        if counts[winner] >= len(self._speaker_history) * 0.4:
            self._current_speaker = winner
        # else: pertahankan speaker sebelumnya

        return self._current_speaker

    def reset(self) -> None:
        """Reset untuk video baru."""
        self._speech_mask     = None
        self._current_speaker = None
        self._speaker_history.clear()
        self._speaker_scores.clear()
        self._lip_analyzer.reset_history()
        logger.info("🔄 ActiveSpeakerDetector di-reset")
