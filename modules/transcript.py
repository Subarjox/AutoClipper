from __future__ import annotations
import os
import re
from dataclasses import dataclass
from typing import Optional

from loguru import logger
from dotenv import load_dotenv

# Pastikan dotenv di-load otomatis
load_dotenv()

# ── Import berdasarkan referensi Wak (Jalur Internal _api) ────────────────────
try:
    from youtube_transcript_api._api import YouTubeTranscriptApi as YT
    from youtube_transcript_api import (
        NoTranscriptFound,
        TranscriptsDisabled,
        VideoUnavailable,
        CouldNotRetrieveTranscript,
    )
except ImportError:
    raise RuntimeError(
        "❌ youtube-transcript-api tidak terinstall!\n"
        "   Jalankan: pip install youtube-transcript-api"
    )

# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TranscriptSegment:
    text:     str
    start:    float
    duration: float

    @property
    def end(self) -> float:
        return self.start + self.duration

    def __str__(self) -> str:
        return f"[{self.start:.2f}s → {self.end:.2f}s] {self.text}"


@dataclass
class Transcript:
    video_id:  str
    language:  str
    segments:  list[TranscriptSegment]

    @property
    def full_text(self) -> str:
        return " ".join(seg.text for seg in self.segments)

    @property
    def duration_total(self) -> float:
        if not self.segments:
            return 0.0
        last = self.segments[-1]
        return last.start + last.duration

    def to_llm_format(self) -> str:
        return "\n".join(f"[{seg.start:.1f}] {seg.text}" for seg in self.segments)

    def get_text_in_range(self, start: float, end: float) -> list[TranscriptSegment]:
        return [
            seg for seg in self.segments
            if seg.start >= start and seg.end <= end + 1.0
        ]

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS (Diadaptasi dari referensi wak)
# ══════════════════════════════════════════════════════════════════════════════

def extract_video_id(url: str) -> str:
    url = url.strip()
    patterns = [r"(?:v=|youtu\.be/|embed/|shorts/)([a-zA-Z0-9_-]{11})"]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)

    if re.match(r"^[a-zA-Z0-9_-]{11}$", url):
        return url

    raise ValueError(f"Tidak bisa mengekstrak Video ID dari: '{url}'")

def get_text(x) -> str:
    if hasattr(x, "text"):
        return str(x.text).strip()
    if isinstance(x, dict) and "text" in x:
        return str(x["text"]).strip()
    return str(x).strip()

def get_start(x) -> float:
    if hasattr(x, "start"):
        return float(x.start)
    if isinstance(x, dict) and "start" in x:
        return float(x["start"])
    return 0.0

def get_duration(x) -> float:
    if hasattr(x, "duration"):
        return float(x.duration)
    if isinstance(x, dict) and "duration" in x:
        return float(x["duration"])
    return 0.0

def _parse_fetched_segments(fetched_data) -> list[TranscriptSegment]:
    segments = []
    for item in fetched_data:
        text = get_text(item)
        if text:  # Abaikan segment kosong
            segments.append(
                TranscriptSegment(
                    text=text,
                    start=get_start(item),
                    duration=get_duration(item)
                )
            )
    return segments

# ══════════════════════════════════════════════════════════════════════════════
# MAIN FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

PREFERRED_LANGUAGES = ["id", "en", "en-US", "en-GB"]

def get_transcript(
    url:            str,
    preferred_lang: Optional[str] = None,
    cookies_file:   Optional[str] = None,
    proxies:        Optional[dict] = None,
) -> Transcript:
    
    # ── 1. Auto-Detect Cookies ───────────────────────────────────────────────
    if not cookies_file:
        cookies_file = os.getenv("YOUTUBE_COOKIES_FILE")
        
    if not cookies_file and os.path.exists("cookies.txt"):
        cookies_file = "cookies.txt"

    # ── 2. Persiapan ID & Bahasa ─────────────────────────────────────────────
    video_id = extract_video_id(url)
    logger.info(f"📝 Mengambil transkrip — video ID: {video_id}")

    langs_to_try = []
    if preferred_lang:
        langs_to_try.append(preferred_lang)
    langs_to_try.extend(PREFERRED_LANGUAGES)
    langs_to_try = list(dict.fromkeys(langs_to_try))

    # ── 3. Ambil Transkrip via _api (Sesuai Referensi) ───────────────────────
    try:
        # Inisiasi API
        api = YT()
        
        # Injeksi cookie/proxy jika properti internalnya mendukung di versi ini
        # (Beberapa library bypass memungkinkannya via proxy/session patching, 
        # tapi secara default YT() akan menarik akses transkrip dasarnya)
        
        tl = api.list(video_id)
        
        raw_transcript = None
        used_language  = None

        # Prioritas A: Manual Caption (CC)
        for lang in langs_to_try:
            try:
                raw_transcript = tl.find_manually_created_transcript([lang])
                used_language  = lang
                logger.info(f"✅ Transkrip manual ditemukan (bahasa: {lang})")
                break
            except Exception:
                continue

        # Prioritas B: Auto-Generated
        if raw_transcript is None:
            for lang in langs_to_try:
                try:
                    raw_transcript = tl.find_generated_transcript([lang])
                    used_language  = lang
                    logger.warning(f"⚠️ Transkrip auto-generated (bahasa: {lang})")
                    break
                except Exception:
                    continue

        # Prioritas C: Ambil apapun yang ada di index pertama
        if raw_transcript is None:
            all_transcripts = list(tl)
            if not all_transcripts:
                raise RuntimeError("❌ Video ini tidak memiliki caption/subtitle sama sekali.")
            
            raw_transcript = all_transcripts[0]
            used_language = raw_transcript.language_code
            logger.warning(f"⚠️ Menggunakan transkrip fallback bahasa '{used_language}'")

        # ── 4. Fetch & Parse Data ────────────────────────────────────────────
        data = raw_transcript.fetch()
        segments = _parse_fetched_segments(data)

        if not segments:
            raise RuntimeError("Transkrip berhasil diambil tapi kosong (hanya track musik/tidak ada teks).")

        logger.success(f"✅ Berhasil menarik {len(segments)} baris transkrip.")
        return Transcript(video_id=video_id, language=used_language, segments=segments)

    except Exception as e:
        err_str = str(e).lower()
        if "no element found" in err_str or "line 1, column 0" in err_str:
            raise RuntimeError(
                f"❌ YouTube memblokir request / response kosong untuk video '{video_id}'.\n"
                "Cek kembali cookie.txt wak atau coba beri jeda waktu sebentar."
            )
        raise RuntimeError(f"❌ Terjadi kesalahan saat menarik transkrip: {e}")