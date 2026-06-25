"""
modules/llm_analyzer.py
───────────────────────
Analisis transkrip dengan LLM untuk mendapatkan klip terbaik.

Strategi untuk video panjang (30 menit - 1 jam+):
  1. COMPRESS transkrip: gabungkan segmen pendek, efisienkan token
  2. CHUNK transkrip: bagi per 8-10 menit, analisis tiap chunk paralel
  3. MERGE & RANK: gabungkan semua hasil, ranking ulang, buang duplikat
  4. TARGET klip: bukan 3-5, tapi N klip per jam (configurable)

Mendukung backend:
  1. llama-cpp-python (in-process, GGUF)  ← PRIMARY
  2. llama.cpp server (HTTP)              ← FALLBACK A
  3. Ollama / OpenAI (HTTP)               ← FALLBACK B
"""

from __future__ import annotations
import json
import math
import re
from pathlib import Path
from typing import Optional, Protocol

from loguru import logger
from pydantic import BaseModel, Field, field_validator

import config
from modules.transcript import Transcript, TranscriptSegment


# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

class ClipSuggestion(BaseModel):
    title:  str   = Field(..., description="Judul singkat klip")
    reason: str   = Field(..., description="Alasan kenapa klip ini menarik")
    start:  float = Field(..., description="Waktu mulai dalam detik")
    end:    float = Field(..., description="Waktu selesai dalam detik")
    hook:   str   = Field(default="", description="Hook untuk caption media sosial")
    score:  float = Field(default=0.5, description="Skor viral 0.0-1.0")

    @field_validator("end")
    @classmethod
    def end_must_be_after_start(cls, v: float, info) -> float:
        start = info.data.get("start", 0)
        if v <= start:
            raise ValueError(f"end ({v}s) harus > start ({start}s)")
        return v

    @property
    def duration(self) -> float:
        return self.end - self.start

    def clamp_duration(
        self,
        min_dur: int = config.MIN_CLIP_DURATION,
        max_dur: int = config.MAX_CLIP_DURATION,
    ) -> "ClipSuggestion":
        if self.duration < min_dur:
            return self.model_copy(update={"end": self.start + min_dur})
        if self.duration > max_dur:
            return self.model_copy(update={"end": self.start + max_dur})
        return self

    def overlaps(self, other: "ClipSuggestion", min_gap: float = 15.0) -> bool:
        """True jika klip ini overlap atau terlalu dekat dengan klip lain."""
        return not (self.end + min_gap <= other.start or other.end + min_gap <= self.start)


class LLMAnalysisResult(BaseModel):
    clips: list[ClipSuggestion]

    def validate_against_video(self, total_duration: float) -> "LLMAnalysisResult":
        valid = []
        for clip in self.clips:
            if clip.start >= total_duration:
                logger.warning(f"⚠️  Skip '{clip.title}': start={clip.start:.0f}s > durasi {total_duration:.0f}s")
                continue
            clamped = clip.model_copy(
                update={"end": min(clip.end, total_duration - 0.5)}
            ).clamp_duration()
            valid.append(clamped)
        return LLMAnalysisResult(clips=valid)

    def deduplicate(self, min_gap: float = 15.0) -> "LLMAnalysisResult":
        """Buang klip yang overlap, pertahankan yang score-nya lebih tinggi."""
        sorted_clips = sorted(self.clips, key=lambda c: c.score, reverse=True)
        kept = []
        for candidate in sorted_clips:
            if not any(candidate.overlaps(k, min_gap) for k in kept):
                kept.append(candidate)
        # Kembalikan dalam urutan kronologis
        kept.sort(key=lambda c: c.start)
        return LLMAnalysisResult(clips=kept)

    def top_n(self, n: int) -> "LLMAnalysisResult":
        """Ambil N klip terbaik berdasarkan score."""
        sorted_clips = sorted(self.clips, key=lambda c: c.score, reverse=True)
        top = sorted(sorted_clips[:n], key=lambda c: c.start)
        return LLMAnalysisResult(clips=top)


# ══════════════════════════════════════════════════════════════════════════════
# TRANSCRIPT COMPRESSOR
# ══════════════════════════════════════════════════════════════════════════════

def compress_transcript(
    segments: list[TranscriptSegment],
    merge_gap: float = 1.5,       # Gabung segmen jika jeda < N detik
    max_line_words: int = 25,     # Maks kata per baris output
) -> str:
    """
    Kompres transkrip untuk menghemat token sebelum dikirim ke LLM.

    Strategi:
    1. Gabungkan segmen yang sangat berdekatan (jeda < merge_gap detik)
    2. Format compact: [waktu] teks (bukan satu baris per kata)
    3. Buang karakter noise: HTML entities, tanda baca berulang

    Hasil: token lebih sedikit, informasi tetap utuh, timestamp akurat.
    """
    if not segments:
        return ""

    # ── Step 1: Merge segmen berdekatan ───────────────────────────────────
    merged: list[tuple[float, float, str]] = []  # (start, end, text)
    cur_start = segments[0].start
    cur_end   = segments[0].end
    cur_text  = segments[0].text

    for seg in segments[1:]:
        gap = seg.start - cur_end
        if gap <= merge_gap:
            cur_text += " " + seg.text
            cur_end   = seg.end
        else:
            merged.append((cur_start, cur_end, cur_text))
            cur_start = seg.start
            cur_end   = seg.end
            cur_text  = seg.text

    merged.append((cur_start, cur_end, cur_text))

    # ── Step 2: Clean & format ─────────────────────────────────────────────
    lines = []
    for start, end, text in merged:
        # Bersihkan noise
        text = re.sub(r"&amp;|&lt;|&gt;|&quot;", " ", text)  # HTML entities
        text = re.sub(r"\[.*?\]|\(.*?\)",               " ", text)  # [music] (laughter)
        text = re.sub(r"[.]{2,}",                       "…", text)  # ... → …
        text = re.sub(r"\s+",                           " ", text).strip()

        if not text or len(text) < 3:
            continue

        # Format: [start_detik] teks
        lines.append(f"[{start:.0f}] {text}")

    return "\n".join(lines)


def estimate_tokens(text: str) -> int:
    """Estimasi kasar jumlah token (1 token ≈ 4 karakter untuk teks campuran)."""
    return len(text) // 4


# ══════════════════════════════════════════════════════════════════════════════
# CHUNKING STRATEGY
# ══════════════════════════════════════════════════════════════════════════════

def chunk_transcript(
    transcript: Transcript,
    chunk_minutes: float = 10.0,   # Ukuran chunk dalam menit
    overlap_seconds: float = 60.0, # Overlap antar chunk agar klip di batas tidak terlewat
) -> list[tuple[float, float, list[TranscriptSegment]]]:
    """
    Bagi transkrip menjadi beberapa chunk untuk dianalisis secara terpisah.

    Args:
        transcript:      Objek Transcript.
        chunk_minutes:   Durasi tiap chunk (menit).
        overlap_seconds: Detik overlap di batas antar chunk.

    Returns:
        List of (chunk_start_sec, chunk_end_sec, segments_in_chunk)
    """
    total_dur    = transcript.duration_total
    chunk_sec    = chunk_minutes * 60.0
    chunks       = []

    chunk_start = 0.0
    while chunk_start < total_dur:
        chunk_end = min(chunk_start + chunk_sec, total_dur)

        # Ambil segmen dalam rentang ini (dengan overlap di kedua sisi)
        effective_start = max(0.0, chunk_start - overlap_seconds / 2)
        effective_end   = min(total_dur, chunk_end + overlap_seconds / 2)

        segs = [
            s for s in transcript.segments
            if s.start >= effective_start and s.start < effective_end
        ]

        if segs:
            chunks.append((chunk_start, chunk_end, segs))

        chunk_start += chunk_sec

    logger.info(
        f"📦 Transcript dibagi menjadi {len(chunks)} chunk "
        f"@ {chunk_minutes:.0f} menit/chunk "
        f"(total durasi: {total_dur/60:.1f} menit)"
    )
    return chunks


def clips_per_chunk(total_minutes: float, target_per_hour: int = 15) -> int:
    """
    Hitung target klip per chunk berdasarkan durasi total.
    Default: 15 klip per jam = 1 klip per 4 menit.
    """
    chunk_minutes = 10.0
    clips = max(2, round((chunk_minutes / 60.0) * target_per_hour))
    return clips


# ══════════════════════════════════════════════════════════════════════════════
# PROMPTS
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """Kamu adalah video editor dan content strategist berpengalaman untuk platform TikTok, YouTube Shorts, dan Instagram Reels.

Tugasmu: analisis segmen transkrip dan temukan SEMUA momen yang layak dijadikan klip pendek viral.

KRITERIA KLIP YANG BAGUS (score tinggi):
- Fakta mengejutkan atau kontra-intuitif ("ternyata...", "penelitian membuktikan...")
- Momen emosional: lucu, mengharukan, marah, excited
- Insight berharga yang bisa berdiri sendiri tanpa konteks panjang
- Cerita mini dengan arc jelas (setup → punchline, masalah → solusi)
- Pernyataan kontroversial atau opini kuat
- Tips/how-to yang actionable dan spesifik
- Momen "aha!" atau epiphany

SCORING (field "score", 0.0 - 1.0):
- 0.9-1.0: Sangat viral, insight/momen luar biasa
- 0.7-0.8: Bagus, menarik untuk mayoritas penonton
- 0.5-0.6: Cukup baik, niche audience
- < 0.5  : Kurang menarik, jangan masukkan

FORMAT OUTPUT — JSON VALID, TIDAK ADA TEKS LAIN:
{
  "clips": [
    {
      "title": "Judul menarik max 60 karakter",
      "reason": "Kenapa momen ini viral/menarik",
      "start": 123.0,
      "end": 178.0,
      "hook": "Kalimat pembuka untuk caption sosmed",
      "score": 0.85
    }
  ]
}

ATURAN WAJIB:
- Timestamp start/end dalam DETIK
- Durasi tiap klip: 25-90 detik
- Klip tidak boleh overlap satu sama lain
- Hanya masukkan klip dengan score >= 0.5
- Jangan skip bagian apapun yang berpotensi — lebih banyak lebih baik
- Timestamp HARUS ada di dalam transkrip yang diberikan"""


def build_chunk_prompt(
    segments:      list[TranscriptSegment],
    chunk_start:   float,
    chunk_end:     float,
    total_duration: float,
    target_clips:  int,
    chunk_index:   int,
    total_chunks:  int,
) -> str:
    compressed = compress_transcript(segments)
    dur_min    = (chunk_end - chunk_start) / 60

    return (
        f"Ini adalah BAGIAN {chunk_index}/{total_chunks} dari video "
        f"(menit {chunk_start/60:.1f} - {chunk_end/60:.1f}, durasi {dur_min:.1f} menit).\n"
        f"Durasi total video: {total_duration/60:.1f} menit.\n\n"
        f"Temukan {target_clips}-{target_clips + 2} klip terbaik dari segmen ini.\n"
        f"Jangan ragu menambahkan lebih banyak jika ada banyak momen bagus.\n\n"
        f"TRANSKRIP SEGMEN:\n"
        f"{compressed}\n\n"
        f"Ingat: timestamp dalam DETIK sesuai angka di awal setiap baris [detik]."
    )


def build_single_prompt(transcript: Transcript, target_clips: int) -> str:
    """Prompt untuk video pendek yang muat dalam satu context window."""
    compressed = compress_transcript(transcript.segments)
    dur_min    = transcript.duration_total / 60

    return (
        f"Video berdurasi {dur_min:.1f} menit.\n"
        f"Temukan {target_clips}-{target_clips + 3} klip terbaik.\n"
        f"Prioritaskan KUANTITAS — lebih banyak lebih baik asalkan score >= 0.5.\n\n"
        f"TRANSKRIP:\n"
        f"{compressed}\n\n"
        f"Timestamp dalam DETIK sesuai angka [detik] di awal setiap baris."
    )


# ══════════════════════════════════════════════════════════════════════════════
# BACKEND PROTOCOL
# ══════════════════════════════════════════════════════════════════════════════

class LLMBackend(Protocol):
    def generate(self, system: str, user: str, temperature: float) -> str: ...
    def health_check(self) -> bool: ...


# ══════════════════════════════════════════════════════════════════════════════
# BACKEND 1: llama-cpp-python (IN-PROCESS)
# ══════════════════════════════════════════════════════════════════════════════

class LlamaCppBackend:
    def __init__(self):
        self._llm    = None
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return

        try:
            from llama_cpp import Llama
        except ImportError:
            raise RuntimeError(
                "❌ llama-cpp-python tidak terinstall!\n"
                "   CPU only : pip install llama-cpp-python\n"
                "   CUDA GPU : CMAKE_ARGS=\"-DGGML_CUDA=on\" pip install llama-cpp-python --force-reinstall\n"
                "   Metal GPU: CMAKE_ARGS=\"-DGGML_METAL=on\" pip install llama-cpp-python --force-reinstall"
            )

        n_threads = config.LLAMA_N_THREADS or None

        common_kwargs = dict(
            n_ctx        = config.LLAMA_N_CTX,
            n_gpu_layers = config.LLAMA_N_GPU_LAYERS,
            n_threads    = n_threads,
            n_batch      = 512,
            verbose      = config.LLAMA_VERBOSE,
            chat_format  = "chatml",
        )

        mode = config.LLAMA_LOAD_MODE.strip().lower()

        if mode == "hf":
            logger.info(
                f"📦 Loading dari HuggingFace: {config.LLAMA_HF_REPO_ID}\n"
                f"   file     : {config.LLAMA_HF_FILENAME}\n"
                f"   ctx      : {config.LLAMA_N_CTX:,} tokens\n"
                f"   gpu_layers: {config.LLAMA_N_GPU_LAYERS}"
            )
            self._llm = Llama.from_pretrained(
                repo_id  = config.LLAMA_HF_REPO_ID,
                filename = config.LLAMA_HF_FILENAME,
                **common_kwargs,
            )
            logger.success(f"✅ Model loaded: {config.LLAMA_HF_FILENAME}")
        else:
            model_path = Path(config.LLAMA_MODEL_PATH)
            if not model_path.exists():
                raise FileNotFoundError(
                    f"❌ File model tidak ditemukan: {model_path}\n"
                    "Set LLAMA_LOAD_MODE=hf untuk auto-download dari HuggingFace,\n"
                    "atau set LLAMA_MODEL_PATH ke path file .gguf yang ada."
                )
            logger.info(
                f"📦 Loading model lokal: {model_path.name}\n"
                f"   ctx: {config.LLAMA_N_CTX:,} tokens | gpu: {config.LLAMA_N_GPU_LAYERS}"
            )
            self._llm = Llama(model_path=str(model_path), **common_kwargs)
            logger.success(f"✅ Model loaded: {model_path.name}")

        self._loaded = True

    def health_check(self) -> bool:
        try:
            from llama_cpp import Llama  # noqa
        except ImportError:
            return False
        mode = config.LLAMA_LOAD_MODE.strip().lower()
        if mode == "hf":
            return bool(config.LLAMA_HF_REPO_ID and config.LLAMA_HF_FILENAME)
        return Path(config.LLAMA_MODEL_PATH).exists()

    def generate(self, system: str, user: str, temperature: float = 0.3) -> str:
        self._load()
        response = self._llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=temperature,
            max_tokens=4096,   # Lebih besar agar bisa output banyak klip
            stop=["</s>", "<|im_end|>"],
        )
        content = response["choices"][0]["message"]["content"] or ""
        tokens  = response["usage"]["completion_tokens"]
        logger.debug(f"   llama.cpp: {len(content)} chars, {tokens} completion tokens")
        return content


# ══════════════════════════════════════════════════════════════════════════════
# BACKEND 2: llama.cpp server
# ══════════════════════════════════════════════════════════════════════════════

class LlamaCppServerBackend:
    def __init__(self):
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
        return self._client

    def health_check(self) -> bool:
        import httpx
        try:
            url = config.LLM_BASE_URL.rstrip("/").replace("/v1", "") + "/health"
            r   = httpx.get(url, timeout=3.0)
            return r.status_code in (200, 404)
        except Exception:
            try:
                r2 = httpx.get(config.LLM_BASE_URL.rstrip("/") + "/models", timeout=3.0)
                return r2.status_code == 200
            except Exception:
                return False

    def generate(self, system: str, user: str, temperature: float = 0.3) -> str:
        client = self._get_client()
        response = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=temperature,
            max_tokens=4096,
        )
        return response.choices[0].message.content or ""


# ══════════════════════════════════════════════════════════════════════════════
# BACKEND 3: OpenAI-compatible (Ollama / OpenAI / DashScope)
# ══════════════════════════════════════════════════════════════════════════════

class OpenAICompatBackend:
    def health_check(self) -> bool:
        import httpx
        try:
            r = httpx.get(config.LLM_BASE_URL.rstrip("/") + "/models", timeout=3.0)
            return r.status_code == 200
        except Exception:
            return False

    def generate(self, system: str, user: str, temperature: float = 0.3) -> str:
        from openai import OpenAI
        client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
        response = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=temperature,
            max_tokens=4096,
        )
        return response.choices[0].message.content or ""


# ══════════════════════════════════════════════════════════════════════════════
# BACKEND FACTORY
# ══════════════════════════════════════════════════════════════════════════════

_backend_instance: Optional[object] = None


def _get_backend():
    global _backend_instance
    if _backend_instance is not None:
        return _backend_instance

    provider = config.LLM_PROVIDER.lower().strip()
    provider_map = {
        "llamacpp":        LlamaCppBackend,
        "llama_cpp":       LlamaCppBackend,
        "llama-cpp":       LlamaCppBackend,
        "llamacpp_server": LlamaCppServerBackend,
        "llama_server":    LlamaCppServerBackend,
        "ollama":          OpenAICompatBackend,
        "openai":          OpenAICompatBackend,
        "dashscope":       OpenAICompatBackend,
    }

    BackendClass = provider_map.get(provider)

    if BackendClass and _try_health_check(BackendClass):
        _backend_instance = BackendClass()
        logger.info(f"✅ LLM Backend: {BackendClass.__name__} [{provider}]")
        return _backend_instance

    # Auto-detect
    logger.info("🔍 Auto-detecting LLM backend...")
    for Cls, label in [
        (LlamaCppBackend,       "llama-cpp-python (in-process)"),
        (LlamaCppServerBackend, f"llama.cpp server ({config.LLM_BASE_URL})"),
        (OpenAICompatBackend,   f"OpenAI-compat ({config.LLM_BASE_URL})"),
    ]:
        if _try_health_check(Cls):
            logger.info(f"   ✅ Menggunakan: {label}")
            _backend_instance = Cls()
            return _backend_instance

    raise RuntimeError(
        "❌ Tidak ada LLM backend yang tersedia!\n\n"
        "Opsi:\n"
        "  [A] pip install llama-cpp-python  +  set LLAMA_LOAD_MODE=hf\n"
        "  [B] Jalankan llama-server: ./llama-server -m model.gguf --port 8080\n"
        "  [C] Jalankan Ollama: ollama serve"
    )


def _try_health_check(BackendClass) -> bool:
    try:
        return BackendClass().health_check()
    except Exception:
        return False


def reset_backend() -> None:
    global _backend_instance
    _backend_instance = None
    logger.debug("🔄 LLM backend di-reset")


# ══════════════════════════════════════════════════════════════════════════════
# JSON HELPER
# ══════════════════════════════════════════════════════════════════════════════

def _extract_json(text: str) -> str:
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    text = re.sub(r"```\s*$",         "", text).strip()

    start = text.find("{")
    if start == -1:
        return text

    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start: i + 1]

    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


def _parse_llm_response(raw: str, total_duration: float) -> list[ClipSuggestion]:
    """Parse JSON dari LLM response, return list ClipSuggestion yang valid."""
    json_str = _extract_json(raw)
    data     = json.loads(json_str)
    result   = LLMAnalysisResult(**data)
    result   = result.validate_against_video(total_duration)
    return result.clips


# ══════════════════════════════════════════════════════════════════════════════
# MAIN: SINGLE-PASS (video pendek, muat 1 context window)
# ══════════════════════════════════════════════════════════════════════════════

def _analyze_single(
    transcript:   Transcript,
    target_clips: int,
    temperature:  float,
    max_retries:  int,
) -> list[ClipSuggestion]:
    """Analisis dalam satu LLM call (untuk video < ~20 menit)."""
    backend      = _get_backend()
    backend_name = type(backend).__name__
    user_prompt  = build_single_prompt(transcript, target_clips)

    logger.info(f"   Mode: SINGLE PASS | Target: {target_clips} klip")

    last_error = None
    for attempt in range(1, max_retries + 2):
        try:
            raw   = backend.generate(SYSTEM_PROMPT, user_prompt, temperature)
            clips = _parse_llm_response(raw, transcript.duration_total)
            return clips
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            last_error = e
            logger.warning(f"   ⚠️ Parse error attempt {attempt}: {e}")
            if attempt <= max_retries:
                user_prompt += "\n\nPERINGATAN: Balas HANYA JSON murni, tanpa teks lain."
        except Exception as e:
            raise RuntimeError(f"❌ Backend error [{backend_name}]: {e}") from e

    raise RuntimeError(f"❌ Gagal parse JSON setelah {max_retries + 1} percobaan: {last_error}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN: CHUNKED PASS (video panjang, dibagi per chunk)
# ══════════════════════════════════════════════════════════════════════════════

def _analyze_chunk(
    chunk_idx:      int,
    total_chunks:   int,
    chunk_start:    float,
    chunk_end:      float,
    segments:       list[TranscriptSegment],
    total_duration: float,
    target_clips:   int,
    temperature:    float,
    max_retries:    int,
) -> list[ClipSuggestion]:
    """Analisis satu chunk, return list ClipSuggestion."""
    backend      = _get_backend()
    backend_name = type(backend).__name__

    user_prompt = build_chunk_prompt(
        segments, chunk_start, chunk_end,
        total_duration, target_clips,
        chunk_idx, total_chunks,
    )

    estimated_tokens = estimate_tokens(user_prompt)
    logger.info(
        f"   Chunk {chunk_idx}/{total_chunks}: "
        f"{chunk_start/60:.1f}-{chunk_end/60:.1f} menit | "
        f"~{estimated_tokens:,} tokens | "
        f"target {target_clips} klip"
    )

    last_error = None
    for attempt in range(1, max_retries + 2):
        try:
            raw   = backend.generate(SYSTEM_PROMPT, user_prompt, temperature)
            clips = _parse_llm_response(raw, total_duration)
            logger.info(f"      → {len(clips)} klip ditemukan di chunk ini")
            return clips
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            last_error = e
            logger.warning(f"   ⚠️ Chunk {chunk_idx} parse error attempt {attempt}: {e}")
            if attempt <= max_retries:
                user_prompt += "\n\nPERINGATAN: Balas HANYA JSON murni, tanpa teks lain."
        except Exception as e:
            logger.error(f"   ❌ Chunk {chunk_idx} backend error: {e}")
            return []  # Jangan crash semua, skip chunk ini

    logger.error(f"   ❌ Chunk {chunk_idx} gagal setelah {max_retries + 1} attempt: {last_error}")
    return []


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def analyze_transcript(
    transcript:          Transcript,
    max_retries:         int   = 2,
    temperature:         float = 0.35,
    # Chunking config
    chunk_minutes:       float = 10.0,   # Ukuran tiap chunk (menit)
    overlap_seconds:     float = 60.0,   # Overlap antar chunk
    # Target klip
    clips_per_hour:      int   = 15,     # Target klip per jam video
    min_clips:           int   = 5,      # Minimum klip output
    max_clips:           int   = 50,     # Batas atas klip output
    # Context window management
    tokens_per_chunk:    int   = 6000,   # Estimasi max token per chunk ke LLM
    force_chunk:         bool  = False,  # Paksa chunking meskipun video pendek
) -> LLMAnalysisResult:
    """
    Analisis transkrip dan kembalikan daftar klip.

    Strategi otomatis:
    - Video < ~20 menit OR transkrip fit dalam 1 context → single pass
    - Video >= ~20 menit OR transkrip terlalu panjang → chunked pass

    Args:
        transcript:      Objek Transcript.
        max_retries:     Retry per LLM call jika JSON gagal.
        temperature:     Kreativitas LLM (0.3 = cukup kreatif tapi konsisten).
        chunk_minutes:   Durasi tiap chunk untuk video panjang (menit).
        overlap_seconds: Overlap antar chunk agar klip di batas tidak terlewat.
        clips_per_hour:  Target jumlah klip per jam durasi video.
        min_clips:       Minimum klip yang dikembalikan.
        max_clips:       Batas atas klip output.
        tokens_per_chunk: Estimasi token budget per chunk.
        force_chunk:     Paksa mode chunked meski video pendek.

    Returns:
        LLMAnalysisResult dengan clips sudah di-deduplicate dan di-sort by time.
    """
    total_sec = transcript.duration_total
    total_min = total_sec / 60.0

    # Hitung target klip proporsional dengan durasi
    target_total = max(min_clips, min(max_clips, round((total_min / 60.0) * clips_per_hour)))

    # Estimasi token transkrip setelah kompresi
    compressed_full  = compress_transcript(transcript.segments)
    estimated_tokens = estimate_tokens(compressed_full)

    logger.info(
        f"🎬 Analisis transkrip:\n"
        f"   Durasi    : {total_min:.1f} menit\n"
        f"   Segmen    : {len(transcript.segments)}\n"
        f"   Token est.: ~{estimated_tokens:,} (setelah kompresi)\n"
        f"   Target    : {target_total} klip ({clips_per_hour}/jam)\n"
        f"   CTX window: {config.LLAMA_N_CTX:,} tokens"
    )

    # ── Pilih strategi ────────────────────────────────────────────────────
    use_chunking = (
        force_chunk
        or estimated_tokens > tokens_per_chunk
        or total_min > 20.0
    )

    all_clips: list[ClipSuggestion] = []

    if not use_chunking:
        # ── SINGLE PASS ───────────────────────────────────────────────────
        logger.info("📋 Strategi: SINGLE PASS (video pendek / token cukup)")
        all_clips = _analyze_single(
            transcript, target_total, temperature, max_retries
        )

    else:
        # ── CHUNKED PASS ──────────────────────────────────────────────────
        logger.info(f"📋 Strategi: CHUNKED PASS (video {total_min:.0f} menit)")

        chunks = chunk_transcript(transcript, chunk_minutes, overlap_seconds)
        target_per_chunk = clips_per_chunk(total_min, clips_per_hour)

        for i, (c_start, c_end, c_segs) in enumerate(chunks, 1):
            chunk_clips = _analyze_chunk(
                chunk_idx      = i,
                total_chunks   = len(chunks),
                chunk_start    = c_start,
                chunk_end      = c_end,
                segments       = c_segs,
                total_duration = total_sec,
                target_clips   = target_per_chunk,
                temperature    = temperature,
                max_retries    = max_retries,
            )
            all_clips.extend(chunk_clips)

    if not all_clips:
        raise RuntimeError(
            "❌ LLM tidak menghasilkan klip apapun.\n"
            "Kemungkinan transkrip terlalu pendek, model overloaded, "
            "atau context window tidak cukup.\n"
            f"Context window saat ini: {config.LLAMA_N_CTX:,} tokens.\n"
            "Coba tingkatkan LLAMA_N_CTX di .env atau config."
        )

    # ── Post-processing ───────────────────────────────────────────────────
    merged = LLMAnalysisResult(clips=all_clips)
    merged = merged.deduplicate(min_gap=15.0)    # Buang yang overlap
    merged = merged.validate_against_video(total_sec)

    # Batas atas output
    if len(merged.clips) > max_clips:
        merged = merged.top_n(max_clips)

    logger.success(
        f"✅ Selesai! {len(merged.clips)} klip unik ditemukan "
        f"dari video {total_min:.0f} menit"
    )
    for i, clip in enumerate(merged.clips, 1):
        logger.info(
            f"   [{i:02d}] {clip.title[:45]:<45} "
            f"{clip.start/60:.1f}m-{clip.end/60:.1f}m "
            f"({clip.duration:.0f}s) score={clip.score:.2f}"
        )

    return merged


# ══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def get_backend_info() -> dict:
    provider = config.LLM_PROVIDER
    info: dict = {"provider": provider, "backend": None, "model": None, "ready": False}

    if provider in ("llamacpp", "llama_cpp", "llama-cpp"):
        mode = config.LLAMA_LOAD_MODE.strip().lower()
        info["backend"] = "llama-cpp-python (in-process)"
        info["ctx"]     = config.LLAMA_N_CTX
        info["gpu"]     = config.LLAMA_N_GPU_LAYERS

        if mode == "hf":
            info["load_mode"] = "huggingface (from_pretrained)"
            info["model"]     = config.LLAMA_HF_FILENAME
            info["repo_id"]   = config.LLAMA_HF_REPO_ID
            info["ready"]     = bool(config.LLAMA_HF_REPO_ID and config.LLAMA_HF_FILENAME)
        else:
            info["load_mode"] = "local file"
            info["model"]     = Path(config.LLAMA_MODEL_PATH).name
            info["path"]      = config.LLAMA_MODEL_PATH
            info["ready"]     = Path(config.LLAMA_MODEL_PATH).exists()

    elif "server" in provider:
        info["backend"] = "llama.cpp server"
        info["model"]   = config.LLM_MODEL
        info["url"]     = config.LLM_BASE_URL
    else:
        info["backend"] = "OpenAI-compatible"
        info["model"]   = config.LLM_MODEL
        info["url"]     = config.LLM_BASE_URL

    return info


def print_clips_table(result: LLMAnalysisResult) -> None:
    from rich.console import Console
    from rich.table   import Table

    console = Console()
    table   = Table(title=f"🎬 {len(result.clips)} Klip Terbaik", show_lines=True)
    table.add_column("#",      style="dim",       width=4,  justify="center")
    table.add_column("Judul",  style="bold cyan",           min_width=28)
    table.add_column("Start",  style="green",     width=8,  justify="right")
    table.add_column("End",    style="red",        width=8,  justify="right")
    table.add_column("Dur",    style="yellow",    width=6,  justify="right")
    table.add_column("Score",  style="magenta",   width=6,  justify="center")
    table.add_column("Alasan", style="white",               min_width=30)

    for i, clip in enumerate(result.clips, 1):
        table.add_row(
            str(i),
            clip.title[:45],
            f"{clip.start/60:.1f}m",
            f"{clip.end/60:.1f}m",
            f"{clip.duration:.0f}s",
            f"{clip.score:.2f}",
            clip.reason[:60],
        )

    console.print(table)
    info = get_backend_info()
    console.print(f"[dim]Backend: {info['backend']} | Model: {info['model']} | CTX: {info.get('ctx','?'):,}[/dim]")