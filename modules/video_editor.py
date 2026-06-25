"""
modules/video_editor.py
───────────────────────
Potong video berdasarkan timestamp dan tambahkan subtitle hardcoded
menggunakan ffmpeg (via subprocess langsung untuk kontrol maksimal).
"""

from __future__ import annotations
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Callable

from loguru import logger

import config
from modules.transcript import Transcript, TranscriptSegment
from modules.llm_analyzer import ClipSuggestion


# ─── Subtitle Helpers ─────────────────────────────────────────────────────────

def _sanitize_text(text: str) -> str:
    """Bersihkan teks untuk digunakan di ffmpeg drawtext filter."""
    # Escape karakter spesial ffmpeg
    text = text.replace("\\", "\\\\")
    text = text.replace("'",  "\u2019")   # ganti apostrophe dengan smart quote
    text = text.replace(":",  "\\:")
    text = text.replace("%",  "\\%")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _wrap_text(text: str, max_chars: int = 40) -> str:
    """Bungkus teks panjang ke beberapa baris (untuk subtitle)."""
    words = text.split()
    lines = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 <= max_chars:
            current = f"{current} {word}".strip()
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return "\n".join(lines)


def _seconds_to_srt_time(seconds: float) -> str:
    """Konversi detik ke format SRT: HH:MM:SS,mmm"""
    hours   = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs    = int(seconds % 60)
    millis  = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _create_srt_file(
    segments: list[TranscriptSegment],
    clip_start: float,
    output_path: Path,
) -> Path:
    """
    Buat file SRT dari segmen transkrip untuk satu klip.

    Args:
        segments:    Segmen transkrip dalam rentang waktu klip.
        clip_start:  Waktu mulai klip (untuk offset timestamp).
        output_path: Path untuk menyimpan file .srt.

    Returns:
        Path ke file .srt yang dibuat.
    """
    srt_lines = []
    idx = 1

    for seg in segments:
        # Offset timestamp relatif terhadap awal klip
        rel_start = max(0.0, seg.start - clip_start)
        rel_end   = max(rel_start + 0.5, seg.end - clip_start)

        text = _wrap_text(seg.text, max_chars=42)
        if not text:
            continue

        srt_lines.append(str(idx))
        srt_lines.append(
            f"{_seconds_to_srt_time(rel_start)} --> {_seconds_to_srt_time(rel_end)}"
        )
        srt_lines.append(text)
        srt_lines.append("")  # baris kosong pemisah
        idx += 1

    if not srt_lines:
        # Fallback: satu subtitle "tanpa transkrip" agar proses tidak gagal
        srt_lines = ["1", "00:00:00,000 --> 00:00:02,000", "[no transcript]", ""]

    srt_content = "\n".join(srt_lines)
    output_path.write_text(srt_content, encoding="utf-8")
    logger.debug(f"   SRT dibuat: {output_path} ({idx - 1} entri)")
    return output_path


# ─── Core Video Processing ────────────────────────────────────────────────────

def cut_and_subtitle_clip(
    source_video: Path,
    clip: ClipSuggestion,
    transcript: Transcript,
    output_path: Path,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Path:
    """
    Potong satu segmen video dan tambahkan subtitle.

    Args:
        source_video:      Path video sumber (sudah didownload).
        clip:              Info klip (title, start, end) dari LLM.
        transcript:        Transkrip penuh video.
        output_path:       Path file output klip.
        progress_callback: Opsional, callback untuk update progress UI.

    Returns:
        Path ke file klip yang sudah jadi.

    Raises:
        RuntimeError: Jika proses ffmpeg gagal.
    """
    duration = clip.end - clip.start

    logger.info(
        f"✂️  Memotong klip: '{clip.title}' "
        f"({clip.start:.1f}s → {clip.end:.1f}s, {duration:.0f}s)"
    )
    if progress_callback:
        progress_callback(f"Memotong: {clip.title}")

    # ── Ambil segmen transkrip untuk klip ini ─────────────────────────────
    segments = transcript.get_text_in_range(clip.start, clip.end)
    logger.debug(f"   {len(segments)} segmen transkrip ditemukan untuk klip ini")

    # ── Buat file SRT sementara ───────────────────────────────────────────
    with tempfile.NamedTemporaryFile(
        suffix=".srt", delete=False, dir=config.TEMP_DIR, mode="w", encoding="utf-8"
    ) as tmp_srt:
        srt_path = Path(tmp_srt.name)

    _create_srt_file(segments, clip.start, srt_path)

    # ── Escape path untuk ffmpeg ──────────────────────────────────────────
    # Windows path separator perlu di-escape; gunakan forward slash di semua OS
    srt_escaped = str(srt_path).replace("\\", "/").replace(":", "\\:")

    # ── Bangun ffmpeg command ─────────────────────────────────────────────
    subtitle_style = (
        "FontName=Arial,"
        f"FontSize={config.SUBTITLE_FONT_SIZE},"
        f"PrimaryColour=&H00FFFFFF,"       # Putih
        "OutlineColour=&H00000000,"        # Outline hitam
        "BackColour=&H80000000,"           # Background semi-transparan
        "Outline=2,"
        "Shadow=1,"
        "MarginV=30,"                      # Jarak dari bawah
        "Alignment=2"                      # Center-bottom
    )

    cmd = [
        "ffmpeg",
        "-y",                              # Overwrite tanpa konfirmasi
        "-ss", str(clip.start),            # Seek ke start (cepat, sebelum input)
        "-i", str(source_video),           # Input video
        "-t", str(duration),               # Durasi klip
        "-vf", f"subtitles='{srt_escaped}':force_style='{subtitle_style}'",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",                      # Quality: 18=tinggi, 28=rendah
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",         # Optimasi untuk streaming/web
        str(output_path),
    ]

    logger.debug(f"   ffmpeg command: {' '.join(cmd[:8])}...")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,  # 5 menit timeout
        )

        if result.returncode != 0:
            # Coba tanpa subtitle jika ada error pada subtitle filter
            if "subtitles" in result.stderr.lower() or "No such file" in result.stderr:
                logger.warning("⚠️ Subtitle filter error, coba tanpa subtitle...")
                return _cut_without_subtitle(source_video, clip, output_path, progress_callback)

            logger.error(f"   ffmpeg stderr:\n{result.stderr[-2000:]}")
            raise RuntimeError(
                f"❌ ffmpeg gagal (exit code {result.returncode}) untuk klip '{clip.title}'."
            )

    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"❌ Timeout (>5 menit) saat memproses klip '{clip.title}'. "
            "Coba video yang lebih pendek atau komputer lebih cepat."
        )
    finally:
        # Selalu hapus file SRT sementara
        try:
            srt_path.unlink(missing_ok=True)
        except Exception:
            pass

    if not output_path.exists() or output_path.stat().st_size < 1000:
        raise RuntimeError(
            f"❌ Output klip tidak valid atau kosong: {output_path}"
        )

    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.success(f"   ✅ Klip selesai: {output_path.name} ({size_mb:.1f} MB)")

    if progress_callback:
        progress_callback(f"✅ Klip selesai: {output_path.name}")

    return output_path


def _cut_without_subtitle(
    source_video: Path,
    clip: ClipSuggestion,
    output_path: Path,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Path:
    """Fallback: potong video tanpa menambahkan subtitle."""
    logger.warning(f"   ⚡ Fallback: potong tanpa subtitle untuk '{clip.title}'")

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(clip.start),
        "-i", str(source_video),
        "-t", str(clip.end - clip.start),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    if result.returncode != 0:
        raise RuntimeError(
            f"❌ ffmpeg (fallback) juga gagal untuk '{clip.title}'.\n"
            f"   stderr: {result.stderr[-1000:]}"
        )

    return output_path


# ─── Batch Processing ─────────────────────────────────────────────────────────

def process_all_clips(
    source_video: Path,
    clips: list[ClipSuggestion],
    transcript: Transcript,
    output_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> list[dict]:
    """
    Proses semua klip: potong + tambahkan subtitle.

    Args:
        source_video:      Path video sumber.
        clips:             Daftar klip dari analisis LLM.
        transcript:        Transkrip penuh.
        output_dir:        Folder output (default: config.OUTPUT_DIR).
        progress_callback: Callback(pesan, index_sekarang, total).

    Returns:
        List dict berisi info klip yang berhasil diproses:
        [{"title": ..., "path": ..., "duration": ..., "success": True/False}]
    """
    if output_dir is None:
        output_dir = config.OUTPUT_DIR

    results = []

    for i, clip in enumerate(clips, 1):
        # Buat nama file yang aman
        safe_title = re.sub(r"[^\w\-_\. ]", "_", clip.title)
        safe_title = safe_title[:50].strip()  # max 50 karakter
        output_filename = f"clip_{i:02d}_{safe_title}.mp4"
        output_path = output_dir / output_filename

        if progress_callback:
            progress_callback(f"Memproses klip {i}/{len(clips)}: {clip.title}", i, len(clips))

        try:
            cut_and_subtitle_clip(
                source_video=source_video,
                clip=clip,
                transcript=transcript,
                output_path=output_path,
                progress_callback=lambda msg: progress_callback(msg, i, len(clips)) if progress_callback else None,
            )
            results.append({
                "title":    clip.title,
                "path":     output_path,
                "duration": clip.duration,
                "start":    clip.start,
                "end":      clip.end,
                "reason":   clip.reason,
                "hook":     clip.hook,
                "success":  True,
            })

        except Exception as e:
            logger.error(f"❌ Gagal memproses klip '{clip.title}': {e}")
            results.append({
                "title":   clip.title,
                "path":    None,
                "error":   str(e),
                "success": False,
            })

    successful = sum(1 for r in results if r["success"])
    logger.info(f"📊 Selesai: {successful}/{len(clips)} klip berhasil diproses")
    return results
