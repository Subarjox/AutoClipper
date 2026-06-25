"""
modules/downloader.py
─────────────────────
Download video YouTube menggunakan yt-dlp.
Menyimpan file sementara di TEMP_DIR dan mengembalikan path file.
"""

from __future__ import annotations
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

from loguru import logger

import config


# ─── Helper ───────────────────────────────────────────────────────────────────

def _check_ytdlp() -> None:
    """Pastikan yt-dlp & ffmpeg tersedia di system PATH dengan parameter yang benar."""
    
    # ── 1. Cek yt-dlp (menggunakan --version) ────────────────────────────────
    try:
        subprocess.run(
            ["yt-dlp", "--version"],
            capture_output=True,
            check=True,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "❌ 'yt-dlp' tidak ditemukan di system PATH.\n"
            "   Instalasi: pip install yt-dlp  atau  https://github.com/yt-dlp/yt-dlp"
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"❌ Error saat memeriksa 'yt-dlp': {e}")

    # ── 2. Cek ffmpeg (menggunakan -version) ─────────────────────────────────
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            check=True,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "❌ 'ffmpeg' tidak ditemukan di system PATH.\n"
            "   Instalasi: https://ffmpeg.org/download.html (lalu tambahkan ke PATH)"
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"❌ Error saat memeriksa 'ffmpeg': {e}")


def _build_output_path(video_id: str) -> Path:
    """Buat path output di folder temp dengan ekstensi .mp4."""
    return config.TEMP_DIR / f"{video_id}.mp4"


# ─── Main Download Function ───────────────────────────────────────────────────

def download_video(
    url: str,
    video_id: str,
    progress_callback: Optional[Callable[[str], None]] = None,
    force_redownload: bool = False,
) -> Path:
    """
    Download video YouTube ke folder temp.

    Args:
        url:               URL video YouTube.
        video_id:          ID video (digunakan sebagai nama file).
        progress_callback: Fungsi opsional dipanggil dengan pesan progress.
        force_redownload:  Jika True, download ulang meskipun file sudah ada.

    Returns:
        Path ke file video yang sudah didownload (.mp4).

    Raises:
        RuntimeError: Jika download gagal.
    """
    _check_ytdlp()
    output_path = _build_output_path(video_id)

    # ── Cache: skip download jika sudah ada ──────────────────────────────
    if output_path.exists() and not force_redownload:
        size_mb = output_path.stat().st_size / (1024 * 1024)
        logger.info(f"📦 Video sudah ada di cache: {output_path} ({size_mb:.1f} MB)")
        if progress_callback:
            progress_callback(f"Video sudah ada di cache ({size_mb:.1f} MB)")
        return output_path

    logger.info(f"⬇️  Mulai download: {url}")
    if progress_callback:
        progress_callback("Memulai download video...")

    # ── Bangun argumen yt-dlp ─────────────────────────────────────────────
    # Template output: TEMP_DIR/VIDEO_ID.%(ext)s → lalu rename ke .mp4
    output_template = str(config.TEMP_DIR / f"{video_id}.%(ext)s")

    cmd = [
        "yt-dlp",
        "--format",         config.VIDEO_QUALITY,
        "--merge-output-format", "mp4",
        "--output",         output_template,
        "--no-playlist",                      # Hanya video ini, bukan seluruh playlist
        "--no-warnings",
        "--progress",
        "--newline",                          # Satu baris per update progress
        url,
    ]

    logger.debug(f"   Command: {' '.join(cmd)}")

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        # Stream output untuk progress reporting
        for line in process.stdout:
            line = line.strip()
            if not line:
                continue

            logger.debug(f"   yt-dlp: {line}")

            # Parse persentase download
            if "[download]" in line and "%" in line:
                if progress_callback:
                    progress_callback(line.replace("[download]", "").strip())
            elif "[Merger]" in line or "[ffmpeg]" in line:
                if progress_callback:
                    progress_callback("Memproses & menggabungkan audio/video...")

        return_code = process.wait()

        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, cmd)

    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"❌ yt-dlp gagal (exit code {e.returncode}).\n"
            f"   Kemungkinan penyebab:\n"
            f"   - Video private atau sudah dihapus\n"
            f"   - Koneksi internet bermasalah\n"
            f"   - Format video tidak tersedia\n"
            f"   Coba jalankan manual: yt-dlp '{url}'"
        )
    except FileNotFoundError:
        raise RuntimeError(
            "❌ yt-dlp tidak ditemukan. Jalankan: pip install yt-dlp"
        )

    # ── Verifikasi file hasil download ────────────────────────────────────
    if not output_path.exists():
        # Cari file dengan ekstensi apapun jika .mp4 tidak ada
        candidates = list(config.TEMP_DIR.glob(f"{video_id}.*"))
        if candidates:
            output_path = candidates[0]
            logger.warning(f"   ⚠️ File tersimpan sebagai: {output_path.name}")
        else:
            raise RuntimeError(
                f"❌ Download selesai tapi file tidak ditemukan di: {config.TEMP_DIR}\n"
                "   Cek apakah ffmpeg terinstal untuk proses merge."
            )

    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.success(f"✅ Download selesai: {output_path.name} ({size_mb:.1f} MB)")

    if progress_callback:
        progress_callback(f"✅ Download selesai ({size_mb:.1f} MB)")

    return output_path


def cleanup_temp(video_id: str) -> None:
    """Hapus file video sementara dari folder temp."""
    for f in config.TEMP_DIR.glob(f"{video_id}.*"):
        try:
            f.unlink()
            logger.debug(f"🗑️  Dihapus: {f}")
        except OSError as e:
            logger.warning(f"⚠️ Gagal hapus {f}: {e}")
