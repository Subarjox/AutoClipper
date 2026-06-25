"""
cli.py — AutoClipper Command Line Interface
───────────────────────────────────────────
Jalankan: python cli.py <youtube_url> [--lang id] [--keep-temp]
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.rule import Rule
from rich.text import Text

# ── Setup logger ──────────────────────────────────────────────────────────────
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    level="INFO",
    colorize=True,
)
logger.add("autoclipper.log", rotation="10 MB", level="DEBUG", encoding="utf-8")

# ── Imports (setelah logger setup) ────────────────────────────────────────────
import config
from modules.transcript  import get_transcript, print_transcript_preview
from modules.llm_analyzer import analyze_transcript, print_clips_table
from modules.downloader   import download_video, cleanup_temp
from modules.video_editor import process_all_clips

console = Console()


# ─── Banner ───────────────────────────────────────────────────────────────────

BANNER = """
[bold cyan]
 █████╗ ██╗   ██╗████████╗ ██████╗  ██████╗██╗     ██╗██████╗ ██████╗ ███████╗██████╗
██╔══██╗██║   ██║╚══██╔══╝██╔═══██╗██╔════╝██║     ██║██╔══██╗██╔══██╗██╔════╝██╔══██╗
███████║██║   ██║   ██║   ██║   ██║██║     ██║     ██║██████╔╝██████╔╝█████╗  ██████╔╝
██╔══██║██║   ██║   ██║   ██║   ██║██║     ██║     ██║██╔═══╝ ██╔═══╝ ██╔══╝  ██╔══██╗
██║  ██║╚██████╔╝   ██║   ╚██████╔╝╚██████╗███████╗██║██║     ██║     ███████╗██║  ██║
╚═╝  ╚═╝ ╚═════╝    ╚═╝    ╚═════╝  ╚═════╝╚══════╝╚═╝╚═╝     ╚═╝     ╚══════╝╚═╝  ╚═╝
[/bold cyan]
[dim]YouTube → Shorts/Reels/TikTok Otomatis dengan AI[/dim]
"""


def print_result_summary(results: list[dict]) -> None:
    """Tampilkan ringkasan hasil akhir."""
    console.print(Rule("[bold green]📊 HASIL AKHIR"))
    success_count = sum(1 for r in results if r["success"])

    for i, r in enumerate(results, 1):
        if r["success"]:
            console.print(
                f"  [green]✅ [{i}] {r['title']}[/green]\n"
                f"     📁 {r['path']}\n"
                f"     ⏱️  {r['duration']:.0f}s  |  🎯 {r['reason'][:80]}..."
            )
        else:
            console.print(
                f"  [red]❌ [{i}] {r['title']}[/red]\n"
                f"     Error: {r.get('error', 'Unknown')}"
            )

    console.print()
    console.print(Panel(
        f"[bold]{success_count}/{len(results)} klip berhasil dibuat[/bold]\n"
        f"📂 Output folder: [cyan]{config.OUTPUT_DIR.resolve()}[/cyan]",
        title="[bold green]Selesai![/bold green]",
        border_style="green",
    ))


# ─── Main Pipeline ────────────────────────────────────────────────────────────

def run_pipeline(url: str, lang: str, keep_temp: bool) -> list[dict]:
    """Jalankan pipeline AutoClipper dari awal sampai akhir."""
    start_time = time.time()

    console.print(BANNER)
    console.print(Panel(
        f"🔗 URL   : [cyan]{url}[/cyan]\n"
        f"🌐 Bahasa: [yellow]{lang or 'auto'}[/yellow]\n"
        f"🤖 LLM   : [magenta]{config.LLM_MODEL}[/magenta] @ {config.LLM_BASE_URL}",
        title="[bold]Konfigurasi",
        border_style="blue",
    ))

    # ── STEP 1: Ekstrak Transkrip ─────────────────────────────────────────
    console.print(Rule("[bold]Step 1/4: Ekstrak Transkrip"))
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), TimeElapsedColumn(), console=console) as prog:
        task = prog.add_task("Mengambil transkrip YouTube...", total=None)
        transcript = get_transcript(url, preferred_lang=lang or None)
        prog.update(task, description=f"✅ {len(transcript.segments)} segmen transkrip diperoleh")

    print_transcript_preview(transcript, n_lines=5)

    # ── STEP 2: Analisis LLM ─────────────────────────────────────────────
    console.print(Rule("[bold]Step 2/4: Analisis LLM"))
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), TimeElapsedColumn(), console=console) as prog:
        task = prog.add_task(f"Mengirim ke {config.LLM_MODEL}...", total=None)
        analysis = analyze_transcript(transcript)
        prog.update(task, description=f"✅ {len(analysis.clips)} klip potensial ditemukan")

    print_clips_table(analysis)

    # ── STEP 3: Download Video ────────────────────────────────────────────
    console.print(Rule("[bold]Step 3/4: Download Video"))
    video_path = download_video(
        url=url,
        video_id=transcript.video_id,
        progress_callback=lambda msg: console.print(f"  [dim]{msg}[/dim]"),
    )

    # ── STEP 4: Potong + Subtitle ─────────────────────────────────────────
    console.print(Rule("[bold]Step 4/4: Potong Video + Tambahkan Subtitle"))
    results = process_all_clips(
        source_video=video_path,
        clips=analysis.clips,
        transcript=transcript,
        progress_callback=lambda msg, i, n: console.print(f"  [{i}/{n}] {msg}"),
    )

    # ── Cleanup ───────────────────────────────────────────────────────────
    if not keep_temp:
        logger.info("🗑️  Membersihkan file sementara...")
        cleanup_temp(transcript.video_id)

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    console.print(f"\n⏱️  Total waktu: [bold]{elapsed:.1f} detik[/bold]")
    print_result_summary(results)

    return results


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AutoClipper — Ubah video YouTube panjang menjadi Shorts/Reels/TikTok otomatis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh penggunaan:
  python cli.py https://youtube.com/watch?v=dQw4w9WgXcQ
  python cli.py https://youtu.be/dQw4w9WgXcQ --lang id
  python cli.py https://youtube.com/watch?v=VIDEO_ID --lang en --keep-temp
        """
    )
    parser.add_argument(
        "url",
        help="URL video YouTube yang akan diproses"
    )
    parser.add_argument(
        "--lang", "-l",
        default="",
        help="Kode bahasa transkrip yang diprioritaskan (contoh: id, en). Default: auto"
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Jangan hapus file video sementara setelah selesai"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help=f"Folder output untuk klip (default: {config.OUTPUT_DIR})"
    )

    args = parser.parse_args()

    # Override output dir jika disediakan
    if args.output_dir:
        config.OUTPUT_DIR = Path(args.output_dir)
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        run_pipeline(
            url=args.url,
            lang=args.lang,
            keep_temp=args.keep_temp,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]⚠️ Dibatalkan oleh pengguna.[/yellow]")
        sys.exit(1)
    except RuntimeError as e:
        console.print(f"\n[bold red]ERROR:[/bold red] {e}")
        logger.debug("Full traceback:", exc_info=True)
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[bold red]ERROR TIDAK TERDUGA:[/bold red] {e}")
        logger.exception("Unexpected error:")
        sys.exit(1)


if __name__ == "__main__":
    main()
