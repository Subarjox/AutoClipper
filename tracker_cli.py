"""
tracker_cli.py — People Tracker Command Line Interface
───────────────────────────────────────────────────────
Jalankan: python tracker_cli.py input.mp4 output.mp4 [options]
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

logger.remove()
logger.add(sys.stderr, format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}", level="INFO", colorize=True)
logger.add("tracker.log", rotation="10 MB", level="DEBUG")

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="🎯 People Tracker — Auto-reframe video fokus ke speaker aktif",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  # Podcast/wawancara → Shorts format
  python tracker_cli.py podcast.mp4 podcast_shorts.mp4 --preset shorts

  # Solo vlogger → landscape
  python tracker_cli.py vlog.mp4 vlog_reframed.mp4 --preset landscape

  # Debug mode (lihat tracking overlay)
  python tracker_cli.py input.mp4 output.mp4 --debug --preview

  # Smooth banget (untuk studio podcast)
  python tracker_cli.py podcast.mp4 out.mp4 --smooth 0.04 --preset shorts
        """
    )

    parser.add_argument("input",  help="Path video input")
    parser.add_argument("output", help="Path video output")

    parser.add_argument(
        "--preset", "-p",
        choices=["shorts", "landscape", "square", "portrait"],
        default="shorts",
        help="Format output (default: shorts = 9:16 TikTok/Reels)",
    )
    parser.add_argument(
        "--smooth", "-s",
        type=float, default=0.08,
        help="Kelembutan kamera (0.02=smooth, 0.15=responsif, default=0.08)",
    )
    parser.add_argument(
        "--padding",
        type=float, default=0.35,
        help="Padding sekitar wajah speaker (default=0.35)",
    )
    parser.add_argument(
        "--min-zoom",
        type=float, default=0.35,
        help="Batas zoom maksimal: 0.35 = bisa zoom sampai 35%% lebar frame (default=0.35)",
    )
    parser.add_argument(
        "--face-conf",
        type=float, default=0.45,
        help="Confidence threshold deteksi wajah (default=0.45)",
    )
    parser.add_argument(
        "--skip-frames",
        type=int, default=0,
        help="Skip N frame antar deteksi (0=semua, 2=1/3 frame, lebih cepat)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Tampilkan debug overlay di video output",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Tampilkan preview window real-time (tekan Q untuk berhenti)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Device untuk inference (default: auto-detect)",
    )

    args = parser.parse_args()

    input_path  = Path(args.input)
    output_path = Path(args.output)

    # Validasi
    if not input_path.exists():
        console.print(f"[red]❌ File tidak ditemukan: {input_path}[/red]")
        sys.exit(1)

    # Banner
    console.print(Panel(
        f"[bold cyan]🎯 People Tracker[/bold cyan]\n"
        f"[dim]Auto-reframe video berdasarkan active speaker[/dim]\n\n"
        f"📥 Input  : [cyan]{input_path}[/cyan]\n"
        f"📤 Output : [green]{output_path}[/green]\n"
        f"🎬 Preset : [yellow]{args.preset}[/yellow] | "
        f"Smooth: [yellow]{args.smooth}[/yellow] | "
        f"Device: [yellow]{args.device}[/yellow]",
        border_style="blue",
    ))

    # Import pipeline
    try:
        from modules.people_tracker import PeopleTrackerPipeline, TrackerConfig
    except ImportError as e:
        console.print(f"[red]❌ Import error: {e}[/red]")
        console.print("[yellow]Jalankan: pip install -r modules/people_tracker/requirements_tracker.txt[/yellow]")
        sys.exit(1)

    config = TrackerConfig(
        output_preset=args.preset,
        camera_smooth=args.smooth,
        padding=args.padding,
        min_zoom=args.min_zoom,
        face_confidence=args.face_conf,
        skip_frames=args.skip_frames,
        debug_overlay=args.debug,
        show_preview=args.preview,
        device=args.device,
    )

    # Progress display
    with Progress(
        SpinnerColumn(),
        BarColumn(bar_width=40),
        TextColumn("{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Inisialisasi...", total=100)

        def update_progress(frame_idx: int, total: int, msg: str):
            pct = int(frame_idx / max(total, 1) * 100)
            progress.update(task, completed=pct, description=msg)

        try:
            pipeline = PeopleTrackerPipeline(config)
            stats    = pipeline.process_video(input_path, output_path, update_progress)
            progress.update(task, completed=100, description="✅ Selesai!")

        except KeyboardInterrupt:
            console.print("\n[yellow]⚠️ Dibatalkan.[/yellow]")
            sys.exit(1)
        except Exception as e:
            console.print(f"\n[red]❌ Error: {e}[/red]")
            logger.exception("Pipeline error:")
            sys.exit(1)

    # Print stats table
    table = Table(title="📊 Hasil Processing", border_style="blue")
    table.add_column("Metrik",  style="cyan")
    table.add_column("Nilai",   style="green", justify="right")

    table.add_row("Total frames",       str(stats.total_frames))
    table.add_row("Frames diproses",    str(stats.processed_frames))
    table.add_row("Frames ada wajah",   str(stats.frames_with_face))
    table.add_row("Orang unik",         str(stats.unique_count))
    table.add_row("Speaker switches",   str(stats.speaker_changes))
    table.add_row("Processing time",    f"{stats.processing_time:.1f}s")
    table.add_row("Processing speed",   f"{stats.fps_actual:.1f} fps")

    console.print(table)

    size_mb = output_path.stat().st_size / 1024 / 1024 if output_path.exists() else 0
    console.print(Panel(
        f"✅ Output tersimpan: [cyan]{output_path}[/cyan] ({size_mb:.1f} MB)",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
