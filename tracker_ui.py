"""
tracker_ui.py — People Tracker Web UI (Streamlit)
──────────────────────────────────────────────────
Jalankan: streamlit run tracker_ui.py
"""

from __future__ import annotations
import time
import tempfile
import threading
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="People Tracker — AutoClipper",
    page_icon="🎯",
    layout="wide",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .hero {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
    }
    .hero h1 { color: #a78bfa; font-size: 2.8rem; margin: 0; }
    .hero p  { color: #94a3b8; margin: .5rem 0 0; }

    .feature-box {
        background: #1e1b4b;
        border: 1px solid #4338ca;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: .4rem 0;
    }
    .feature-box h4 { color: #a78bfa; margin: 0 0 .3rem; }
    .feature-box p  { color: #94a3b8; font-size: .85rem; margin: 0; }

    .stat-card {
        background: #1e1b4b;
        border-radius: 8px;
        padding: .8rem;
        text-align: center;
    }
    .stat-card .val  { color: #a78bfa; font-size: 1.8rem; font-weight: 700; }
    .stat-card .lbl  { color: #64748b; font-size: .8rem; }
</style>
""", unsafe_allow_html=True)

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🎯 People Tracker</h1>
    <p>Kamera virtual AI yang otomatis mengikuti siapa yang sedang berbicara</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Pengaturan")
    st.markdown("---")

    st.markdown("### 🎬 Output Format")
    preset_labels = {
        "📱 Shorts / TikTok / Reels (9:16)": "shorts",
        "🖥️  YouTube Landscape (16:9)":        "landscape",
        "⬛ Instagram Square (1:1)":            "square",
        "📷 Instagram Portrait (4:5)":          "portrait",
    }
    preset_choice = st.selectbox("Format Output", list(preset_labels.keys()), index=0)
    output_preset = preset_labels[preset_choice]

    st.markdown("### 🎥 Kamera")
    smooth = st.slider(
        "Kelembutan Gerakan Kamera",
        min_value=0.02, max_value=0.20, value=0.08, step=0.01,
        help="Kecil = lebih smooth tapi lambat. Besar = lebih responsif tapi mungkin jitter."
    )
    padding = st.slider(
        "Padding Sekitar Wajah",
        min_value=0.10, max_value=0.80, value=0.35, step=0.05,
        help="Seberapa banyak ruang di sekitar wajah speaker."
    )
    min_zoom = st.slider(
        "Zoom Maksimal (min frame width)",
        min_value=0.20, max_value=0.70, value=0.35, step=0.05,
        help="Nilai kecil = bisa zoom lebih dekat ke wajah."
    )

    st.markdown("### 🧠 Detection")
    face_conf = st.slider(
        "Face Detection Confidence",
        min_value=0.20, max_value=0.90, value=0.45, step=0.05,
    )
    skip_frames = st.selectbox(
        "Frame Skip (kecepatan vs akurasi)",
        options=[0, 1, 2, 4],
        format_func=lambda x: {0: "Semua frame (paling akurat)", 1: "1/2 frame", 2: "1/3 frame", 4: "1/5 frame (paling cepat)"}[x],
    )

    st.markdown("### 🛠️ Debug")
    debug_overlay = st.checkbox("Tampilkan debug overlay", value=False)

    st.markdown("---")
    st.markdown("### 📁 Output")
    st.info(f"📂 File tersimpan di folder `output/tracker/`")

    with st.expander("ℹ️ Cara kerja"):
        st.markdown("""
        1. **YOLOv8-face** — deteksi semua wajah di frame
        2. **DeepSORT** — assign ID unik ke setiap wajah
        3. **Silero VAD** — deteksi kapan ada suara di audio
        4. **MediaPipe** — analisis gerakan bibir tiap wajah
        5. **Virtual Camera** — crop & reframe ke speaker aktif
        """)

# ─── Main ─────────────────────────────────────────────────────────────────────

col_upload, col_info = st.columns([2, 1])

with col_upload:
    uploaded = st.file_uploader(
        "📤 Upload Video (MP4, MOV, AVI, MKV)",
        type=["mp4", "mov", "avi", "mkv", "webm"],
        help="Video podcast, wawancara, atau video apapun dengan orang berbicara"
    )

with col_info:
    st.markdown("### 🌟 Supported Scenarios")
    scenarios = [
        ("🚶 Solo Speaker",   "1 orang berjalan/bergerak, kamera mengikuti"),
        ("🎙️  Podcast 2 Orang", "Switch fokus ke siapa yang ngomong"),
        ("👥 Group 10 Orang", "Track multi-speaker, zoom ke pembicara aktif"),
        ("📺 Interview",       "Host vs guest, otomatis berganti fokus"),
    ]
    for icon_title, desc in scenarios:
        st.markdown(f"""
        <div class="feature-box">
            <h4>{icon_title}</h4>
            <p>{desc}</p>
        </div>
        """, unsafe_allow_html=True)

# ─── Processing ───────────────────────────────────────────────────────────────

if uploaded:
    st.markdown("---")

    col_prev, col_proc = st.columns([1, 1])

    with col_prev:
        st.markdown("### 📹 Video Input")
        st.video(uploaded)
        st.caption(f"File: `{uploaded.name}` | Size: {uploaded.size / 1024 / 1024:.1f} MB")

    with col_proc:
        st.markdown("### 🚀 Proses")

        # Info preset
        preset_dims = {
            "shorts":    "1080×1920 (9:16)",
            "landscape": "1920×1080 (16:9)",
            "square":    "1080×1080 (1:1)",
            "portrait":  "1080×1350 (4:5)",
        }
        st.info(
            f"**Output:** {preset_dims[output_preset]}\n\n"
            f"**Smooth:** {smooth} | **Padding:** {padding:.0%} | "
            f"**Min Zoom:** {min_zoom:.0%}"
        )

        start_btn = st.button("🎯 Mulai People Tracker!", use_container_width=True)

        if start_btn:
            # Simpan video upload ke temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
                tmp.write(uploaded.getvalue())
                input_path = Path(tmp.name)

            output_dir  = Path("output/tracker")
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"tracked_{Path(uploaded.name).stem}_{output_preset}.mp4"

            # UI elements untuk progress
            progress_bar = st.progress(0)
            status_box   = st.empty()
            log_box      = st.empty()
            log_lines    = []

            def update_progress(frame_idx: int, total: int, msg: str):
                pct = int(frame_idx / max(total, 1) * 100)
                progress_bar.progress(pct)
                status_box.info(f"🔄 {msg}")
                log_lines.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
                log_html = "<div style='font-family:monospace;font-size:.8rem;background:#0d1117;padding:.5rem;border-radius:6px;max-height:150px;overflow-y:auto'>"
                log_html += "<br>".join(log_lines[-8:])
                log_html += "</div>"
                log_box.markdown(log_html, unsafe_allow_html=True)

            try:
                status_box.info("🚀 Memulai inisialisasi model...")

                from modules.people_tracker import PeopleTrackerPipeline, TrackerConfig

                config = TrackerConfig(
                    output_preset=output_preset,
                    camera_smooth=smooth,
                    padding=padding,
                    min_zoom=min_zoom,
                    face_confidence=face_conf,
                    skip_frames=skip_frames,
                    debug_overlay=debug_overlay,
                )

                pipeline = PeopleTrackerPipeline(config)
                stats    = pipeline.process_video(
                    input_path, output_path,
                    progress_callback=update_progress,
                )

                progress_bar.progress(100)
                status_box.success("✅ Selesai!")

                # ── Stats ─────────────────────────────────────────────────
                st.markdown("### 📊 Hasil")
                s1, s2, s3, s4 = st.columns(4)
                metrics = [
                    (s1, stats.total_frames,  "Total Frames"),
                    (s2, stats.unique_count,   "Orang Unik"),
                    (s3, stats.speaker_changes,"Speaker Switch"),
                    (s4, f"{stats.fps_actual:.1f}", "FPS Proses"),
                ]
                for col, val, lbl in metrics:
                    with col:
                        st.markdown(f"""
                        <div class="stat-card">
                            <div class="val">{val}</div>
                            <div class="lbl">{lbl}</div>
                        </div>
                        """, unsafe_allow_html=True)

                # ── Preview & Download ────────────────────────────────────
                st.markdown("### 🎬 Hasil Video")
                if output_path.exists():
                    st.video(str(output_path))
                    with open(output_path, "rb") as f:
                        st.download_button(
                            "⬇️ Download Video",
                            data=f,
                            file_name=output_path.name,
                            mime="video/mp4",
                            use_container_width=True,
                        )
                    size_mb = output_path.stat().st_size / 1024 / 1024
                    st.caption(f"📁 `{output_path}` ({size_mb:.1f} MB)")

            except Exception as e:
                status_box.error(f"❌ Error: {e}")
                st.exception(e)
            finally:
                # Cleanup temp file
                try:
                    input_path.unlink(missing_ok=True)
                except Exception:
                    pass

# ─── Empty state ──────────────────────────────────────────────────────────────
if not uploaded:
    st.markdown("---")
    st.markdown("### 💡 Tips Upload")
    c1, c2, c3 = st.columns(3)
    tips = [
        ("🎙️", "Podcast / Talk Show",
         "Video dengan 2-10 orang berbicara bergantian. Tracker akan fokus ke siapa yang ngomong."),
        ("🚶", "Solo Walking Vlog",
         "1 orang yang bergerak. Kamera mengikuti pergerakan dan tetap di-center."),
        ("🎤", "Interview",
         "Format host-guest. Switch otomatis antara host dan narasumber saat bicara."),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3], tips):
        with col:
            st.markdown(f"""
            <div class="feature-box" style="text-align:center">
                <div style="font-size:2rem">{icon}</div>
                <h4>{title}</h4>
                <p>{desc}</p>
            </div>
            """, unsafe_allow_html=True)
