"""
main.py — AutoClipper Streamlit Web UI
───────────────────────────────────────
Jalankan: streamlit run main.py
"""

from __future__ import annotations
import time
from pathlib import Path

import streamlit as st

# ── Config halaman ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AutoClipper",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .main-header h1 { color: #00d4ff; font-size: 2.5rem; margin: 0; }
    .main-header p  { color: #a0aec0; font-size: 1rem; margin: 0.5rem 0 0; }

    .clip-card {
        background: #1e2a3a;
        border: 1px solid #2d3748;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .status-box {
        background: #0d1117;
        border-left: 4px solid #00d4ff;
        padding: 0.75rem 1rem;
        border-radius: 0 8px 8px 0;
        font-family: monospace;
        font-size: 0.85rem;
        max-height: 200px;
        overflow-y: auto;
    }
    .metric-box {
        background: linear-gradient(135deg, #1e3a5f, #0f2744);
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .info-box {
        background: #1a2535;
        border: 1px solid #2d4a6e;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.85rem;
        color: #7eb8f7;
        margin-top: 0.5rem;
    }
    div[data-testid="stButton"] > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
    }
    div[data-testid="stButton"] > button:hover {
        opacity: 0.9;
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# ── Imports ───────────────────────────────────────────────────────────────────
import config
from modules.transcript   import get_transcript
from modules.llm_analyzer import analyze_transcript, get_backend_info, reset_backend
from modules.downloader   import download_video, cleanup_temp
from modules.video_editor import process_all_clips


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Konfigurasi")
    st.markdown("---")

    # ── LLM Provider ──────────────────────────────────────────────────────
    st.markdown("### 🤖 LLM Backend")

    provider_labels = {
        "🦙 llama.cpp (lokal, in-process)":       "llamacpp",
        "🖥️  llama.cpp server (HTTP)":              "llamacpp_server",
        "🐳 Ollama (HTTP)":                        "ollama",
        "🌐 OpenAI / DashScope (cloud)":           "openai",
    }
    provider_choice = st.selectbox(
        "Provider",
        list(provider_labels.keys()),
        index=0,
    )
    selected_provider = provider_labels[provider_choice]
    config.LLM_PROVIDER = selected_provider

    # ── Tampilkan form sesuai provider ────────────────────────────────────

    if selected_provider == "llamacpp":
        # ── llama-cpp-python in-process ───────────────────────────────────
        st.markdown("**Mode Load Model:**")
        load_mode = st.radio(
            "load_mode",
            ["🤗 HuggingFace (auto-download)", "📁 File Lokal (.gguf)"],
            label_visibility="collapsed",
        )

        if "HuggingFace" in load_mode:
            config.LLAMA_LOAD_MODE = "hf"
            config.LLAMA_HF_REPO_ID = st.text_input(
                "Repo ID",
                value=config.LLAMA_HF_REPO_ID,
                help="Contoh: unsloth/Qwen3.5-9B-GGUF",
            )
            config.LLAMA_HF_FILENAME = st.text_input(
                "Filename GGUF",
                value=config.LLAMA_HF_FILENAME,
                help="Contoh: Qwen3.5-9B-Q8_0.gguf",
            )
            st.markdown(
                f"<div class='info-box'>📥 Model didownload otomatis ke "
                f"<code>~/.cache/huggingface/</code> saat pertama kali dijalankan.</div>",
                unsafe_allow_html=True,
            )
        else:
            config.LLAMA_LOAD_MODE = "local"
            config.LLAMA_MODEL_PATH = st.text_input(
                "Path file .gguf",
                value=config.LLAMA_MODEL_PATH,
                help="Path absolut atau relatif ke file .gguf",
            )
            # Cek apakah file ada
            model_exists = Path(config.LLAMA_MODEL_PATH).exists()
            if model_exists:
                st.success(f"✅ File ditemukan")
            else:
                st.error(f"❌ File tidak ditemukan: `{config.LLAMA_MODEL_PATH}`")

        st.markdown("**Parameter Model:**")

        config.LLAMA_N_GPU_LAYERS = st.slider(
            "GPU Layers",
            min_value=-1, max_value=100, value=config.LLAMA_N_GPU_LAYERS,
            help="-1 = semua layer ke GPU | 0 = CPU only | N = N layer ke GPU",
        )
        config.LLAMA_N_CTX = st.select_slider(
            "Context Window (tokens)",
            options=[2048, 4096, 8192, 16384, 32768],
            value=min(config.LLAMA_N_CTX, 32768),
            help="Makin besar = bisa proses transkrip lebih panjang, tapi butuh lebih banyak RAM/VRAM",
        )
        config.LLAMA_VERBOSE = st.checkbox(
            "Verbose (tampilkan log model)",
            value=config.LLAMA_VERBOSE,
        )

        # Reset backend jika ada perubahan setting
        if st.button("🔄 Reset & Reload Model", use_container_width=True):
            reset_backend()
            st.success("Backend di-reset. Model akan di-load ulang saat proses berikutnya.")

    elif selected_provider == "llamacpp_server":
        # ── llama.cpp server mode ─────────────────────────────────────────
        config.LLM_BASE_URL = st.text_input(
            "Server URL",
            value="http://localhost:8080/v1",
            help="Jalankan: ./llama-server -m model.gguf --port 8080",
        )
        config.LLM_MODEL = st.text_input(
            "Model name",
            value=config.LLM_MODEL,
        )
        st.markdown(
            "<div class='info-box'>💡 Start server dulu:<br>"
            "<code>./llama-server -m models/model.gguf --port 8080 -ngl 99</code></div>",
            unsafe_allow_html=True,
        )

    elif selected_provider == "ollama":
        # ── Ollama ────────────────────────────────────────────────────────
        config.LLM_BASE_URL = st.text_input(
            "Ollama URL",
            value="http://localhost:11434/v1",
        )
        config.LLM_MODEL = st.text_input(
            "Model",
            value="qwen2.5:7b",
            help="Jalankan: ollama pull qwen2.5:7b",
        )
        config.LLM_API_KEY = "ollama"
        st.markdown(
            "<div class='info-box'>💡 Pastikan Ollama sudah berjalan:<br>"
            "<code>ollama serve</code></div>",
            unsafe_allow_html=True,
        )

    else:
        # ── OpenAI / DashScope ────────────────────────────────────────────
        cloud_provider = st.selectbox(
            "Platform",
            ["OpenAI", "DashScope (Alibaba)"],
        )
        if cloud_provider == "OpenAI":
            config.LLM_BASE_URL = "https://api.openai.com/v1"
            config.LLM_MODEL    = st.text_input("Model", value="gpt-4o-mini")
        else:
            config.LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
            config.LLM_MODEL    = st.text_input("Model", value="qwen-plus")

        config.LLM_API_KEY = st.text_input(
            "API Key",
            type="password",
            placeholder="sk-...",
        )

    # ── Tampilkan info backend aktif ──────────────────────────────────────
    with st.expander("ℹ️ Info Backend Aktif", expanded=False):
        info = get_backend_info()
        st.json(info)

    st.markdown("---")

    # ── Video Settings ────────────────────────────────────────────────────
    st.markdown("### 🎬 Video & Clipping")

    config.MAX_CLIP_DURATION = st.slider(
        "Durasi Maks Klip (detik)", 30, 180, config.MAX_CLIP_DURATION,
    )
    config.MIN_CLIP_DURATION = st.slider(
        "Durasi Min Klip (detik)", 10, 60, config.MIN_CLIP_DURATION,
    )

    st.markdown("**🎯 Target Klip (untuk video panjang)**")
    config.CLIPS_PER_HOUR = st.slider(
        "Klip per jam video",
        min_value=5, max_value=40, value=config.CLIPS_PER_HOUR,
        help=(
            "Video 60 menit × 15 = 15 klip target.\n"
            "Video 30 menit × 15 = 7-8 klip target.\n"
            "Naikkan untuk lebih banyak klip, turunkan untuk selektif."
        ),
    )

    col_min, col_max = st.columns(2)
    with col_min:
        config.MIN_CLIPS = st.number_input(
            "Min klip", min_value=1, max_value=20, value=config.MIN_CLIPS,
        )
    with col_max:
        config.MAX_CLIPS = st.number_input(
            "Maks klip", min_value=5, max_value=100, value=config.MAX_CLIPS,
        )

    with st.expander("⚙️ Chunking (video panjang)"):
        config.CHUNK_MINUTES = st.slider(
            "Ukuran chunk (menit)", 5.0, 20.0, config.CHUNK_MINUTES, step=1.0,
            help="Transkrip dibagi per N menit sebelum dikirim ke LLM. Kecilkan jika context window terbatas.",
        )
        config.OVERLAP_SECONDS = st.slider(
            "Overlap antar chunk (detik)", 0.0, 120.0, config.OVERLAP_SECONDS, step=10.0,
            help="Overlap agar klip di batas chunk tidak terlewat.",
        )
        est_chunks = max(1, round((40 * 60) / (config.CHUNK_MINUTES * 60)))
        st.caption(
            f"💡 Video 40 menit → ~{est_chunks} chunk "
            f"@ {config.CHUNK_MINUTES:.0f} menit/chunk"
        )

    st.markdown("---")

    # ── Bahasa ────────────────────────────────────────────────────────────
    st.markdown("### 🌐 Bahasa Transkrip")
    lang_choice = st.selectbox(
        "Prioritas Bahasa",
        ["Auto", "Indonesia (id)", "English (en)", "Lainnya..."],
    )
    lang_map  = {"Auto": "", "Indonesia (id)": "id", "English (en)": "en"}
    pref_lang = lang_map.get(lang_choice, "")
    if lang_choice == "Lainnya...":
        pref_lang = st.text_input("Kode bahasa (misal: ja, ko, es)", value="")

    keep_temp = st.checkbox("Simpan file video sementara", value=False)

    st.markdown("---")
    st.markdown("### 📁 Output")
    st.info(f"📂 `{config.OUTPUT_DIR.resolve()}`")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN UI
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
    <h1>🎬 AutoClipper</h1>
    <p>Ubah video YouTube panjang menjadi Shorts/Reels/TikTok secara otomatis dengan AI</p>
</div>
""", unsafe_allow_html=True)

# Input URL + tombol proses
col1, col2 = st.columns([5, 1])
with col1:
    youtube_url = st.text_input(
        "🔗 YouTube URL",
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed",
    )
with col2:
    start_button = st.button("🚀 Proses!", use_container_width=True)

st.markdown("---")


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════

if "log_messages" not in st.session_state:
    st.session_state.log_messages = []
if "results" not in st.session_state:
    st.session_state.results = []
if "is_running" not in st.session_state:
    st.session_state.is_running = False


def add_log(msg: str):
    ts = time.strftime("%H:%M:%S")
    st.session_state.log_messages.append(f"[{ts}] {msg}")


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE EXECUTION
# ══════════════════════════════════════════════════════════════════════════════

if start_button and youtube_url:
    st.session_state.log_messages = []
    st.session_state.results      = []
    st.session_state.is_running   = True

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown("### 📋 Log Proses")
        log_placeholder = st.empty()

    with col_right:
        st.markdown("### 📊 Progress")
        progress_bar           = st.progress(0)
        status_text            = st.empty()
        metric_col1, metric_col2 = st.columns(2)

    def update_log():
        lines    = st.session_state.log_messages[-20:]
        log_html = "<div class='status-box'>" + "<br>".join(
            f"{'🟢' if '✅' in m else '🔵'} {m}" for m in lines
        ) + "</div>"
        log_placeholder.markdown(log_html, unsafe_allow_html=True)

    try:
        # ── Step 1: Transkrip ─────────────────────────────────────────────
        progress_bar.progress(5)
        status_text.info("📝 Step 1/4: Mengambil transkrip...")
        add_log("Memulai ekstraksi transkrip...")
        update_log()

        transcript = get_transcript(youtube_url, preferred_lang=pref_lang or None)
        add_log(f"✅ {len(transcript.segments)} segmen transkrip (bahasa: {transcript.language})")
        update_log()

        with metric_col1:
            st.metric("Segmen", len(transcript.segments))
        with metric_col2:
            st.metric("Durasi", f"{transcript.duration_total:.0f}s")

        # ── Step 2: Analisis LLM ──────────────────────────────────────────
        progress_bar.progress(25)

        # Tampilkan info model yang sedang dipakai
        info     = get_backend_info()
        model_lbl = info.get("model", config.LLM_MODEL)
        load_lbl  = f" [{info.get('load_mode', '')}]" if info.get("load_mode") else ""

        status_text.info(f"🤖 Step 2/4: Analisis dengan {model_lbl}{load_lbl}...")
        add_log(f"Mengirim ke LLM — {model_lbl}{load_lbl}")
        add_log("(Model akan di-load saat pertama kali, mungkin perlu beberapa saat...)")
        update_log()

        analysis = analyze_transcript(
            transcript,
            clips_per_hour  = config.CLIPS_PER_HOUR,
            min_clips       = config.MIN_CLIPS,
            max_clips       = config.MAX_CLIPS,
            chunk_minutes   = config.CHUNK_MINUTES,
            overlap_seconds = config.OVERLAP_SECONDS,
        )
        add_log(f"✅ {len(analysis.clips)} klip potensial ditemukan!")
        update_log()

        # Tampilkan klip yang ditemukan
        with col_left:
            st.markdown("### 🎯 Klip yang Ditemukan")
            for i, clip in enumerate(analysis.clips, 1):
                with st.expander(f"[{i}] {clip.title} — {clip.duration:.0f}s"):
                    st.write(f"**Alasan:** {clip.reason}")
                    st.write(f"**Hook:** {clip.hook}")
                    st.write(f"⏱️ `{clip.start:.1f}s → {clip.end:.1f}s`")

        # ── Step 3: Download Video ────────────────────────────────────────
        progress_bar.progress(40)
        status_text.info("⬇️ Step 3/4: Mendownload video...")
        add_log("Memulai download video...")
        update_log()

        video_path = download_video(
            url=youtube_url,
            video_id=transcript.video_id,
            progress_callback=lambda msg: (add_log(msg), update_log()),
        )
        add_log(f"✅ Download selesai: {video_path.name}")
        update_log()

        # ── Step 4: Potong + Subtitle ─────────────────────────────────────
        progress_bar.progress(60)
        status_text.info("✂️ Step 4/4: Memotong video & menambahkan subtitle...")
        add_log("Memulai pemotongan video...")
        update_log()

        def edit_progress(msg, i, n):
            pct = 60 + int((i / n) * 38)
            progress_bar.progress(pct)
            add_log(msg)
            update_log()

        results = process_all_clips(
            source_video=video_path,
            clips=analysis.clips,
            transcript=transcript,
            progress_callback=edit_progress,
        )

        # Cleanup
        if not keep_temp:
            cleanup_temp(transcript.video_id)
            add_log("🗑️ File sementara dihapus")

        st.session_state.results = results
        progress_bar.progress(100)
        status_text.success("🎉 Semua klip berhasil dibuat!")
        add_log("✅ SELESAI!")
        update_log()

    except Exception as e:
        status_text.error(f"❌ Error: {e}")
        add_log(f"❌ ERROR: {e}")
        update_log()

    finally:
        st.session_state.is_running = False

elif start_button and not youtube_url:
    st.warning("⚠️ Masukkan URL YouTube terlebih dahulu!")


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS SECTION
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.results:
    st.markdown("---")
    st.markdown("## 🎬 Hasil Klip")

    success_results = [r for r in st.session_state.results if r["success"]]
    failed_results  = [r for r in st.session_state.results if not r["success"]]

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Klip", len(st.session_state.results))
    col2.metric("Berhasil",   len(success_results), delta=f"+{len(success_results)}")
    col3.metric("Gagal",      len(failed_results),
                delta=f"-{len(failed_results)}" if failed_results else "0")

    if success_results:
        st.markdown("### ✅ Klip Berhasil")
        for i, result in enumerate(success_results, 1):
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown(f"""
                <div class="clip-card">
                    <b>[{i}] {result['title']}</b><br>
                    <small>⏱️ {result['duration']:.0f}s &nbsp;|&nbsp;
                    📁 {result['path'].name if result.get('path') else 'N/A'}</small><br>
                    <small style="color:#a0aec0">💡 {result.get('reason','')[:100]}...</small>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                path = result.get("path")
                if path and Path(path).exists():
                    with open(path, "rb") as f:
                        st.download_button(
                            label="⬇️ Download",
                            data=f,
                            file_name=Path(path).name,
                            mime="video/mp4",
                            key=f"dl_{i}",
                            use_container_width=True,
                        )

    if failed_results:
        st.markdown("### ❌ Klip Gagal")
        for r in failed_results:
            st.error(f"**{r['title']}**: {r.get('error', 'Unknown error')}")

    st.info(f"📂 Semua klip tersimpan di: `{config.OUTPUT_DIR.resolve()}`")


# ══════════════════════════════════════════════════════════════════════════════
# IDLE STATE
# ══════════════════════════════════════════════════════════════════════════════

if not youtube_url and not st.session_state.results:
    st.markdown("### 🚀 Cara Penggunaan")
    cols  = st.columns(4)
    steps = [
        ("1️⃣", "Paste URL",    "Masukkan link video YouTube di kolom atas"),
        ("2️⃣", "Pilih Model",  "Atur backend llama.cpp di sidebar kiri"),
        ("3️⃣", "Proses",       "Klik 'Proses!' dan tunggu AI bekerja"),
        ("4️⃣", "Download",     "Download klip yang sudah jadi!"),
    ]
    for col, (icon, title, desc) in zip(cols, steps):
        with col:
            st.markdown(f"""
            <div class="metric-box">
                <div style="font-size:2rem">{icon}</div>
                <b>{title}</b><br>
                <small style="color:#a0aec0">{desc}</small>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    with st.expander("ℹ️ Persyaratan Sistem"):
        st.markdown("""
        - **Python** 3.9+
        - **ffmpeg** terinstal dan ada di PATH
        - **yt-dlp** terinstal (`pip install yt-dlp`)
        - **llama-cpp-python** terinstal (`pip install llama-cpp-python`)
        - Video YouTube harus memiliki **subtitle/CC** yang tersedia
        """)

    with st.expander("🦙 Quick Setup llama.cpp"):
        st.markdown("""
        **Install llama-cpp-python:**
        ```bash
        # CPU only
        pip install llama-cpp-python

        # GPU CUDA
        CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall

        # GPU Metal (macOS)
        CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python --force-reinstall
        ```

        **Mode HuggingFace (paling mudah):**
        Set di sidebar → pilih `🤗 HuggingFace` → isi Repo ID & Filename → langsung Proses!
        Model otomatis didownload saat pertama kali dijalankan.

        **Repo yang direkomendasikan:**
        | Model | Repo ID | Filename |
        |-------|---------|----------|
        | Qwen3.5-9B Q8 | `unsloth/Qwen3.5-9B-GGUF` | `Qwen3.5-9B-Q8_0.gguf` |
        | Qwen2.5-7B Q4 | `Qwen/Qwen2.5-7B-Instruct-GGUF` | `qwen2.5-7b-instruct-q4_k_m.gguf` |
        | Qwen2.5-3B Q8 | `Qwen/Qwen2.5-3B-Instruct-GGUF` | `qwen2.5-3b-instruct-q8_0.gguf` |
        """)