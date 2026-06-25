# 📚 DOKUMENTASI LENGKAP — AutoClipper

> Versi: 1.0 | Bahasa: Python 3.9+

---

## 🗺️ GAMBARAN BESAR

AutoClipper adalah **platform otomatis** untuk mengubah video YouTube panjang menjadi
klip pendek (Shorts/Reels/TikTok). Platform ini terdiri dari **3 sistem yang terpisah**
tapi bisa saling terhubung:

```
┌─────────────────────────────────────────────────────────────────────┐
│                         AutoClipper Platform                        │
│                                                                     │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐  │
│  │  SISTEM 1        │  │  SISTEM 2        │  │  SISTEM 3        │  │
│  │  AutoClipper     │  │  People Tracker  │  │  Viral Agent     │  │
│  │                  │  │                  │  │  (belum selesai) │  │
│  │  YouTube URL     │  │  Video apapun    │  │  Auto-scan       │  │
│  │  → Klip pendek   │  │  → Kamera ikuti  │  │  YouTube         │  │
│  │    + subtitle    │  │    speaker       │  │  → kirim ke      │  │
│  │                  │  │                  │  │    Sistem 1      │  │
│  │  main.py (UI)    │  │  tracker_ui.py   │  │  agent/ folder   │  │
│  │  cli.py (CLI)    │  │  tracker_cli.py  │  │                  │  │
│  └──────────────────┘  └──────────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

**Jawaban pertanyaan wak:** `main.py` dan `tracker_ui.py` adalah dua aplikasi BERBEDA.
Tidak ada yang salah — memang didesain terpisah karena fungsinya berbeda.

---

## 📁 STRUKTUR FOLDER LENGKAP (dengan penjelasan)

```
autoclipper/                          ← Root project
│
│  ═══════════════════════════════════════
│  ENTRY POINTS (File yang dijalankan)
│  ═══════════════════════════════════════
│
├── main.py                  ← 🌐 UI Web Sistem 1 (AutoClipper)
│                               "streamlit run main.py"
│
├── cli.py                   ← ⌨️  CLI Sistem 1 (AutoClipper)
│                               "python cli.py <youtube_url>"
│
├── tracker_ui.py            ← 🌐 UI Web Sistem 2 (People Tracker)
│                               "streamlit run tracker_ui.py"
│
├── tracker_cli.py           ← ⌨️  CLI Sistem 2 (People Tracker)
│                               "python tracker_cli.py input.mp4 output.mp4"
│
│  ═══════════════════════════════════════
│  KONFIGURASI
│  ═══════════════════════════════════════
│
├── config.py                ← ⚙️  SATU TEMPAT semua pengaturan dibaca
│                               Dibaca oleh semua modul di modules/
│                               Sumber: file .env
│
├── .env.example             ← 📋 Template konfigurasi (copy → .env)
├── requirements.txt         ← 📦 Dependencies Sistem 1 + 2
│
│  ═══════════════════════════════════════
│  LOGIKA INTI (modules/)
│  ═══════════════════════════════════════
│
├── modules/
│   │
│   ├── transcript.py        ← 📝 Ambil subtitle dari YouTube
│   │                           Input : URL YouTube
│   │                           Output: objek Transcript (teks + timestamp)
│   │
│   ├── llm_analyzer.py      ← 🤖 Analisis transcript pakai LLM (llama.cpp)
│   │                           Input : objek Transcript
│   │                           Output: list ClipSuggestion (judul, start, end)
│   │
│   ├── downloader.py        ← ⬇️  Download video YouTube (yt-dlp)
│   │                           Input : URL + video_id
│   │                           Output: Path file .mp4 di folder temp/
│   │
│   ├── video_editor.py      ← ✂️  Potong video + hardcode subtitle
│   │                           Input : Path video + ClipSuggestion + Transcript
│   │                           Output: File klip .mp4 di folder output/
│   │
│   └── people_tracker/      ← 📦 SUB-PAKET Sistem 2 (People Tracker)
│       │
│       ├── __init__.py      ← Ekspor: PeopleTrackerPipeline, track_and_reframe
│       │
│       ├── face_detector.py ← 👁️  Deteksi semua wajah (YOLOv8-face)
│       │                        Input : frame BGR (numpy array)
│       │                        Output: list FaceDetection (bbox, confidence)
│       │
│       ├── person_tracker.py← 🏷️  Assign ID ke setiap wajah (DeepSORT)
│       │                        Input : list FaceDetection + frame
│       │                        Output: list TrackedPerson (ID persisten)
│       │
│       ├── speaker_detector.py← 🎤 Deteksi siapa yang ngomong
│       │                        Layer 1: Silero VAD (dari audio — kapan ada suara)
│       │                        Layer 2: MediaPipe (gerakan bibir — siapa ngomong)
│       │                        Output: track_id speaker aktif
│       │
│       ├── virtual_camera.py← 🎥 Reframe/crop frame ikuti speaker
│       │                        Input : frame + speaker + semua orang
│       │                        Output: frame di-crop & di-resize ke output res
│       │
│       ├── tracker_pipeline.py← 🔧 ORKESTRATOR — gabungkan semua komponen
│       │                        Ini yang dipanggil dari tracker_ui.py & tracker_cli.py
│       │                        Input : Path video input
│       │                        Output: Path video output yang sudah di-reframe
│       │
│       └── requirements_tracker.txt ← Dependencies khusus Sistem 2
│
│  ═══════════════════════════════════════
│  VIRAL AGENT (agent/) — BELUM SELESAI
│  ═══════════════════════════════════════
│
├── agent/
│   ├── agent_config.py      ← ⚙️  Config + database models (SQLite)
│   ├── agent_tools.py       ← 🛠️  Tools yang bisa dipakai Hermes Agent
│   ├── trending_tools.py    ← 📡 Scraper YouTube trending
│   └── requirements_agent.txt
│
│  ═══════════════════════════════════════
│  FOLDER RUNTIME (auto-dibuat)
│  ═══════════════════════════════════════
│
├── models/                  ← 🧠 Taruh file .gguf di sini
│   └── qwen2.5-7b-instruct-q4_k_m.gguf  (download manual)
│
├── output/                  ← 📂 Klip hasil AutoClipper tersimpan di sini
│   ├── clip_01_Judul_Klip.mp4
│   └── tracker/             ← Video hasil People Tracker
│
└── temp/                    ← 🗑️  File sementara (video asli, auto-hapus)
```

---

## 🔗 RELASI ANTAR FILE (Siapa Memanggil Siapa)

### Sistem 1: AutoClipper

```
main.py (UI Web)
  └─── memanggil ───► modules/transcript.py
  └─── memanggil ───► modules/llm_analyzer.py
  └─── memanggil ───► modules/downloader.py
  └─── memanggil ───► modules/video_editor.py
  └─── membaca   ───► config.py

cli.py (CLI)
  └─── memanggil ───► SAMA PERSIS dengan main.py di atas
  (cli.py dan main.py adalah dua "pintu masuk" ke logika yang sama)
```

**Alur data Sistem 1:**
```
URL YouTube
    │
    ▼ transcript.py
Transcript {segments: [{text, start, duration}]}
    │
    ▼ llm_analyzer.py (pakai llama.cpp)
[ClipSuggestion {title, start, end, reason, hook}]
    │
    ├──► downloader.py → temp/VIDEO_ID.mp4
    │
    ▼ video_editor.py
output/clip_01_Judul.mp4  (sudah dipotong + subtitle)
output/clip_02_Judul.mp4
output/clip_03_Judul.mp4
```

### Sistem 2: People Tracker

```
tracker_ui.py (UI Web)
  └─── memanggil ───► modules/people_tracker/tracker_pipeline.py
  (tracker_ui.py TIDAK memanggil apapun dari modules/ yang lain)

tracker_cli.py (CLI)
  └─── memanggil ───► modules/people_tracker/tracker_pipeline.py

tracker_pipeline.py  ← ORKESTRATOR UTAMA
  └─── memanggil ───► face_detector.py
  └─── memanggil ───► person_tracker.py
  └─── memanggil ───► speaker_detector.py
  └─── memanggil ───► virtual_camera.py
```

**Alur data Sistem 2:**
```
Video Input (apapun)
    │
    ▼ face_detector.py (YOLOv8)
FaceDetection: [bbox(10,20,100,120), conf=0.9], [...], [...]
    │
    ▼ person_tracker.py (DeepSORT)
TrackedPerson: ID=1 bbox=..., ID=2 bbox=..., ID=3 bbox=...
    │
    ├──► speaker_detector.py
    │       ├── Audio VAD → frame 100-150 ada suara
    │       └── Lip movement → ID=2 yang ngomong (lip_score=0.8)
    │             → active_speaker_id = 2
    │
    ▼ virtual_camera.py
Frame di-crop ke area sekitar Person ID=2 (smooth, tidak jitter)
    │
    ▼
Output Video (9:16 / 16:9 / 1:1) — kamera ikuti speaker
```

---

## 🚀 CARA PENGGUNAAN

### Setup Awal (Lakukan Sekali)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy dan edit konfigurasi
cp .env.example .env
# Buka .env, isi sesuai kebutuhan

# 3. (Untuk llama.cpp) Download model GGUF
pip install huggingface-hub
huggingface-cli download Qwen/Qwen2.5-7B-Instruct-GGUF \
  qwen2.5-7b-instruct-q4_k_m.gguf \
  --local-dir models/
```

---

### 🎬 Sistem 1: AutoClipper (YouTube → Klip Pendek)

**Via Web UI:**
```bash
streamlit run main.py
# Buka browser: http://localhost:8501
# 1. Paste URL YouTube
# 2. Klik "Proses!"
# 3. Download klip
```

**Via CLI:**
```bash
# Paling simpel
python cli.py "https://youtube.com/watch?v=VIDEO_ID"

# Dengan opsi
python cli.py "https://youtu.be/VIDEO_ID" --lang id --keep-temp

# Semua opsi
python cli.py --help
```

**Output:** File `.mp4` di folder `output/`

---

### 🎯 Sistem 2: People Tracker (Reframe Video)

**Via Web UI:**
```bash
# Install dependencies tambahan dulu
pip install -r modules/people_tracker/requirements_tracker.txt

streamlit run tracker_ui.py
# Buka browser: http://localhost:8501
# 1. Upload video
# 2. Pilih format (Shorts 9:16, dll)
# 3. Klik "Mulai People Tracker!"
```

**Via CLI:**
```bash
# Format dasar
python tracker_cli.py input.mp4 output.mp4

# Podcast/interview → Shorts format
python tracker_cli.py podcast.mp4 podcast_shorts.mp4 --preset shorts

# Solo vlogger bergerak
python tracker_cli.py vlog.mp4 vlog_out.mp4 --preset landscape --smooth 0.05

# Debug (lihat kotak tracking di video)
python tracker_cli.py input.mp4 output.mp4 --debug
```

**Output:** File `.mp4` di folder `output/tracker/`

---

### 🔗 Gabungkan Sistem 1 + 2 (Pipeline Lengkap)

Ini yang paling powerful: YouTube → Klip pendek → Reframe kamera

```bash
# Step 1: Download + clip dari YouTube
python cli.py "https://youtube.com/watch?v=PODCAST_VIDEO" \
  --lang id \
  --output-dir output/raw_clips

# Step 2: Reframe setiap klip dengan People Tracker
for clip in output/raw_clips/*.mp4; do
  python tracker_cli.py "$clip" \
    "output/final/$(basename $clip)" \
    --preset shorts \
    --smooth 0.06
done
```

Atau dalam Python:
```python
from modules.transcript import get_transcript
from modules.llm_analyzer import analyze_transcript
from modules.downloader import download_video
from modules.video_editor import process_all_clips
from modules.people_tracker import track_and_reframe
from pathlib import Path

# Sistem 1: AutoClipper
transcript = get_transcript("https://youtube.com/watch?v=VIDEO_ID")
analysis   = analyze_transcript(transcript)
video_path = download_video("https://...", transcript.video_id)
clips      = process_all_clips(video_path, analysis.clips, transcript)

# Sistem 2: People Tracker (untuk setiap klip)
for clip_info in clips:
    if clip_info["success"]:
        track_and_reframe(
            input_video=clip_info["path"],
            output_video=f"output/final/{clip_info['path'].name}",
            preset="shorts",
        )
```

---

## ⚙️ FILE .env — KONFIGURASI LENGKAP

```bash
# ─── LLM Backend ───────────────────────────────────────

# PILIH SALAH SATU:

# [OPSI 1] llama-cpp-python (PALING MUDAH, in-process)
LLM_PROVIDER=llamacpp
LLAMA_MODEL_PATH=models/qwen2.5-7b-instruct-q4_k_m.gguf
LLAMA_N_CTX=4096
LLAMA_N_GPU_LAYERS=-1    # -1=semua ke GPU, 0=CPU only
LLAMA_N_THREADS=0        # 0=auto

# [OPSI 2] llama.cpp server (jalankan ./llama-server dulu)
# LLM_PROVIDER=llamacpp_server
# LLM_BASE_URL=http://localhost:8080/v1
# LLM_MODEL=qwen2.5-7b

# [OPSI 3] Ollama
# LLM_PROVIDER=ollama
# LLM_BASE_URL=http://localhost:11434/v1
# LLM_MODEL=qwen2.5:7b
# LLM_API_KEY=ollama

# ─── Video ─────────────────────────────────────────────
OUTPUT_DIR=output
TEMP_DIR=temp
MAX_CLIP_DURATION=90
MIN_CLIP_DURATION=20

# ─── Subtitle ──────────────────────────────────────────
SUBTITLE_FONT_SIZE=20
SUBTITLE_FONT_COLOR=white
```

---

## ❓ FAQ / TROUBLESHOOTING

### Q: Kenapa ada dua UI (main.py dan tracker_ui.py)?
**A:** Karena fungsinya berbeda total:
- `main.py` → Butuh URL YouTube, koneksi internet, LLM
- `tracker_ui.py` → Butuh file video lokal, model AI vision

Keduanya bisa dijalankan bersamaan di port berbeda:
```bash
streamlit run main.py --server.port 8501
streamlit run tracker_ui.py --server.port 8502
```

### Q: Apakah harus pakai People Tracker?
**A:** Tidak. Sistem 1 (AutoClipper) bisa berdiri sendiri.
People Tracker adalah fitur opsional untuk membuat klip lebih cinematic.

### Q: Model GGUF mana yang direkomendasikan?
**A:** Untuk Qwen2.5 (Bahasa Indonesia bagus):
```
# Ringan (4-5 GB RAM):
qwen2.5-7b-instruct-q4_k_m.gguf

# Lebih akurat (8-10 GB RAM):
qwen2.5-7b-instruct-q8_0.gguf

# Paling ringan (2-3 GB RAM):
qwen2.5-3b-instruct-q4_k_m.gguf
```

### Q: Error "ffmpeg tidak ditemukan"
**A:**
```bash
# Windows:   winget install ffmpeg
# Linux:     sudo apt install ffmpeg
# macOS:     brew install ffmpeg
# Verifikasi: ffmpeg -version
```

### Q: Video tidak punya subtitle/transcript
**A:** AutoClipper tidak bisa jalan tanpa transcript.
Pilihan:
1. Cari video lain yang punya CC/subtitle
2. Gunakan Whisper untuk generate transcript offline (fitur mendatang)

### Q: People Tracker lambat
**A:** Solusi:
```bash
# Gunakan GPU (perlu install ulang dengan CUDA):
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall

# Atau kurangi resolusi proses:
python tracker_cli.py input.mp4 output.mp4 --skip-frames 2
```

---

## 🗺️ ROADMAP FITUR (Yang Belum Ada)

| Fitur | Status | Keterangan |
|-------|--------|------------|
| AutoClipper (Sistem 1) | ✅ Selesai | Core pipeline jalan |
| People Tracker (Sistem 2) | ✅ Selesai | Face + speaker tracking |
| Viral Agent (Sistem 3) | 🚧 Parsial | Tools sudah ada, runner belum |
| Web Platform (terpadu) | 📋 Planned | Gabungkan semua di satu UI |
| Editor (style tertentu) | 📋 Planned | Agent task |
| Auto Upload YT/TikTok/IG | 📋 Planned | Agent task |
| Performance Tracker | 📋 Planned | Agent task |
| Improver | 📋 Planned | Agent task |

---

## 📊 RINGKASAN DEPENDENCIES

| Kebutuhan | Library |
|-----------|---------|
| Download YouTube | `yt-dlp` |
| Transcript YouTube | `youtube-transcript-api` |
| LLM (in-process) | `llama-cpp-python` |
| LLM (via server) | `openai` (SDK compat) |
| Potong video | `ffmpeg` (system) + `ffmpeg-python` |
| Deteksi wajah | `ultralytics` (YOLOv8) |
| Tracking wajah | `deep-sort-realtime` |
| Deteksi suara | `silero-vad` + `torch` |
| Analisis bibir | `mediapipe` |
| Video frame | `opencv-python` |
| Web UI | `streamlit` |
| CLI | `rich` |
| Validasi data | `pydantic` |
| Config | `python-dotenv` |
| Logging | `loguru` |