# 🎬 AutoClipper

**Ubah video YouTube panjang menjadi Shorts/Reels/TikTok secara otomatis dengan AI (Qwen)**

---

## 📋 Prasyarat

### 1. Python 3.9+
```bash
python --version   # Minimal 3.9
```

### 2. ffmpeg (WAJIB)
ffmpeg digunakan untuk memotong video dan hardcode subtitle.

**Windows:**
```bash
# Pakai winget (Windows 10/11)
winget install ffmpeg

# Atau download manual dari https://ffmpeg.org/download.html
# Ekstrak dan tambahkan folder `bin` ke PATH environment variable
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt update && sudo apt install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

Verifikasi: `ffmpeg -version`

### 3. Ollama (untuk mode lokal - GRATIS)
```bash
# Install Ollama: https://ollama.com/download
# Lalu pull model Qwen:
ollama pull qwen2.5:7b

# Jalankan server Ollama (biasanya auto-start):
ollama serve
```

---

## 🚀 Instalasi & Setup

```bash
# 1. Clone / buat folder project
mkdir autoclipper && cd autoclipper

# 2. Buat virtual environment (sangat disarankan)
python -m venv venv

# Aktifkan:
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Buat file .env dari template
cp .env.example .env

# 5. Edit .env sesuai kebutuhan (pilih provider LLM)
# Untuk Ollama lokal: tidak perlu ganti apa-apa jika default
```

---

## ▶️ Cara Menjalankan

### Opsi A: Streamlit UI (Disarankan)
```bash
streamlit run main.py
```
Buka browser di: http://localhost:8501

### Opsi B: CLI (Terminal)
```bash
# Format dasar:
python cli.py <URL_YOUTUBE>

# Contoh:
python cli.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

# Dengan opsi tambahan:
python cli.py "https://youtu.be/VIDEO_ID" --lang id --keep-temp

# Lihat semua opsi:
python cli.py --help
```

### Opsi CLI yang tersedia:
| Flag | Default | Deskripsi |
|------|---------|-----------|
| `url` | (wajib) | URL video YouTube |
| `--lang` / `-l` | auto | Kode bahasa transkrip (id, en, dll) |
| `--keep-temp` | False | Jangan hapus file video sementara |
| `--output-dir` / `-o` | ./output | Folder output klip |

---

## 🗂️ Struktur Output

```
autoclipper/
├── output/          ← Klip final ada di sini
│   ├── clip_01_Judul_Klip_1.mp4
│   ├── clip_02_Judul_Klip_2.mp4
│   └── ...
├── temp/            ← File sementara (video asli, di-auto hapus)
└── autoclipper.log  ← Log lengkap untuk debugging
```

---

## ⚙️ Konfigurasi LLM (file .env)

### Mode 1: Ollama Lokal (GRATIS)
```env
LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen2.5:7b
LLM_API_KEY=ollama
```

### Mode 2: DashScope Alibaba (Qwen Cloud)
```env
LLM_PROVIDER=dashscope
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus
LLM_API_KEY=sk-xxxxxxxxxxxxxxxx
```
Daftar di: https://dashscope.aliyuncs.com/

### Mode 3: OpenAI
```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=sk-xxxxxxxxxxxxxxxx
```

---

## 🔍 Troubleshooting

### ❌ "Transkrip tidak tersedia"
- Video tidak memiliki subtitle/CC yang aktif
- Coba video lain yang memiliki caption otomatis YouTube
- Beberapa video memblokir ekstraksi transkrip

### ❌ "Tidak bisa terhubung ke LLM"
- Pastikan Ollama sudah berjalan: `ollama serve`
- Cek apakah model sudah di-pull: `ollama list`
- Verifikasi URL di .env: `http://localhost:11434/v1`

### ❌ "ffmpeg tidak ditemukan"
- Install ffmpeg dan pastikan ada di PATH
- Test: buka terminal baru, ketik `ffmpeg -version`

### ❌ "yt-dlp gagal download"
- Update yt-dlp: `pip install -U yt-dlp`
- Video mungkin geo-restricted atau private

### ⚠️ Subtitle tidak muncul di klip
- Pastikan ffmpeg dikompilasi dengan support `libass`
- Cek log di `autoclipper.log` untuk detail error

---

## 🔧 Dependencies

| Library | Versi | Fungsi |
|---------|-------|--------|
| youtube-transcript-api | 0.6.3 | Ekstrak transkrip YouTube |
| yt-dlp | 2024.11.18 | Download video YouTube |
| ffmpeg-python | 0.2.0 | Interface ffmpeg |
| openai | 1.57.0 | Client LLM (Qwen/OpenAI-compatible) |
| pydantic | 2.10.3 | Validasi output JSON dari LLM |
| python-dotenv | 1.0.1 | Manajemen environment variables |
| streamlit | 1.41.1 | Web UI |
| rich | 13.9.4 | Pretty CLI output |
| loguru | 0.7.3 | Logging terstruktur |

---

## 🏗️ Arsitektur

```
YouTube URL
     │
     ▼
┌─────────────────┐
│  transcript.py  │  ← youtube-transcript-api
│  Ekstrak CC/    │
│  Subtitle + TS  │
└────────┬────────┘
         │ Transcript (teks + timestamp)
         ▼
┌─────────────────┐
│ llm_analyzer.py │  ← Qwen via OpenAI-compat API
│  Kirim ke LLM   │
│  → JSON 3-5 klip│
└────────┬────────┘
         │ ClipSuggestion list
         ▼
┌─────────────────┐
│  downloader.py  │  ← yt-dlp
│  Download video │
│  penuh ke temp/ │
└────────┬────────┘
         │ Path video file
         ▼
┌─────────────────┐
│ video_editor.py │  ← ffmpeg
│  Potong video   │
│  + Hardcode SRT │
└────────┬────────┘
         │
         ▼
    output/*.mp4
```
