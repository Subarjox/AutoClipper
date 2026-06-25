"""
config.py — Centralized configuration loader for AutoClipper.
Reads from .env file and provides typed settings throughout the app.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
OUTPUT_DIR  = BASE_DIR / os.getenv("OUTPUT_DIR", "output")
TEMP_DIR    = BASE_DIR / os.getenv("TEMP_DIR",   "temp")
MODELS_DIR  = BASE_DIR / os.getenv("MODELS_DIR", "models")   # Folder untuk file .gguf

# Ensure directories exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── LLM Settings ──────────────────────────────────────────────────────────
# LLM_PROVIDER options:
#   "llamacpp"        → llama-cpp-python binding (in-process, butuh file .gguf)
#   "llamacpp_server" → llama.cpp server mode via HTTP (OpenAI-compatible)
#   "ollama"          → Ollama server (OpenAI-compatible)
#   "openai"          → OpenAI API
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "llamacpp")

# ── llama-cpp-python (in-process) settings ─────────────────────────────────
#
# ADA DUA CARA LOAD MODEL — pilih salah satu di .env:
#
# CARA 1: from_pretrained (auto-download dari HuggingFace) ← DEFAULT
#   Set LLAMA_LOAD_MODE=hf
#   Set LLAMA_HF_REPO_ID dan LLAMA_HF_FILENAME
#   Model otomatis didownload ke cache HuggingFace (~/.cache/huggingface)
#
# CARA 2: load dari file lokal
#   Set LLAMA_LOAD_MODE=local
#   Set LLAMA_MODEL_PATH ke path file .gguf

LLAMA_LOAD_MODE    = os.getenv("LLAMA_LOAD_MODE",   "hf")     # "hf" atau "local"

# Cara 1 — HuggingFace (from_pretrained)
LLAMA_HF_REPO_ID   = os.getenv("LLAMA_HF_REPO_ID",  "unsloth/Qwen3.5-9B-GGUF")
LLAMA_HF_FILENAME  = os.getenv("LLAMA_HF_FILENAME",  "Qwen3.5-9B-Q8_0.gguf")

# Cara 2 — File lokal
LLAMA_MODEL_PATH   = os.getenv("LLAMA_MODEL_PATH",   str(MODELS_DIR / "Qwen3.5-9B-Q8_0.gguf"))

# Parameter model (berlaku untuk kedua cara)
LLAMA_N_CTX        = int(os.getenv("LLAMA_N_CTX",       65536))  # Context window
LLAMA_N_GPU_LAYERS = int(os.getenv("LLAMA_N_GPU_LAYERS",   -1))  # -1=semua ke GPU, 0=CPU only
LLAMA_N_THREADS    = int(os.getenv("LLAMA_N_THREADS",       0))  # 0=auto CPU cores
LLAMA_VERBOSE      = os.getenv("LLAMA_VERBOSE", "true").lower() == "true"

# ── llama.cpp server / Ollama / OpenAI settings ────────────────────────────
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")  # llama.cpp server default port
LLM_MODEL    = os.getenv("LLM_MODEL",    "qwen2.5-7b")                # Nama model untuk HTTP mode
LLM_API_KEY  = os.getenv("LLM_API_KEY",  "no-key")                    # llama.cpp server tidak butuh key

# ── Video Settings ─────────────────────────────────────────────────────────
VIDEO_QUALITY       = os.getenv("VIDEO_QUALITY", "bestvideo[height<=1080]+bestaudio/best")
MAX_CLIP_DURATION   = int(os.getenv("MAX_CLIP_DURATION", 90))
MIN_CLIP_DURATION   = int(os.getenv("MIN_CLIP_DURATION", 20))

# ── Subtitle Settings ──────────────────────────────────────────────────────
SUBTITLE_FONT_SIZE  = int(os.getenv("SUBTITLE_FONT_SIZE",  20))
SUBTITLE_FONT_COLOR = os.getenv("SUBTITLE_FONT_COLOR",     "white")
SUBTITLE_BOX_COLOR  = os.getenv("SUBTITLE_BOX_COLOR",      "0x000000AA")

# ── Clipping Strategy ──────────────────────────────────────────────────────
# Berapa klip yang dihasilkan per jam durasi video
# Video 60 menit × 15/jam = target 15 klip
CLIPS_PER_HOUR  = int(os.getenv("CLIPS_PER_HOUR",    15))
MIN_CLIPS       = int(os.getenv("MIN_CLIPS",           5))   # Minimum output
MAX_CLIPS       = int(os.getenv("MAX_CLIPS",          50))   # Batas atas output

# Chunking: bagi transkrip per N menit untuk video panjang
CHUNK_MINUTES   = float(os.getenv("CHUNK_MINUTES",  10.0))  # Ukuran chunk (menit)
OVERLAP_SECONDS = float(os.getenv("OVERLAP_SECONDS", 60.0)) # Overlap antar chunk