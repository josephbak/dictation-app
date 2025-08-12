# Dictation App (Local, Offline)

> Real‑time dictation on CPU with on‑device privacy. Whisper (CTranslate2) + VAD + optional tiny LLM formatter.

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#) [![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Windows%20%7C%20Linux-blue)](#)

## ✨ Features (MVP)
- Real‑time speech‑to‑text with punctuation and auto‑capitalization
- On‑device only (no network calls)
- Cross‑platform desktop (Tauri/Electron host)
- Export to `.txt`, `.md`, `.rtf`

## 🎯 Targets
- Latency ≤ 250 ms average segment delay (CPU)
- Accuracy ≤ 12% WER on LibriSpeech test‑clean
- Model footprint ≤ 500 MB (STT + formatter)

## 🏗️ Architecture
```
Audio → VAD → STT (Whisper small, int8/int4 via CTranslate2) → Post‑process → UI → Export
```
Optional tiny LLM formatter (3–8B quantized) rewrites sentences into clean prose.

## 📦 Project Layout (proposed)
```
/dictation-app
  /apps/desktop
  /core
    audio/       # capture, VAD (WebRTC/Silero)
    stt/         # Whisper runtime (CT2/GGML)
    format/      # punctuation + tiny LLM (optional)
    exporter/    # txt, md, rtf, docx
  /benchmarks    # latency + WER harness
  /datasets      # scripts to fetch/prepare eval sets
  /scripts       # packaging, CI, release
```

## 🔧 Quickstart (prototype - Python service)
```bash
# 1) Create env
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install deps
pip install faster-whisper sounddevice webrtcvad jiwer numpy tqdm

# 3) Run streaming demo (coming later)
python -m core.demo.stream
```

## 🧪 Benchmarks
Use `benchmarks/bench_whisper.py` to compare model sizes & quantization.
- Reports latency (p50/p95), WER/CER, RAM, and disk footprint
- Outputs a CSV and a pretty summary table

## 🔒 Privacy
All inference runs locally. Telemetry is opt‑in and redacted.

## 🗺️ Roadmap
- [ ] Audio I/O + VAD + streaming STT
- [ ] Rule‑based punctuation + paragraphing
- [ ] Desktop shell (Tauri/Electron)
- [ ] Quantization sweep (int8 → int4) + report
- [ ] Optional tiny LLM formatter integration
- [ ] Packaging & signed releases
- [ ] Blog post + demo video

## 📄 License
MIT
