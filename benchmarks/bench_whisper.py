#!/usr/bin/env python3
"""
Simple latency/WER benchmark for Whisper via CTranslate2 (faster-whisper).

Usage:
  python benchmarks/bench_whisper.py     --model small     --compute-type int8     --audio-dir /path/to/wavs     --ext wav     --results out.csv

Requirements:
  pip install faster-whisper jiwer soundfile numpy tqdm psutil

Notes:
- This script assumes mono 16 kHz WAV/FLAC files.
- For quick tests, you can downsample with sox or ffmpeg.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from jiwer import wer
from tqdm import tqdm

try:
    import soundfile as sf
except Exception:
    raise SystemExit("Please `pip install soundfile` to load audio.")

try:
    from faster_whisper import WhisperModel
except Exception:
    raise SystemExit("Please `pip install faster-whisper` to run this benchmark.")

try:
    import psutil
except Exception:
    psutil = None  # optional

def load_audio(path, target_sr=16000):
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != target_sr:
        ratio = target_sr / sr
        x_old = np.arange(len(audio))
        x_new = np.arange(0, len(audio), 1/ratio)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
        sr = target_sr
    return audio.astype(np.float32), sr

def list_files(audio_dir, ext):
    return sorted([p for p in Path(audio_dir).glob(f"**/*.{ext}")])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    ap.add_argument("--compute-type", default="int8",
                    choices=["default", "int8", "int8_float16", "int16", "int4"])
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--ext", default="wav")
    ap.add_argument("--ref-ext", default="txt")
    ap.add_argument("--language", default="en")
    ap.add_argument("--beam-size", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--results", default="results.csv")
    args = ap.parse_args()

    files = list_files(args.audio_dir, args.ext)
    if not files:
        raise SystemExit(f"No .{args.ext} files in {args.audio_dir}")

    print(f"Loading model: {args.model} [{args.compute_type}] on {args.device}")
    t0 = time.time()
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    model_load_s = time.time() - t0

    rows, latencies, wers = [], [], []

    for audio_path in tqdm(files, desc="Transcribing"):
        ref_path = audio_path.with_suffix(f".{args.ref_ext}")
        ref_text = ref_path.read_text().strip() if ref_path.exists() else ""

        audio, _ = load_audio(audio_path)
        start = time.time()
        segments, info = model.transcribe(audio, language=args.language, beam_size=args.beam_size)
        text = " ".join([s.text for s in segments]).strip()
        elapsed = time.time() - start
        latencies.append(elapsed)

        sample_wer = wer(ref_text.lower(), text.lower()) if ref_text else None
        if sample_wer is not None:
            wers.append(sample_wer)

        rows.append({
            "file": str(audio_path),
            "seconds": len(audio) / 16000.0,
            "latency_s": round(elapsed, 3),
            "rtf": round(elapsed / max(1e-5, len(audio) / 16000.0), 3),
            "wer": round(sample_wer, 4) if sample_wer is not None else "",
        })

    ram_gb = round(psutil.virtual_memory().used / (1024**3), 2) if psutil else None
    p50, p95 = np.percentile(latencies, 50), np.percentile(latencies, 95)
    mean_wer = np.mean(wers) if wers else None

    print("\n=== Summary ===")
    print(f"Model load: {model_load_s:.2f}s, Files: {len(files)}")
    print(f"Latency p50: {p50:.3f}s, p95: {p95:.3f}s")
    if mean_wer is not None:
        print(f"Average WER: {mean_wer:.3f}")
    if ram_gb is not None:
        print(f"Approx RAM used: {ram_gb} GB")

    out = Path(args.results)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved per-file results to {out.resolve()}")

if __name__ == "__main__":
    main()
