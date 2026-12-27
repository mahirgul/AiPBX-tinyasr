# AiPBX-tinyasr

Standalone, zero-dependency **GPL-3.0-or-later** local Speech-to-Text (ASR)
worker and CLI binary (`aipbx-tinyasr`) wrapping
[`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr)
([`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR))
for **AiPBX**.

## Why a separate repository and process?

- **AiPBX core** is licensed under **MIT**.
- **TinyASR** (inference library and INT4 models) is licensed under **GPL-3.0-or-later**.
- Just like `AiPBX-g729` and `espeak-ng`, `aipbx-tinyasr` is built, released,
  and executed as an independent OS process communicating strictly over
  stdin/stdout newline-delimited JSON (NDJSON). No MIT code links against
  GPL code.

## Features

- **Zero third-party Rust crates** — pure `std` + vendored `tinyasr`
  (`#![forbid(unsafe_code)]` in wrapper code, `#![deny(unsafe_code)]` in `tinyasr`).
- **Tiny footprint** — ~1.6 MB stripped binary, ~30–38 MiB per model bundle,
  ~55–80 MB RAM loaded in memory.
- **Native telephony audio support** — parses 8/16/24/48 kHz mono/stereo WAV
  (PCM16, G.711 μ-law, G.711 A-law) and resamples to 16 kHz mono float32
  without needing `ffmpeg` or `sox`.
- **Two modes:**
  1. `aipbx-tinyasr worker --vad <silero_vad.onnx> [--para <tinypar.tpar>] [--lid <tinylid.bin>] [--threads N]`
     — persistent NDJSON worker keeping loaded `.tzf` models hot in memory for
     sub-second voice turns, voicemail transcription, and call analysis.
  2. `aipbx-tinyasr transcribe --model <model.tzf> --vad <silero_vad.onnx> [--para <tinypar.tpar>] --lang <code> [--beam 4] [--threads N] [--phrases a,b] <audio.wav>`
     — one-shot CLI transcription printing JSON to stdout.

## Measured CPU Performance (Intel i7-7700, no GPU)

| Test Audio | Threads | Load Time | Latency | Speed | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Turkish 8 kHz G.711 μ-law (7.68 s) | 2 | 234 ms | 314 ms | 24.5× RT | 72.5 MB |
| Turkish 8 kHz G.711 μ-law (7.68 s) | 4 | 236 ms | 261 ms | 29.4× RT | 79.3 MB |
| English 8 kHz Asterisk prompt (73.35 s) | 2 | 237 ms | 2.45 s | 29.9× RT | 106.3 MB |
| English 8 kHz Asterisk prompt (73.35 s) | 4 | 242 ms | 1.85 s | 39.6× RT | 120.7 MB |

## Building & Testing

```bash
cargo test
cargo build --release
```

## License

Licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`).
See [LICENSE](LICENSE) and [NOTICE](NOTICE).
