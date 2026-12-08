# CookLLM NInfer Converter

Standalone, optional Windows x64 runtime bundle for [CookLLM](https://github.com/Crvesoft/CookLLM) to convert compatible **Qwen4 MoE (Qwen4-35B-A3B / Qwen3.8-Flash-Next)** and **Qwen3.5 / 3.6 / 3.8 Dense** GGUF models into **NInfer v3 (`.ninfer`)** artifacts offline.

This repository keeps Python / PyTorch dependencies decoupled from the main CookLLM desktop installer so CookLLM remains lightweight while supporting one-click in-app bundle downloads from GitHub Releases.

## What Is Included in Each Release (`cookllm-ninfer-converter-win-x64.zip`)

- **Embedded Python 3.11.9 (Windows x64)** with CPU-only `torch`, `numpy`, `gguf`, and `safetensors`
- **Upstream NInfer Converter**: `iamwavecut/ninfer-all` (pinned commit, including `qwen4_exp_gguf`, `qwen4_exp_ngram`, `gguf_blocks`) + `cookllm_dense_gguf.py` for dynamic Qwen3.5 dense sizes (0.8B–27B)
- **CookLLM Wrapper** (`scripts/cookllm_convert.py`):
  - Handles single-file and multi-shard split GGUFs (`-00001-of-0000N` and `_00001_of_0000N`)
  - Auto-routes `qwen4exp` MoE (with N-gram table, built-in/external MTP, and `mmproj` vision) and `qwen35` Dense models
  - Supports external HF `config.json` / `tokenizer-compat/` layouts or offline reconstruction from GGUF KV metadata
  - Streams structured `[COOKLLM_PROGRESS]` updates to CookLLM and stages output atomically

## Usage

### In CookLLM (Recommended)

Open **Lab → Convert to NInfer (.ninfer)** and download/update the bundle directly from GitHub Releases.

### Local Build

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-ninfer-converter-bundle.ps1 -Version "v1.1.0"
```

Artifacts are written to `dist-converter/`:
- `cookllm-ninfer-converter-win-x64.zip`
- `cookllm-ninfer-converter-win-x64.zip.sha256`

### Automated GitHub Release

Push a `v*` tag (e.g., `v1.1.0`) or manually run the **Build & Release NInfer Converter Bundle** GitHub Actions workflow.

## Upstream Credits

- [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all)
- [kvmem/kvmem](https://github.com/kvmem/kvmem)
