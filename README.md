# CookLLM NInfer Converter

Standalone, optional Windows x64 runtime bundle for [CookLLM](https://github.com/Crvesoft/CookLLM) to convert compatible **Qwen Dense GGUF** models into **NInfer v3 (`.ninfer`)** artifacts offline.

This repository keeps Python / PyTorch dependencies decoupled from the main CookLLM desktop installer so CookLLM remains lightweight while supporting one-click in-app bundle downloads from GitHub Releases.

## What Is Included in Each Release (`cookllm-ninfer-converter-win-x64.zip`)

- **Embedded Python 3.11.9 (Windows x64)** with CPU-only `torch`, `numpy`, `gguf`, and `safetensors`
- **Upstream NInfer Converter**: `iamwavecut/ninfer-all` (pinned commit) with `kvmem/kvmem` dense GGUF geometry & recipe patches applied (`tools/artifact`, `tools/convert`, `tools/chat_templates`)
- **CookLLM Wrapper** (`scripts/cookllm_convert.py`):
  - Handles single-file and multi-shard split GGUFs (`-00001-of-0000N` and `_00001_of_0000N`)
  - Supports external `config.json` / tokenizer files or offline reconstruction from GGUF KV metadata
  - Streams structured `[COOKLLM_PROGRESS]` updates to CookLLM and stages output atomically

## Usage

### In CookLLM (Recommended)

Open any compatible Qwen Dense `.gguf` model's context menu -> **Convert to NInfer (.ninfer)** -> **Download from GitHub**.

### Local Build

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-ninfer-converter-bundle.ps1 -Version "v1.0.0"
```

Artifacts are written to `dist-converter/`:
- `cookllm-ninfer-converter-win-x64.zip`
- `cookllm-ninfer-converter-win-x64.zip.sha256`

### Automated GitHub Release

Push a `v*` tag (e.g., `v1.0.0`) or manually run the **Build & Release NInfer Converter Bundle** GitHub Actions workflow.

## Upstream Credits

- [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all)
- [kvmem/kvmem](https://github.com/kvmem/kvmem) (`backends/patches/ninfer-converter-2026-11-25.patch`)
- [Ryan-gsq/ninfer-16g-5070ti-5080-5090-qwen3.8-27b-gsq-rco](https://github.com/Ryan-gsq/ninfer-16g-5070ti-5080-5090-qwen3.8-27b-gsq-rco)
