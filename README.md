# CookLLM Converter

Standalone, optional Windows x64 unified converter runtime bundle for [CookLLM](https://github.com/Crvesoft/CookLLM) to convert compatible GGUF models offline into:

- **NInfer v3 (`.ninfer`)**: Qwen4 MoE (`Qwen4-35B-A3B` / `Qwen3.8-Flash-Next`) & Qwen3.5 / 3.6 / 3.8 Dense
- **Basalt (`.basalt`)**: Qwen4 (`qwen4exp`), DeepSeek-V4.1-Flash (`deepseek41`), Hy4-flash (`hy_v4_flash`), GLM-5.3-Flash (`glm5-next`), Inkling 2 (`inkling2_loop`)

Both converters share a single embedded Python runtime, keeping the bundle compact while decoupling Python/PyTorch dependencies from the main CookLLM desktop installer.

## What Is Included in Each Release (`cookllm-converter-win-x64.zip`)

- **Shared Embedded Python 3.11.9 (Windows x64)** with CPU-only `torch`, `numpy`, `gguf`, `safetensors`, and `regex`
- **Upstream NInfer Converter**: `iamwavecut/ninfer-all` (pinned commit `7ca9e87`) + `cookllm_dense_gguf.py` + `cookllm_convert.py`
- **Upstream Basalt Converter**: `jesdga95/basalt` (pinned commit `4d9388d`, v0.7.3+) under `basalt/tools/` + `cookllm_convert_basalt.py`

## Usage

### In CookLLM (Recommended)

Open **Lab → Model Format Converter** and download/update the unified bundle directly from GitHub Releases (`Crvesoft/cookllm-converter`).

### Local Build

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-converter-bundle.ps1 -Version "v1.2.0"
```

Artifacts are written to `dist-converter/`:
- `cookllm-converter-win-x64.zip`
- `cookllm-converter-win-x64.zip.sha256`

### Automated GitHub Release

Push a `v*` tag (e.g., `v1.2.0`) or manually run the **Build & Release CookLLM Converter Bundle** GitHub Actions workflow.

## Upstream Credits

- [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all)
- [jesdga95/basalt](https://github.com/jesdga95/basalt)
- [kvmem/kvmem](https://github.com/kvmem/kvmem)
