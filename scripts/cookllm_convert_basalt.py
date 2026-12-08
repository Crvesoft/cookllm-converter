#!/usr/bin/env python3
"""CookLLM unified Basalt (.basalt) converter wrapper.

Invokes the bundled upstream `jesdga95/basalt` `tools/convert/convert.py` in an
isolated child process (so Windows multiprocessing.Pool works reliably),
expands split GGUF shards + optional standalone N-gram/Engram shards, optionally
attaches a DFlash 2 (`--dflash2`) or DFly 2 (`--dfly`) speculative drafter
directly into the resulting `.basalt` pack, emits structured `[COOKLLM_PROGRESS]`
updates on stdout, and surfaces clear `[COOKLLM_ERROR]` diagnostics on stderr.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import types
import uuid
from pathlib import Path

BUNDLE_ROOT = Path(__file__).resolve().parent
BASALT_TOOLS = BUNDLE_ROOT / "basalt" / "tools"
BASALT_CONVERT_PY = BASALT_TOOLS / "convert" / "convert.py"

if str(BASALT_TOOLS) not in sys.path:
    sys.path.insert(0, str(BASALT_TOOLS))

SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
SECTION_REPORT_RE = re.compile(r"^\s{2}(\S+)\s+([0-9.]+)\s+GiB\s+")

SECTION_PROGRESS: list[tuple[str, int, str]] = [
    ("tokenizer/", 16, "正在写入分词器与对话模板..."),
    ("dense.index", 28, "已写入稠密张量索引"),
    ("dense", 26, "已写入稠密张量分区"),
    ("experts.layout", 60, "已写入专家路由布局"),
    ("experts", 58, "已写入 MoE 专家权重分区"),
    ("gguf", 82, "已写入主体量化张量分区"),
    ("engram", 86, "已写入 Engram / N-gram 嵌入表"),
    ("mtp/", 88, "已写入原生 MTP 投机层"),
    ("hc8", 90, "已生成 Hyper-Connection 量化表"),
    ("vision/", 92, "已打包视觉投影模型"),
    ("dspark/", 93, "已打包 DSpark 投机草稿"),
    ("dfly", 93, "已打包 DFly 投机草稿"),
    ("dflash2", 93, "已打包 DFlash 2 投机草稿"),
    ("meta", 94, "正在写入元数据与校验摘要..."),
]


def emit_progress(phase: str, percent: int, current: int = 0, total: int = 0, message: str = "") -> None:
    payload = {
        "phase": phase,
        "percent": max(0, min(100, int(percent))),
        "current": int(current),
        "total": int(total),
        "message": message,
    }
    print(f"[COOKLLM_PROGRESS] {json.dumps(payload, ensure_ascii=False)}", flush=True)


def die(msg: str) -> None:
    print(f"[COOKLLM_ERROR] {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def _gguf_has_ngram_table(path: Path) -> bool:
    try:
        from gguf_reader import GGUFFile
        g = GGUFFile(path)
        return any(
            t.name in ("per_layer_token_embd.weight", "engram.weight")
            or "per_layer_token_embd" in t.name
            for t in g.tensors
        )
    except Exception:
        return False


def _same_file_safe(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a.resolve() == b.resolve()


def resolve_gguf_inputs(gguf_args: list[str], ngram_arg: str | None) -> list[Path]:
    raw_paths = [Path(p).resolve() for p in gguf_args if p and p.strip()]
    if not raw_paths:
        die("未指定源 GGUF 文件")
    for p in raw_paths:
        if not p.is_file():
            die(f"找不到源 GGUF 文件：{p}")

    resolved: list[Path] = []

    def add_unique(p: Path) -> None:
        rp = p.resolve()
        if not any(_same_file_safe(rp, existing) for existing in resolved):
            resolved.append(rp)

    if len(raw_paths) == 1:
        first = raw_paths[0]
        m = SHARD_RE.match(first.name)
        if m:
            prefix, _cur, total_s = m.group(1), int(m.group(2)), int(m.group(3))
            for idx in range(1, total_s + 1):
                cand = first.with_name(f"{prefix}-{idx:05d}-of-{total_s:05d}.gguf")
                if cand.is_file():
                    add_unique(cand)
        if not resolved:
            add_unique(first)
    else:
        for p in raw_paths:
            add_unique(p)

    if ngram_arg and ngram_arg.strip():
        ngram_path = Path(ngram_arg.strip()).resolve()
        if not ngram_path.is_file():
            die(f"找不到 N-gram / Engram 嵌入表文件：{ngram_path}")
        if not any(_same_file_safe(ngram_path, existing) for existing in resolved):
            # 若自动展开的分卷中已包含单独承载 N-gram 表的尾卷（例如硬链接的 00002-of-00002.gguf），
            # 用用户显式指定的 ngram_path 替换之，避免把 N-gram 表重复传成第 3 个分卷导致 split.count 校验失败。
            replaced = False
            for idx in range(len(resolved) - 1, 0, -1):
                if _gguf_has_ngram_table(resolved[idx]):
                    resolved[idx] = ngram_path
                    replaced = True
                    break
            if not replaced:
                resolved.append(ngram_path)

    return resolved


def resolve_dflash2_dir(raw: str) -> Path:
    p = Path(raw.strip()).resolve()
    if p.is_file():
        p = p.parent
    if not p.is_dir():
        die(f"找不到 DFlash 2 草稿目录：{p}")
    if not (p / "config.json").is_file() or not (p / "model.safetensors").is_file():
        die(f"DFlash 2 草稿目录缺少 config.json 或 model.safetensors：{p}")
    return p


def detect_architecture(first_gguf: Path) -> str:
    try:
        from gguf_reader import GGUFFile
        arch = GGUFFile(first_gguf).metadata.get("general.architecture")
        return str(arch or "").strip()
    except Exception as exc:
        die(f"读取 GGUF 文件头失败：{exc}")
        return ""


def parse_section_progress(line: str, current_pct: int, cap_pct: int) -> tuple[int, str] | None:
    m = SECTION_REPORT_RE.match(line)
    if not m:
        return None
    sec_name = m.group(1)
    size_gib = m.group(2)
    for prefix, pct, label in SECTION_PROGRESS:
        if sec_name == prefix or (prefix.endswith("/") and sec_name.startswith(prefix)):
            return max(current_pct, min(cap_pct, pct)), f"{label} ({sec_name}, {size_gib} GiB)"
    return max(current_pct, min(cap_pct, current_pct + 1)), f"已写入分区 {sec_name} ({size_gib} GiB)"


def run_child(cmd: list[str], env: dict[str, str], on_stdout=None) -> tuple[int, list[str]]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(BUNDLE_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )

    def _forward_term(_signum, _frame):
        try:
            proc.terminate()
        except Exception:
            pass

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _forward_term)
        except Exception:
            pass

    stderr_lines: list[str] = []

    def _read_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stripped = line.rstrip("\r\n")
            if stripped:
                stderr_lines.append(stripped)
                if len(stderr_lines) > 40:
                    stderr_lines.pop(0)
                print(stripped, file=sys.stderr, flush=True)

    err_thread = threading.Thread(target=_read_stderr, daemon=True)
    err_thread.start()

    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\r\n")
        if line:
            print(line, flush=True)
        if on_stdout is not None:
            on_stdout(line)

    ret = proc.wait()
    err_thread.join(timeout=5)
    return ret, stderr_lines


def extract_error(stderr_lines: list[str], ret: int, fallback_prefix: str) -> str:
    for l in reversed(stderr_lines):
        if l.startswith("convert:"):
            return l[len("convert:"):].strip()
    for l in reversed(stderr_lines):
        if not l.startswith("WARNING:"):
            return l
    return f"{fallback_prefix}（退出码 {ret}）"


QWEN4_NATIVE_PROJ_SUFFIXES = (
    ".attn_qkv.weight",
    ".attn_gate.weight",
    ".ssm_out.weight",
    ".attn_q.weight",
    ".attn_k.weight",
    ".attn_v.weight",
    ".attn_output.weight",
    ".ffn_gate_shexp.weight",
    ".ffn_up_shexp.weight",
    ".ffn_down_shexp.weight",
    ".ffn_gate.weight",
    ".ffn_up.weight",
    ".ffn_down.weight",
)


def run_basalt_child_with_q8_compat(basalt_argv: list[str]) -> None:
    """Run upstream basalt `convert.py` in-process inside a child worker, quantizing
    unquantized (BF16/F16/F32) qwen4exp attention/FFN projection weights (e.g.
    ISTA-DASLab GSQ-RCO BF16 attn_k/attn_v) to Q8_0 so Basalt's native MMVQ &
    verify CUDA graphs can load the resulting `.basalt` pack."""
    convert_dir = BASALT_TOOLS / "convert"
    for p in (str(convert_dir), str(BASALT_TOOLS)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import numpy as np  # noqa: E402
    import arch.qwen4exp as qwen4exp_mod  # noqa: E402
    import convert as basalt_convert  # noqa: E402
    import model_sections as S  # noqa: E402

    orig_split_source = qwen4exp_mod.Qwen4Exp.split_source

    with tempfile.TemporaryDirectory(prefix="cookllm-basalt-q8-") as tmp_dir:
        side_path = Path(tmp_dir) / "cookllm_proj_q8_0.bin"

        def patched_split_source(self, model, kv):
            orig_split_source(self, model, kv)
            targets: list[str] = []
            for name, (_g, t, _p) in model.where.items():
                if not name.startswith("blk.") or not name.endswith(QWEN4_NATIVE_PROJ_SUFFIXES):
                    continue
                if t.type_name not in ("BF16", "F16", "F32"):
                    continue
                if len(t.shape) != 2 or t.shape[0] <= 0 or (t.shape[0] % 32) != 0:
                    continue
                targets.append(name)

            if not targets:
                return

            targets.sort()
            side_g = types.SimpleNamespace(data_start=0, metadata={}, tensors=[])
            offset = 0
            converted = 0
            with side_path.open("wb") as fh:
                for name in targets:
                    _g, t, _p = model.where[name]
                    raw = model.bytes(name)
                    values = S._dequantize(raw, t.type_name)
                    if not np.isfinite(values).all():
                        raise S.ConvertError(f"{name}: non-finite values cannot be quantized to Q8_0")
                    q8_bytes = S.q8_0(values)
                    new_t = dataclasses.replace(t, type_id=8, type_name="Q8_0", offset=offset)
                    expected = new_t.expected_bytes()
                    if expected is None or len(q8_bytes) != expected:
                        raise S.ConvertError(
                            f"{name}: Q8_0 byte size mismatch (got {len(q8_bytes)}, expected {expected})"
                        )
                    fh.write(q8_bytes)
                    offset += len(q8_bytes)
                    pad = (-offset) % 32
                    if pad:
                        fh.write(b"\x00" * pad)
                        offset += pad
                    model.where[name] = (side_g, new_t, side_path)
                    converted += 1

            model.paths.append(side_path)
            model.files.append(side_g)
            print(
                f"note: quantized {converted} unquantized (BF16/F16/F32) projection tensors to Q8_0 "
                f"(--quantize-bf16-proj-q8)",
                flush=True,
            )

        qwen4exp_mod.Qwen4Exp.split_source = patched_split_source
        sys.argv = [str(BASALT_CONVERT_PY), *basalt_argv]
        basalt_convert.main()


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--_basalt-child-q8":
        run_basalt_child_with_q8_compat(sys.argv[2:])
        return

    ap = argparse.ArgumentParser(description="CookLLM GGUF -> Basalt (.basalt) converter wrapper")
    ap.add_argument("--gguf", action="append", required=True, help="Source GGUF shard(s)")
    ap.add_argument("--out", required=True, help="Target .basalt output path")
    ap.add_argument("--ngram", default="", help="Optional standalone N-gram / Engram GGUF shard")
    ap.add_argument("--mmproj", default="", help="Optional vision projector GGUF (mmproj)")
    ap.add_argument("--no-vision", action="store_true", help="Omit vision projector section")
    ap.add_argument("--sections-from", default="", help="Optional BASE.basalt to reuse vision/drafter/engram sections")
    ap.add_argument("--hf-dir", default="", help="Optional HF directory with config.json and LICENSE (hy_v4_flash)")
    ap.add_argument("--dspark", default="", help="Optional DSpark drafter GGUF (deepseek41)")
    ap.add_argument("--dflash2", default="", help="Optional DFlash 2 drafter directory (qwen4exp)")
    ap.add_argument("--dfly", default="", help="Optional DFly 2 drafter safetensors file (hy_v4_flash)")
    ap.add_argument("--name", default="", help="Display name stored in pack metadata")
    ap.add_argument("--compat-bf16", action="store_true", help="Convert non-native small projections to BF16")
    ap.add_argument(
        "--quantize-bf16-proj-q8",
        action="store_true",
        help="Quantize unquantized (BF16/F16/F32) qwen4exp attention/FFN projections to Q8_0 for Basalt NativeDense compatibility",
    )
    ap.add_argument("--force", action="store_true", help="Overwrite existing output file")
    args = ap.parse_args()

    if not BASALT_CONVERT_PY.is_file():
        die(f"转换整合包缺少 Basalt 转换脚本：{BASALT_CONVERT_PY}")

    gguf_inputs = resolve_gguf_inputs(args.gguf, args.ngram)
    out_path = Path(args.out).resolve()
    if out_path.exists() and not args.force:
        die(f"输出文件已存在：{out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    emit_progress("prepare", 3, 0, 0, "正在校验 GGUF 架构与分卷...")
    src_arch = detect_architecture(gguf_inputs[0])
    arch_lower = src_arch.lower()
    supported_gguf_archs = {"qwen4exp", "deepseek41", "hy_v4_flash", "glm5-next", "inkling2_loop", "inkling2"}
    if arch_lower not in supported_gguf_archs:
        die(
            f"Basalt GGUF 转换暂不支持架构「{src_arch or '未知'}」"
            f"（当前支持 qwen4exp / deepseek41 / hy_v4_flash / glm5-next / inkling2_loop）"
        )

    sections_from = args.sections_from.strip()
    mmproj = args.mmproj.strip()
    hf_dir = args.hf_dir.strip()
    dspark = args.dspark.strip()
    dflash2_dir: Path | None = None
    dfly_path: Path | None = None

    if not sections_from:
        if args.dflash2.strip() and arch_lower == "qwen4exp":
            dflash2_dir = resolve_dflash2_dir(args.dflash2)
        if args.dfly.strip() and arch_lower == "hy_v4_flash":
            dfly_path = Path(args.dfly.strip()).resolve()
            if not dfly_path.is_file():
                die(f"找不到 DFly 2 草稿权重文件：{dfly_path}")

    use_q8_compat = bool(args.quantize_bf16_proj_q8 and arch_lower == "qwen4exp")
    if use_q8_compat:
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--_basalt-child-q8"]
    else:
        cmd = [sys.executable, "-u", str(BASALT_CONVERT_PY)]
    for p in gguf_inputs:
        cmd.extend(["--gguf", str(p)])
    cmd.extend(["--out", str(out_path)])

    if args.name.strip():
        cmd.extend(["--name", args.name.strip()])
    if args.force:
        cmd.append("--force")

    if sections_from:
        sf_path = Path(sections_from).resolve()
        if not sf_path.is_file():
            die(f"找不到复用参考包 BASE.basalt：{sf_path}")
        cmd.extend(["--sections-from", str(sf_path)])
    else:
        if mmproj:
            mm_path = Path(mmproj).resolve()
            if not mm_path.is_file():
                die(f"找不到视觉投影模型：{mm_path}")
            cmd.extend(["--mmproj", str(mm_path)])
        elif args.no_vision or arch_lower == "qwen4exp":
            cmd.append("--no-vision")
        if dspark and arch_lower == "deepseek41":
            ds_path = Path(dspark).resolve()
            if not ds_path.is_file():
                die(f"找不到 DSpark 草稿模型：{ds_path}")
            cmd.extend(["--dspark", str(ds_path)])

    if arch_lower == "hy_v4_flash":
        if not hf_dir or not Path(hf_dir).is_dir():
            die("Hy4-flash 转换需要通过 --hf-dir 提供包含 config.json 和 LICENSE 的官方仓库目录")
        cmd.extend(["--hf-dir", str(Path(hf_dir).resolve())])

    if args.compat_bf16 and arch_lower not in ("inkling2_loop", "inkling2"):
        cmd.append("--compat-bf16")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    has_post_attach = bool(dflash2_dir or dfly_path)
    main_cap = 92 if has_post_attach else 98
    last_pct = 6

    emit_progress("prepare", last_pct, 0, 0, f"启动 Basalt 转换引擎（架构 {src_arch}，共 {len(gguf_inputs)} 个分卷）...")

    def _on_main_stdout(line: str) -> None:
        nonlocal last_pct
        low = line.lower()
        if "reading the source ggufs" in low:
            last_pct = max(last_pct, 9)
            emit_progress("prepare", last_pct, 0, 0, "正在解析源 GGUF 分卷与张量表...")
        elif low.startswith("writing sections"):
            last_pct = max(last_pct, 12)
            emit_progress("convert", last_pct, 0, 0, "正在流式写入 .basalt 分区...")
        elif low.startswith("done:"):
            if has_post_attach:
                last_pct = max(last_pct, 93)
                emit_progress("finalize", last_pct, 0, 0, "主干 .basalt 打包完成，准备注入投机草稿层...")
            else:
                last_pct = 100
                emit_progress("finalize", 100, 0, 0, "Basalt 模型打包完成")
        else:
            parsed = parse_section_progress(line, last_pct, main_cap)
            if parsed is not None:
                last_pct, msg = parsed
                emit_progress("convert", last_pct, 0, 0, msg)

    ret, stderr_lines = run_child(cmd, env, _on_main_stdout)
    if ret != 0:
        die(extract_error(stderr_lines, ret, "Basalt 转换进程异常退出"))

    if not out_path.is_file():
        die(f"转换进程已结束，但未找到生成的 .basalt 文件：{out_path}")

    # Optional post-attach step: DFlash 2 (qwen4exp) or DFly 2 (hy_v4_flash)
    if dflash2_dir is not None or dfly_path is not None:
        undo_dir = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex[:8]}.undo")
        if dflash2_dir is not None:
            emit_progress("finalize", 95, 0, 0, "正在量化并注入 DFlash 2 投机草稿层...")
            attach_cmd = [
                sys.executable,
                "-u",
                str(BASALT_CONVERT_PY),
                "--drafter",
                str(dflash2_dir),
                "--into",
                str(out_path),
                "--undo-dir",
                str(undo_dir),
            ]
            label = "DFlash 2 草稿注入失败"
        else:
            emit_progress("finalize", 95, 0, 0, "正在注入 DFly 2 投机草稿层...")
            attach_cmd = [
                sys.executable,
                "-u",
                str(BASALT_CONVERT_PY),
                "--dfly",
                str(dfly_path),
                "--into",
                str(out_path),
                "--undo-dir",
                str(undo_dir),
            ]
            label = "DFly 2 草稿注入失败"

        try:
            a_ret, a_err = run_child(attach_cmd, env)
            if a_ret != 0:
                if undo_dir.exists():
                    # Roll back pack if attach failed partway
                    run_child(
                        [
                            sys.executable,
                            "-u",
                            str(BASALT_CONVERT_PY),
                            "--roll-back",
                            "--into",
                            str(out_path),
                            "--undo-dir",
                            str(undo_dir),
                        ],
                        env,
                    )
                die(extract_error(a_err, a_ret, label))
        finally:
            if undo_dir.exists():
                shutil.rmtree(undo_dir, ignore_errors=True)

        emit_progress("finalize", 100, 0, 0, "Basalt 模型及投机草稿打包完成")
    elif last_pct < 100:
        emit_progress("finalize", 100, 0, 0, "Basalt 模型打包完成")


if __name__ == "__main__":
    main()
