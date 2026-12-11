<#
.SYNOPSIS
  Build the standalone Windows x64 unified CookLLM converter bundle (`cookllm-converter-win-x64.zip`)
  supporting both GGUF -> NInfer v3 (`.ninfer`) and GGUF -> Basalt (`.basalt`) offline conversion,
  hosted in `Crvesoft/cookllm-converter`.

.DESCRIPTION
  Downloads & bundles:
    1. Official Python 3.11.9 Windows embeddable x64 zip + get-pip.py
    2. Shared CPU-only PyTorch (`torch`), `numpy`, `gguf`, `safetensors`, and `regex` wheels
    3. `iamwavecut/ninfer-all` (pinned commit `7ca9e879ab27ce3bc2067d202ec1e0bc444c4f18`,
       supporting Qwen4-35B-A3B MoE `qwen4_gguf` and Qwen3.5/3.6/3.8 Dense)
    4. `jesdga95/basalt` (pinned commit `4d9388dd5d26d604ef332b501b14eac6a0515874`, v0.7.3+,
       supporting GGUF -> `.basalt` for `qwen4exp`, `deepseek41`, `hy_v4_flash`, `glm5-next`, `inkling2`)
    5. CookLLM wrappers: `cookllm_convert.py`, `cookllm_dense_gguf.py`, and `cookllm_convert_basalt.py`

  Outputs in `-OutDir` (default `.\dist-converter`):
    - `cookllm-converter-win-x64.zip`
    - `cookllm-converter-win-x64.zip.sha256`
#>
param(
  [string]$Version = "v1.2.4",
  [string]$OutDir = ".\dist-converter",
  [string]$PythonVersion = "3.11.9",
  [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cpu"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$NinferAllCommit = "7ca9e879ab27ce3bc2067d202ec1e0bc444c4f18"
$NinferAllRepo = "https://github.com/iamwavecut/ninfer-all.git"
$BasaltCommit = "4d9388dd5d26d604ef332b501b14eac6a0515874"
$BasaltRepo = "https://github.com/jesdga95/basalt.git"
$PythonEmbedUrl = "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip"
$GetPipUrl = "https://bootstrap.pypa.io/get-pip.py"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$WrapperSrc = Join-Path $ScriptDir "cookllm_convert.py"
$DenseRecipeSrc = Join-Path $ScriptDir "cookllm_dense_gguf.py"
$BasaltWrapperSrc = Join-Path $ScriptDir "cookllm_convert_basalt.py"
foreach ($req in @($WrapperSrc, $DenseRecipeSrc, $BasaltWrapperSrc)) {
  if (!(Test-Path $req)) {
    throw "Missing $req"
  }
}

$OutAbs = [System.IO.Path]::GetFullPath($OutDir)
$WorkDir = Join-Path $OutAbs "_work"
$StageDir = Join-Path $WorkDir "bundle"
$PyDir = Join-Path $StageDir "python"
$ToolsDest = Join-Path $StageDir "tools"
$BasaltDest = Join-Path $StageDir "basalt"
$BasaltToolsDest = Join-Path $BasaltDest "tools"

if (Test-Path $WorkDir) { Remove-Item -Recurse -Force $WorkDir }
New-Item -ItemType Directory -Force -Path $OutAbs, $WorkDir, $StageDir, $PyDir, $ToolsDest, $BasaltToolsDest | Out-Null

Write-Host "[1/6] Downloading Python $PythonVersion embeddable zip..."
$PyZip = Join-Path $WorkDir "python-embed.zip"
Invoke-WebRequest -Uri $PythonEmbedUrl -OutFile $PyZip
Expand-Archive -Path $PyZip -DestinationPath $PyDir -Force

# Enable site-packages & bundle root imports in embeddable Python
$PthFile = Get-ChildItem -Path $PyDir -Filter "python*._pth" | Select-Object -First 1
if (!$PthFile) { throw "Could not find python*._pth in $PyDir" }
$PthLines = Get-Content $PthFile.FullName | Where-Object { $_ -notmatch "^\s*#\s*import site" }
$PthLines += "Lib\site-packages"
$PthLines += ".."
$PthLines += "import site"
Set-Content -Path $PthFile.FullName -Value $PthLines -Encoding ASCII

$PyExe = Join-Path $PyDir "python.exe"
$GetPip = Join-Path $WorkDir "get-pip.py"
Invoke-WebRequest -Uri $GetPipUrl -OutFile $GetPip

Write-Host "[2/6] Bootstrapping pip and installing torch (CPU), numpy, gguf, safetensors, regex..."
& $PyExe $GetPip --no-warn-script-location
if ($LASTEXITCODE -ne 0) { throw "get-pip failed" }

& $PyExe -m pip install --no-cache-dir --no-warn-script-location --prefer-binary `
  --index-url $TorchIndexUrl --extra-index-url "https://pypi.org/simple" `
  torch numpy gguf safetensors regex
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

# Trim unnecessary heavy files (tests, pip cache, __pycache__) to keep bundle compact
Get-ChildItem -Path $PyDir -Recurse -Include "__pycache__" -Directory | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem -Path (Join-Path $PyDir "Lib\site-packages\torch") -Include "test", "include" -Directory -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "[3/6] Fetching iamwavecut/ninfer-all @ $NinferAllCommit..."
$RepoClone = Join-Path $WorkDir "ninfer-all"
git init $RepoClone | Out-Null
Push-Location $RepoClone
try {
  git remote add origin $NinferAllRepo
  git fetch --depth 1 origin $NinferAllCommit
  git checkout FETCH_HEAD
} finally {
  Pop-Location
}

Write-Host "[4/6] Fetching jesdga95/basalt @ $BasaltCommit..."
$BasaltClone = Join-Path $WorkDir "basalt"
git init $BasaltClone | Out-Null
Push-Location $BasaltClone
try {
  git remote add origin $BasaltRepo
  git fetch --depth 1 origin $BasaltCommit
  git checkout FETCH_HEAD
} finally {
  Pop-Location
}

Write-Host "[5/6] Staging NInfer tools/, Basalt basalt/tools/, wrappers, and manifest..."
# --- NInfer upstream scripts ---
Copy-Item -Recurse -Force (Join-Path $RepoClone "tools\artifact") (Join-Path $ToolsDest "artifact")
Copy-Item -Recurse -Force (Join-Path $RepoClone "tools\convert") (Join-Path $ToolsDest "convert")
Copy-Item -Recurse -Force (Join-Path $RepoClone "tools\chat_templates") (Join-Path $ToolsDest "chat_templates")
$FreqSrcDir = Join-Path $RepoClone "tools\freq_corpus\fixtures\ranking"
if (Test-Path $FreqSrcDir) {
  $FreqDestDir = Join-Path $ToolsDest "freq_corpus\fixtures\ranking"
  New-Item -ItemType Directory -Force -Path $FreqDestDir | Out-Null
  $TrainCounts = Join-Path $FreqSrcDir "ranking.train.counts.i64"
  if (Test-Path $TrainCounts) {
    Copy-Item -Force $TrainCounts (Join-Path $FreqDestDir "ranking.train.counts.i64")
  }
  Get-ChildItem -Path $FreqSrcDir -Filter "*.json" -File | ForEach-Object {
    Copy-Item -Force $_.FullName (Join-Path $FreqDestDir $_.Name)
  }
}
New-Item -ItemType File -Force -Path (Join-Path $ToolsDest "__init__.py") | Out-Null

# --- Basalt upstream converter scripts ---
foreach ($toolPy in @("model_file.py", "gguf_reader.py", "gguf_writer.py", "ggufq.py", "tokenizer.py")) {
  $srcPy = Join-Path $BasaltClone "tools\$toolPy"
  if (!(Test-Path $srcPy)) { throw "Missing basalt tool file: $srcPy" }
  Copy-Item -Force $srcPy (Join-Path $BasaltToolsDest $toolPy)
}
$BasaltConvertDest = Join-Path $BasaltToolsDest "convert"
New-Item -ItemType Directory -Force -Path $BasaltConvertDest | Out-Null
Copy-Item -Recurse -Force (Join-Path $BasaltClone "tools\convert\arch") (Join-Path $BasaltConvertDest "arch")
Get-ChildItem -Path (Join-Path $BasaltClone "tools\convert") -File | Where-Object {
  $_.Name -notlike "test_*" -and $_.Extension -in @(".py", ".txt")
} | ForEach-Object {
  Copy-Item -Force $_.FullName (Join-Path $BasaltConvertDest $_.Name)
}
$BasaltDraftVocabSrc = Join-Path $BasaltClone "data\draft-vocab"
if (Test-Path $BasaltDraftVocabSrc) {
  $BasaltDraftVocabDest = Join-Path $BasaltDest "data\draft-vocab"
  New-Item -ItemType Directory -Force -Path $BasaltDraftVocabDest | Out-Null
  Copy-Item -Recurse -Force (Join-Path $BasaltDraftVocabSrc "*") $BasaltDraftVocabDest
}

# --- CookLLM wrappers ---
Copy-Item -Force $WrapperSrc (Join-Path $StageDir "cookllm_convert.py")
Copy-Item -Force $DenseRecipeSrc (Join-Path $StageDir "cookllm_dense_gguf.py")
Copy-Item -Force $BasaltWrapperSrc (Join-Path $StageDir "cookllm_convert_basalt.py")

# --- Smoke check both NInfer & Basalt converters with isolated embedded Python ---
& $PyExe (Join-Path $StageDir "cookllm_convert.py") --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw "NInfer CLI smoke check failed" }
& $PyExe (Join-Path $StageDir "cookllm_convert_basalt.py") --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Basalt CLI smoke check failed" }
& $PyExe (Join-Path $BasaltConvertDest "convert.py") --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Upstream basalt convert.py --help failed" }

& $PyExe -I -c "import sys; sys.path.insert(0, r'$StageDir'); import numpy as np, torch, gguf, safetensors.torch, regex, cookllm_dense_gguf; cookllm_dense_gguf.register(); from tools.artifact.writer import ArtifactWriter; from tools.convert import gguf_blocks, qwen4_exp_gguf, qwen4_exp_ngram, proposal, resources, __main__; assert 'qwen3_5_dense_gguf' in gguf_blocks.RECIPES; assert 'qwen3_8_27b_gguf' in gguf_blocks.RECIPES; assert 'qwen4_gguf' in qwen4_exp_gguf.RECIPES; assert proposal.DEFAULT_RANKING.is_file(); assert proposal.DEFAULT_INCLUDE.is_file(); inc = proposal.load_include('auto', proposal.DEFAULT_RANKING); assert len(inc) > 0; counts = np.fromfile(proposal.DEFAULT_RANKING, dtype='<i8', count=248320); assert counts.size == 248320; print('Verified NInfer recipes:', sorted(gguf_blocks.RECIPES), sorted(qwen4_exp_gguf.RECIPES), 'include:', len(inc))"
if ($LASTEXITCODE -ne 0) { throw "NInfer bundle import smoke check failed" }

& $PyExe -I -c "import sys; sys.path.insert(0, r'$BasaltConvertDest'); sys.path.insert(0, r'$BasaltToolsDest'); import arch, model_sections, hc8, inkling2_gguf, pack_vision, dmtp_attach, model_file, gguf_reader, gguf_writer, ggufq, tokenizer; assert arch.for_architecture('qwen4exp').name == 'qwen4exp'; assert arch.for_architecture('deepseek41').name == 'deepseek41'; assert arch.for_architecture('hy_v4_flash').name == 'hy4flash'; assert arch.for_architecture('glm5-next').name == 'glm5next'; print('Verified Basalt arches:', sorted(arch.REGISTRY))"
if ($LASTEXITCODE -ne 0) { throw "Basalt bundle import smoke check failed" }

$Manifest = @{
  version        = $Version
  platform       = "windows-x64"
  upstreamRepo   = "iamwavecut/ninfer-all"
  upstreamCommit = $NinferAllCommit
  basaltRepo     = "jesdga95/basalt"
  basaltCommit   = $BasaltCommit
  pythonVersion  = $PythonVersion
  supportsQwen4  = $true
  supportsBasalt = $true
  builtAt        = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
} | ConvertTo-Json -Depth 4
Set-Content -Path (Join-Path $StageDir "bundle-manifest.json") -Value $Manifest -Encoding UTF8

Write-Host "[6/6] Compressing bundle zip and computing SHA-256..."
$ZipName = "cookllm-converter-win-x64.zip"
$ZipPath = Join-Path $OutAbs $ZipName
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $ZipPath -CompressionLevel Optimal

$Hash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
$ShaPath = "$ZipPath.sha256"
Set-Content -Path $ShaPath -Value "$Hash  $ZipName" -Encoding ASCII

Remove-Item -Recurse -Force $WorkDir
Write-Host "Done!"
Write-Host "  Bundle: $ZipPath"
Write-Host "  SHA256: $Hash ($ShaPath)"
