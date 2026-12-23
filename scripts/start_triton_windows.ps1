param(
    [ValidateRange(1, 65535)]
    [int]$HttpPort = 8005
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $HttpPort)
$listener.ExclusiveAddressUse = $true
try {
    $listener.Start()
} catch [System.Net.Sockets.SocketException] {
    throw "HTTP port $HttpPort is unavailable. Stop the existing server or use -HttpPort 8006."
} finally {
    $listener.Stop()
}

Set-Location (Split-Path -Parent $PSScriptRoot)
$project = (Get-Location).Path
$native = Join-Path $project '.venv/triton-native'
$builder = Join-Path $project '.venv/triton-builder'
$server = Join-Path $native 'tritonserver'
$dependencies = Join-Path $native 'deps'
$python = Join-Path $builder 'Scripts/python.exe'
$projectPython = Join-Path $project '.venv/Scripts/python.exe'

function Download($Url, $Destination) {
    if (!(Test-Path -LiteralPath $Destination)) {
        curl.exe --fail --location --retry 2 --output $Destination $Url
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
    }
}

if (!(Test-Path $projectPython)) { throw 'Run uv sync --locked first.' }
New-Item -ItemType Directory -Force $native, $dependencies | Out-Null

if (!(Test-Path $python)) {
    uv venv --python 3.12 $builder
}
uv pip install --python $python tensorrt-cu12==10.8.0.43 tensorrt-cu12-bindings==10.8.0.43 tensorrt-cu12-libs==10.8.0.43

if (!(Test-Path "$server/bin/tritonserver.exe")) {
    Download 'https://github.com/triton-inference-server/server/releases/download/v2.54.0/tritonserver2.54.0-win.zip' "$native/triton.zip"
    Expand-Archive "$native/triton.zip" -DestinationPath $native -Force
}

if (!(Test-Path "$server/bin/b64.dll")) {
    Download 'https://mirror.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-libb64-1.2.1-1-any.pkg.tar.zst' "$dependencies/b64.tar.zst"
    tar -xf "$dependencies/b64.tar.zst" -C $dependencies
    Copy-Item "$dependencies/ucrt64/bin/libb64.dll" "$server/bin/b64.dll"
}
if (!(Test-Path "$server/bin/libssl-3-x64.dll")) {
    Download 'https://conda.anaconda.org/conda-forge/win-64/openssl-3.5.10-hcddeb53_0.conda' "$dependencies/openssl.conda"
    tar -xf "$dependencies/openssl.conda" -C $dependencies
    $package = Get-ChildItem $dependencies -Filter 'pkg-openssl*.tar.zst' | Select-Object -First 1
    tar -xf $package.FullName -C $dependencies
    Copy-Item "$dependencies/Library/bin/libssl-3-x64.dll", "$dependencies/Library/bin/libcrypto-3-x64.dll" "$server/bin"
}
if (!(Test-Path "$server/bin/pthreadVC3.dll")) {
    uv pip install --python $python conan==2.36.0
    $env:CONAN_HOME = Join-Path $native 'conan'
    & "$builder/Scripts/conan.exe" download 'pthreads4w/3.0.0:894a08d19ba713ee9155a2a26da5d2ec7b61a783' -r conancenter
    $pthread = Get-ChildItem $env:CONAN_HOME -Recurse -Filter pthreadVC3.dll | Select-Object -First 1
    Copy-Item $pthread.FullName "$server/bin"
}
$pythonHome = & $projectPython -c 'import sys; print(sys.base_prefix)'
Copy-Item "$pythonHome/DLLs/zlib1.dll" "$server/bin"

$env:PYTHONPATH = Join-Path $project 'src'
& $projectPython -m garbage_classificator.commands action=export
& $python -c "from pathlib import Path; from garbage_classificator.engine_builder import build_engine; Path('models/triton-windows.engine').write_bytes(build_engine(Path('models/model.onnx'), 1024))"
if ($LASTEXITCODE -ne 0) { throw 'TensorRT engine build failed.' }
& $projectPython -m garbage_classificator.commands action=triton_prepare inference.engine=models/triton-windows.engine
if ($LASTEXITCODE -ne 0) { throw 'Triton repository preparation failed.' }
& "$project/.venv/Scripts/dvc.exe" add models
& "$project/.venv/Scripts/dvc.exe" push models.dvc -r model-storage

$env:PATH = "$server/bin;$builder/Lib/site-packages/tensorrt_libs;$builder/Lib/site-packages/nvidia/cuda_runtime/bin;$env:PATH"
& "$server/bin/tritonserver.exe" "--model-repository=$project/triton_model_repository" "--backend-directory=$server/backends" --http-address=127.0.0.1 "--http-port=$HttpPort" --allow-grpc=false --allow-metrics=false
