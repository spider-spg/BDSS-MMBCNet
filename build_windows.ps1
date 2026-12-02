$ErrorActionPreference = 'Stop'

$root = $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$spec = Join-Path $root 'MMBCNet.spec'
$stagingRelease = Join-Path $root 'build\release-staging'
$stagingDist = Join-Path $stagingRelease 'dist'
$stagingWork = Join-Path $stagingRelease 'work'
$stagedApp = Join-Path $stagingDist 'MMBCNet'
$releaseApp = Join-Path $root 'release\MMBCNet'

if (-not (Test-Path $python)) {
    throw "Project Python environment not found at $python. Create .venv and install the project dependencies first."
}
if (-not (Test-Path (Join-Path $root 'Frozen92.16.keras')) -or
    -not (Test-Path (Join-Path $root 'phase2-epoch=09-val_auc=0.9036.ckpt'))) {
    throw 'Required MMBCNet model files are missing.'
}
if (-not (Test-Path (Join-Path $root '.venv\Lib\site-packages\PyInstaller'))) {
    throw "A packaging dependency is missing. Install dependencies with: & $python -m pip install -r requirements-build.txt"
}
if (-not (Test-Path (Join-Path $root '.venv\Lib\site-packages\webview'))) {
    throw "A packaging dependency is missing. Install dependencies with: & $python -m pip install -r requirements-build.txt"
}
& $python -c "import PySide6.QtWebEngineWidgets, qtpy"
if ($LASTEXITCODE -ne 0) {
    throw "Qt WebEngine dependencies are missing. Install dependencies with: & $python -m pip install -r requirements-build.txt"
}

Push-Location $root
try {
    npm run build
    if ($LASTEXITCODE -ne 0) {
        throw 'Frontend build failed.'
    }

    if (Test-Path $stagingRelease) {
        Remove-Item -LiteralPath $stagingRelease -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $stagingRelease | Out-Null

    & $python -m PyInstaller --noconfirm --clean `
        --distpath $stagingDist `
        --workpath $stagingWork `
        $spec
    if ($LASTEXITCODE -ne 0) {
        throw 'Windows executable packaging failed.'
    }

    if (-not (Test-Path (Join-Path $stagedApp 'MMBCNet.exe'))) {
        throw "Expected packaged executable not found: $(Join-Path $stagedApp 'MMBCNet.exe')"
    }
    if (Get-ChildItem $stagedApp -Recurse -Filter 'MicrosoftEdgeWebView2RuntimeInstallerX64.exe') {
        throw 'Staged package still contains the WebView2 installer.'
    }

    $previousApp = Join-Path $stagingRelease 'previous-MMBCNet'
    if (Test-Path $previousApp) {
        Remove-Item -LiteralPath $previousApp -Recurse -Force
    }
    if (Test-Path $releaseApp) {
        Move-Item -LiteralPath $releaseApp -Destination $previousApp
    }
    try {
        New-Item -ItemType Directory -Force -Path (Split-Path $releaseApp) | Out-Null
        Move-Item -LiteralPath $stagedApp -Destination $releaseApp
    }
    catch {
        if (Test-Path $previousApp) {
            Move-Item -LiteralPath $previousApp -Destination $releaseApp
        }
        throw
    }
    if (Test-Path $previousApp) {
        Remove-Item -LiteralPath $previousApp -Recurse -Force
    }
    Write-Host "Created $releaseApp\MMBCNet.exe"
    Remove-Item -LiteralPath $stagingRelease -Recurse -Force
}
finally {
    Pop-Location
}
