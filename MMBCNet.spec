# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files


ROOT = Path(SPECPATH)
datas = [
    (str(ROOT / "Frozen92.16.keras"), "."),
    (str(ROOT / "phase2-epoch=09-val_auc=0.9036.ckpt"), "."),
    (str(ROOT / "dist"), "web"),
    (str(ROOT / "desktop_splash.html"), "."),
    (str(ROOT / "public" / "assets" / "bidss-logo.png"), "assets"),
]
binaries = []
datas.extend(collect_data_files("timm"))
webview_datas, webview_binaries, webview_hiddenimports = collect_all("webview")
datas.extend(webview_datas)
binaries.extend(webview_binaries)
hiddenimports = webview_hiddenimports + [
    "main",
    "timm.models.convnext",
    "webview.platforms.qt",
    "qtpy",
    "qtpy.QtWebEngineWidgets",
    "qtpy.QtWebChannel",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebChannel",
    "torch.testing",
    "torch.distributed",
    "torch.package",
]

a = Analysis(
    [str(ROOT / "desktop_launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "IPython",
        "notebook",
        "jupyter",
        "tensorboard",
        "torch.utils.tensorboard",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MMBCNet",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ROOT / "public" / "assets" / "bidss-icon.ico"),
)
collection = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="MMBCNet",
)
