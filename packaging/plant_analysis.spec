# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for Plant Color Analysis.

Build via the wrapper scripts (`build_mac.sh` / `build_win.bat`) — they
just run `pyinstaller packaging/plant_analysis.spec` from the project root.
Must be built separately on each OS (PyInstaller doesn't cross-compile):
on macOS this produces `dist/PlantColorAnalysis.app`, on Windows a
`dist/PlantColorAnalysis/` folder containing `PlantColorAnalysis.exe`.

`gui.py` is the entry point. `config.yaml` is bundled read-only as the
default template; the app's actual (writable, user-editable) config lives
outside the bundle — see `src/app_paths.py`.
"""
import sys
from pathlib import Path

import customtkinter

PROJECT_ROOT = Path(SPECPATH).resolve().parent
PACKAGING_DIR = Path(SPECPATH).resolve()
CTK_ASSETS = Path(customtkinter.__file__).resolve().parent / "assets"

APP_NAME = "PlantColorAnalysis"
ICON_PATH = PACKAGING_DIR / ("app_icon.icns" if sys.platform == "darwin" else "app_icon.ico")

datas = [
    (str(PROJECT_ROOT / "config.yaml"), "."),
    (str(CTK_ASSETS), "customtkinter/assets"),
]

a = Analysis(
    [str(PROJECT_ROOT / "gui.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=["cv2", "PIL._tkinter_finder"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(ICON_PATH),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name=APP_NAME,
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon=str(ICON_PATH),
        bundle_identifier="com.plantcoloranalysis.app",
        info_plist={
            "CFBundleName": "Plant Color Analysis",
            "CFBundleDisplayName": "Plant Color Analysis",
            "CFBundleShortVersionString": "1.0.0",
            "NSHighResolutionCapable": True,
        },
    )
