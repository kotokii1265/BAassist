# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for BAassist Windows 64-bit standalone test build (--onedir)."""

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

block_cipher = None

datas = [
    ("assets/templates", "assets/templates"),
]
datas += collect_data_files("rapidocr")
datas += collect_data_files("onnxruntime")

binaries = []
binaries += collect_dynamic_libs("onnxruntime")

_rapidocr_blocked = (".pytorch", ".paddle", ".openvino", ".mnn", ".tensorrt")
hiddenimports = collect_submodules(
    "rapidocr",
    filter=lambda name: not any(tok in name for tok in _rapidocr_blocked),
)
hiddenimports += [
    "onnxruntime",
    "cv2",
    "PIL",
    "PIL.Image",
    "yaml",
    "omegaconf",
    "pyclipper",
    "shapely",
    "shapely.geometry",
    "colorlog",
    "tqdm",
    "requests",
]

excludes = [
    "torch",
    "torchvision",
    "paddle",
    "tensorflow",
    "matplotlib",
    "scipy",
    "pytest",
    "tkinter",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtPdf",
    "PySide6.QtSql",
    "PySide6.QtNetwork",
    "PySide6.QtPositioning",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtWebSockets",
]

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BAassist",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="BAassist",
)
