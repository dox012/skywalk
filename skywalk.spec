# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-file Windows build for Skywalk (`skywalk.exe`).

Build with:
    .venv\\Scripts\\python.exe -m PyInstaller --noconfirm --clean skywalk.spec
or run build_exe.cmd.
"""

from PyInstaller.utils.hooks import collect_submodules

# Provider and decider backends are loaded with importlib in the core engine,
# so PyInstaller's static import scan cannot see them. Collect the whole
# Skywalk package (including core) to keep every backend available.
hiddenimports = sorted(set(collect_submodules("skywalk")))

a = Analysis(
    ["packaging/entry.py"],
    pathex=["."],
    binaries=[],
    datas=[
        ("skywalk/assets/skywalk.png", "skywalk/assets"),
        ("skywalk/assets/skywalk.svg", "skywalk/assets"),
        ("skywalk/assets/skywalk.ico", "skywalk/assets"),
        ("skywalk/assets/skywalk_64.png", "skywalk/assets"),
        ("skywalk/assets/skywalk_32.png", "skywalk/assets"),
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "_pytest"],
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="skywalk",
    icon="skywalk/assets/skywalk.ico",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
