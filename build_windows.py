"""Build and smoke-test the standalone Windows application."""
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from rescue_bogu import __version__


def build():
    if sys.platform != "win32" or sys.maxsize <= 2**32 or platform.machine().upper() != "AMD64":
        raise SystemExit("请使用 Windows x64 和 64 位 Python 打包")
    root = Path(__file__).resolve().parent
    name = f"解救啵咕{__version__}"
    (root / "build").mkdir(exist_ok=True)
    version_file = root / "build" / "version.txt"
    version = (*map(int, __version__.split(".")), 0)
    version_file.write_text(f"""VSVersionInfo(
        ffi=FixedFileInfo(filevers={version}, prodvers={version}, fileType=1),
        kids=[StringFileInfo([StringTable('080404B0', [
            StringStruct('ProductName', '解救啵咕'),
            StringStruct('FileVersion', '{__version__}'),
            StringStruct('ProductVersion', '{__version__}')])]),
            VarFileInfo([VarStruct('Translation', [2052, 1200])])])""", encoding="utf-8")
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--windowed",
        "--onefile", "--noupx", "--name", name, "--specpath", "build",
        "--version-file", str(version_file),
        "--add-data", f"{root / 'rescue_bogu' / 'assets'}:rescue_bogu/assets",
        "--add-data", f"{root / '目标图样' / '*.png'}:目标图样",
        "start_gui.pyw",
    ], cwd=root, check=True)
    exe = root / "dist" / f"{name}.exe"
    with tempfile.TemporaryDirectory(dir=root / "build") as work:
        subprocess.run([str(exe), "--self-test"], cwd=work, timeout=60, check=True)
    print(f"OK  {exe}  {exe.stat().st_size / 2**20:.1f} MiB")


if __name__ == "__main__":
    build()
