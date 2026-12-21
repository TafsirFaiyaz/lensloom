"""Generate LensLoom's app icon and optionally create a Windows shortcut."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ICON_PATH = PROJECT_ROOT / "static" / "lensloom.ico"


def generate_icon(icon_path: Path = DEFAULT_ICON_PATH) -> Path:
    """Create a crisp multi-resolution LensLoom .ico file programmatically."""
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark-slate app tile
    draw.rounded_rectangle([12, 12, size - 12, size - 12], radius=56, fill=(14, 17, 22, 255))
    draw.rounded_rectangle(
        [18, 18, size - 18, size - 18],
        radius=50,
        outline=(79, 140, 255, 255),
        width=8,
    )

    # Stylized camera aperture / woven lens rings
    draw.ellipse([54, 54, size - 54, size - 54], outline=(45, 212, 191, 255), width=14)
    draw.ellipse([92, 92, size - 92, size - 92], fill=(79, 140, 255, 255))
    draw.ellipse([112, 112, size - 112, size - 112], fill=(14, 17, 22, 255))

    icon_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(
        icon_path,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return icon_path


def create_windows_shortcut(shortcut_path: Path, icon_path: Path) -> None:
    if sys.platform != "win32":
        raise RuntimeError("Windows shortcut creation is only supported on Windows.")

    pythonw = PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe"
    target = str(pythonw if pythonw.is_file() else Path(sys.executable))
    script = str(PROJECT_ROOT / "LensLoom.pyw")

    ps_script = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$s = $ws.CreateShortcut('{shortcut_path}'); "
        f"$s.TargetPath = '{target}'; "
        f"$s.Arguments = '\"{script}\"'; "
        f"$s.WorkingDirectory = '{PROJECT_ROOT}'; "
        f"$s.IconLocation = '{icon_path}'; "
        "$s.Description = 'LensLoom — 100% Local Privacy-First Image Organizer'; "
        "$s.Save()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate LensLoom app icon and Windows shortcut.")
    parser.add_argument("--start-menu", action="store_true", help="Install shortcut in Windows Start Menu.")
    parser.add_argument("--desktop", action="store_true", help="Install shortcut on Windows Desktop.")
    args = parser.parse_args()

    icon = generate_icon()
    print(f"Generated icon: {icon}")

    if args.start_menu:
        start_dir = Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        sc = start_dir / "LensLoom.lnk"
        create_windows_shortcut(sc, icon)
        print(f"Created Start Menu shortcut: {sc}")

    if args.desktop:
        desktop_sc = Path.home() / "Desktop" / "LensLoom.lnk"
        create_windows_shortcut(desktop_sc, icon)
        print(f"Created Desktop shortcut: {desktop_sc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
