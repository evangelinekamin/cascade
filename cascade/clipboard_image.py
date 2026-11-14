"""Images from the system clipboard, and image paths pasted as text.

A terminal paste carries only text, so an image on the clipboard never reaches
the composer on its own: it has to be asked for. On WSL the clipboard is
Windows', read through powershell.exe; elsewhere wl-paste (Wayland) or xclip
(X11). An image is saved as an owner-only PNG in Cascade's cache and attached
like any other, through /image.

Dragging a file into the terminal pastes its path instead, so a paste that is
nothing but paths to existing image files is an attachment too.
"""

from __future__ import annotations

import base64
import binascii
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

from .providers._image_parts import IMAGE_EXTENSIONS
from .runtime import ensure_private_dir, user_cache_path

# powershell.exe starts in a second or two; a clipboard that has not answered
# in this long is not going to.
_TIMEOUT_SECONDS = 15

# Clipboard access in .NET needs a single-threaded apartment (-STA). The PNG
# comes back base64 on stdout, so nothing crosses the Windows/Linux file
# boundary and Cascade writes the file with its own permissions.
_POWERSHELL_PNG = (
    "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; "
    "$image = [System.Windows.Forms.Clipboard]::GetImage(); "
    "if ($image -ne $null) { "
    "$buffer = New-Object System.IO.MemoryStream; "
    "$image.Save($buffer, [System.Drawing.Imaging.ImageFormat]::Png); "
    "[Convert]::ToBase64String($buffer.ToArray()) }"
)

# Where WSL mounts Windows drives (its default automount root).
_WSL_MOUNT_ROOT = "/mnt"
_WINDOWS_PATH = re.compile(r"^([A-Za-z]):[\\/](.*)$")


def _is_wsl() -> bool:
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        return "microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower()
    except OSError:
        return False


def _run(argv: list[str], *, text: bool) -> Optional[str | bytes]:
    """The program's stdout, or None if it could not run or failed."""
    try:
        done = subprocess.run(
            argv, capture_output=True, text=text, timeout=_TIMEOUT_SECONDS, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _windows_png() -> Optional[bytes]:
    out = _run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-Command", _POWERSHELL_PNG],
        text=True,
    )
    encoded = (out or "").strip()
    if not encoded:
        return None
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return None


def _offered_png(list_argv: list[str], read_argv: list[str]) -> Optional[bytes]:
    """PNG bytes from a clipboard tool, if the clipboard offers image/png."""
    offered = _run(list_argv, text=True) or ""
    if "image/png" not in offered.split():
        return None
    return _run(read_argv, text=False) or None


def _clipboard_png() -> Optional[bytes]:
    if _is_wsl() and shutil.which("powershell.exe"):
        return _windows_png()
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste"):
        return _offered_png(["wl-paste", "--list-types"], ["wl-paste", "--type", "image/png"])
    if os.environ.get("DISPLAY") and shutil.which("xclip"):
        return _offered_png(
            ["xclip", "-selection", "clipboard", "-t", "TARGETS", "-o"],
            ["xclip", "-selection", "clipboard", "-t", "image/png", "-o"],
        )
    return None


def read_clipboard_image(dest_dir: Optional[Path] = None) -> Optional[Path]:
    """Save the clipboard's image as a PNG and return its path; None if it has none.

    Blocking (powershell.exe takes a second or two), so call it off the UI thread.
    """
    data = _clipboard_png()
    if not data:
        return None
    folder = ensure_private_dir(dest_dir or user_cache_path("pasted-images"))
    path = folder / f"paste-{uuid.uuid4().hex[:12]}.png"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return path


def _as_local_path(token: str) -> Path:
    token = token.strip().strip('"').strip("'")
    if token.startswith("file://"):
        return Path(unquote(urlparse(token).path))
    windows = _WINDOWS_PATH.match(token)
    if windows:
        drive, rest = windows.groups()
        return Path(_WSL_MOUNT_ROOT, drive.lower(), *re.split(r"[\\/]+", rest))
    return Path(token).expanduser()


def image_paths_in(text: str) -> Optional[list[Path]]:
    """The image files a paste names, one per line, or None if it is ordinary text.

    Every non-empty line must be the path of an existing image file (a POSIX
    path, a Windows path as a dragged-in file pastes it, or a file:// URI),
    so a sentence that happens to mention a path stays text.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    paths = [_as_local_path(line) for line in lines]
    if all(path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file() for path in paths):
        return paths
    return None
