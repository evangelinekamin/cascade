"""Images from the clipboard, and image paths pasted as text.

Eve, 2026-10-27: "im also learning i cant paste images in directly like i can
in claude code". Cascade had only `/image <path>`.
"""

import base64
import subprocess

import pytest

from cascade import clipboard_image
from cascade.clipboard_image import image_paths_in, read_clipboard_image

PNG = b"\x89PNG\r\n\x1a\nfake-image-bytes"


class _Runner:
    """Stands in for subprocess.run: answers by program, records each call."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def __call__(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        out = self.answers.get(argv[0], b"" if not kwargs.get("text") else "")
        if callable(out):
            out = out(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")


def _only(monkeypatch, *, wsl=False, env=None, tools=()):
    monkeypatch.setattr(clipboard_image, "_is_wsl", lambda: wsl)
    for name in ("WAYLAND_DISPLAY", "DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(clipboard_image.shutil, "which", lambda tool: f"/bin/{tool}" if tool in tools else None)


def test_on_wsl_the_windows_clipboard_is_read_through_powershell(tmp_path, monkeypatch):
    _only(monkeypatch, wsl=True, tools=("powershell.exe",))
    runner = _Runner({"powershell.exe": base64.b64encode(PNG).decode() + "\r\n"})
    monkeypatch.setattr(clipboard_image.subprocess, "run", runner)

    path = read_clipboard_image(tmp_path)

    assert path is not None and path.suffix == ".png" and path.parent == tmp_path
    assert path.read_bytes() == PNG
    assert path.stat().st_mode & 0o777 == 0o600
    argv, kwargs = runner.calls[0]
    # Clipboard access needs a single-threaded apartment, and no shell is involved.
    assert "-STA" in argv and not kwargs.get("shell")


def test_an_empty_clipboard_is_none_and_leaves_no_file(tmp_path, monkeypatch):
    _only(monkeypatch, wsl=True, tools=("powershell.exe",))
    monkeypatch.setattr(clipboard_image.subprocess, "run", _Runner({"powershell.exe": "\r\n"}))

    assert read_clipboard_image(tmp_path) is None
    assert list(tmp_path.iterdir()) == []


def test_wayland_offers_png_through_wl_paste(tmp_path, monkeypatch):
    _only(monkeypatch, env={"WAYLAND_DISPLAY": "wayland-0"}, tools=("wl-paste",))
    runner = _Runner({"wl-paste": lambda argv: (
        "text/plain\nimage/png\n" if "--list-types" in argv else PNG
    )})
    monkeypatch.setattr(clipboard_image.subprocess, "run", runner)

    path = read_clipboard_image(tmp_path)

    assert path is not None and path.read_bytes() == PNG


def test_x11_offers_png_through_xclip(tmp_path, monkeypatch):
    _only(monkeypatch, env={"DISPLAY": ":0"}, tools=("xclip",))
    runner = _Runner({"xclip": lambda argv: "TARGETS\nimage/png\n" if "TARGETS" in argv else PNG})
    monkeypatch.setattr(clipboard_image.subprocess, "run", runner)

    path = read_clipboard_image(tmp_path)

    assert path is not None and path.read_bytes() == PNG


def test_no_clipboard_tool_means_no_image(tmp_path, monkeypatch):
    _only(monkeypatch)

    assert read_clipboard_image(tmp_path) is None


def test_a_failing_clipboard_tool_means_no_image(tmp_path, monkeypatch):
    _only(monkeypatch, wsl=True, tools=("powershell.exe",))

    def boom(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 15)

    monkeypatch.setattr(clipboard_image.subprocess, "run", boom)

    assert read_clipboard_image(tmp_path) is None


# -- pasted paths -----------------------------------------------------------

@pytest.fixture
def shots(tmp_path, monkeypatch):
    """A fake Windows C: drive mounted where WSL would mount it."""
    monkeypatch.setattr(clipboard_image, "_WSL_MOUNT_ROOT", str(tmp_path))
    folder = tmp_path / "c" / "Users" / "eve" / "Pictures"
    folder.mkdir(parents=True)
    (folder / "shot one.png").write_bytes(PNG)
    (folder / "two.JPG").write_bytes(PNG)
    (folder / "notes.txt").write_text("not an image")
    return folder


def test_a_dragged_in_windows_path_is_an_image(shots):
    assert image_paths_in(r'"C:\Users\eve\Pictures\shot one.png"') == [shots / "shot one.png"]


def test_posix_paths_and_file_uris_one_per_line(shots):
    pasted = f"{shots / 'two.JPG'}\nfile://{(shots / 'shot one.png').as_posix().replace(' ', '%20')}\n"

    assert image_paths_in(pasted) == [shots / "two.JPG", shots / "shot one.png"]


@pytest.mark.parametrize("pasted", [
    "look at this",
    r"C:\Users\eve\Pictures\notes.txt",
    r"C:\Users\eve\Pictures\missing.png",
    "",
])
def test_anything_else_is_ordinary_text(shots, pasted):
    assert image_paths_in(pasted) is None


def test_a_path_inside_a_sentence_is_text(shots):
    assert image_paths_in(f"compare {shots / 'two.JPG'} with the old one") is None
