"""Tests for image reference resolution and provider-native part shapes."""

import base64

import httpx

from cascade.providers import _image_parts as ip
from cascade.providers._image_parts import (
    content_for_anthropic,
    content_for_openai,
    parts_for_gemini,
    resolve_images,
    to_anthropic_content,
    to_gemini_parts,
    to_openai_content,
)


# ---------------------------------------------------------------------------
# Fake httpx layer for the url lane
# ---------------------------------------------------------------------------

class _FakeStream:
    def __init__(self, headers, chunks, raise_exc=None):
        self._headers = headers
        self._chunks = chunks
        self._raise = raise_exc

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        if self._raise:
            raise self._raise

    @property
    def headers(self):
        return self._headers

    def iter_bytes(self):
        yield from self._chunks


class _FakeClient:
    def __init__(self, stream_obj):
        self._stream_obj = stream_obj

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def stream(self, _method, _url):
        return self._stream_obj


def _png_bytes() -> bytes:
    # Not a structurally-valid PNG; resolution reads bytes verbatim, it does
    # not parse the image, so arbitrary bytes exercise the path lane fully.
    return b"\x89PNG\r\n\x1a\n" + b"pixels" * 4


# ---------------------------------------------------------------------------
# resolve_images: path lane
# ---------------------------------------------------------------------------

def test_resolve_path_returns_mime_and_b64(tmp_path):
    png = tmp_path / "shot.png"
    png.write_bytes(_png_bytes())
    [resolved] = resolve_images([{"kind": "path", "ref": str(png), "mime": "image/png"}])
    assert resolved["mime"] == "image/png"
    assert base64.b64decode(resolved["b64"]) == _png_bytes()


def test_resolve_path_missing_file_is_error_marker(tmp_path):
    [resolved] = resolve_images([{"kind": "path", "ref": str(tmp_path / "nope.png"), "mime": "image/png"}])
    assert "error" in resolved
    assert "b64" not in resolved


def test_resolve_path_oversized_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(ip, "MAX_IMAGE_BYTES", 4)
    png = tmp_path / "big.png"
    png.write_bytes(b"12345")  # 5 bytes > 4
    [resolved] = resolve_images([{"kind": "path", "ref": str(png), "mime": "image/png"}])
    assert "error" in resolved
    assert "too large" in resolved["error"]


# ---------------------------------------------------------------------------
# resolve_images: url lane bounds (SSRF / scheme / type / size)
# ---------------------------------------------------------------------------

def test_resolve_url_rejects_non_http_scheme():
    [resolved] = resolve_images([{"kind": "url", "ref": "file:///etc/passwd", "mime": "image/png"}])
    assert "error" in resolved
    assert "scheme" in resolved["error"]


def test_resolve_url_rejects_internal_host():
    # A literal loopback IP resolves locally (no DNS), so the SSRF guard fires
    # without any network access.
    [resolved] = resolve_images([{"kind": "url", "ref": "http://127.0.0.1/x.png", "mime": "image/png"}])
    assert "error" in resolved
    assert "non-public host" in resolved["error"]


def test_resolve_url_success_is_bounded_fetch(monkeypatch):
    monkeypatch.setattr(ip, "_is_public_host", lambda host: True)
    stream = _FakeStream(
        headers={"content-type": "image/png", "content-length": "10"},
        chunks=[b"abc", b"def"],
    )
    monkeypatch.setattr(ip.httpx, "Client", lambda **kw: _FakeClient(stream))
    [resolved] = resolve_images([{"kind": "url", "ref": "https://s3.example.host/a.png", "mime": "image/png"}])
    assert resolved["mime"] == "image/png"
    assert base64.b64decode(resolved["b64"]) == b"abcdef"


def test_resolve_url_rejects_non_image_content_type(monkeypatch):
    monkeypatch.setattr(ip, "_is_public_host", lambda host: True)
    stream = _FakeStream(headers={"content-type": "text/html"}, chunks=[b"<html>"])
    monkeypatch.setattr(ip.httpx, "Client", lambda **kw: _FakeClient(stream))
    [resolved] = resolve_images([{"kind": "url", "ref": "https://evil.example.host/x", "mime": "image/png"}])
    assert "error" in resolved
    assert "not an image" in resolved["error"]


def test_resolve_url_rejects_oversized_declared_length(monkeypatch):
    monkeypatch.setattr(ip, "_is_public_host", lambda host: True)
    stream = _FakeStream(
        headers={"content-type": "image/png", "content-length": str(ip.MAX_IMAGE_BYTES + 1)},
        chunks=[b"x"],
    )
    monkeypatch.setattr(ip.httpx, "Client", lambda **kw: _FakeClient(stream))
    [resolved] = resolve_images([{"kind": "url", "ref": "https://s3.example.host/big.png", "mime": "image/png"}])
    assert "error" in resolved
    assert "too large" in resolved["error"]


def test_resolve_url_rejects_oversized_streamed_body(monkeypatch):
    monkeypatch.setattr(ip, "MAX_IMAGE_BYTES", 4)
    monkeypatch.setattr(ip, "_is_public_host", lambda host: True)
    stream = _FakeStream(headers={"content-type": "image/png"}, chunks=[b"aa", b"bb", b"cc"])
    monkeypatch.setattr(ip.httpx, "Client", lambda **kw: _FakeClient(stream))
    [resolved] = resolve_images([{"kind": "url", "ref": "https://s3.example.host/big.png", "mime": "image/png"}])
    assert "error" in resolved
    assert "exceeds" in resolved["error"]


def test_resolve_url_http_error_is_marker_not_raise(monkeypatch):
    monkeypatch.setattr(ip, "_is_public_host", lambda host: True)
    stream = _FakeStream(
        headers={"content-type": "image/png"},
        chunks=[],
        raise_exc=httpx.HTTPError("boom"),
    )
    monkeypatch.setattr(ip.httpx, "Client", lambda **kw: _FakeClient(stream))
    [resolved] = resolve_images([{"kind": "url", "ref": "https://s3.example.host/a.png", "mime": "image/png"}])
    assert "error" in resolved


def test_resolve_unknown_kind_is_error_marker():
    [resolved] = resolve_images([{"kind": "bogus", "ref": "x", "mime": "image/png"}])
    assert "error" in resolved


# ---------------------------------------------------------------------------
# Pure formatters produce exact provider shapes
# ---------------------------------------------------------------------------

_IMG = {"mime": "image/png", "b64": "QQ=="}


def test_to_openai_content_shape():
    assert to_openai_content("hi", [_IMG]) == [
        {"type": "text", "text": "hi"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}},
    ]


def test_to_anthropic_content_shape():
    assert to_anthropic_content("hi", [_IMG]) == [
        {"type": "text", "text": "hi"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QQ=="}},
    ]


def test_to_gemini_parts_shape():
    assert to_gemini_parts("hi", [_IMG]) == [
        {"text": "hi"},
        {"inline_data": {"mime_type": "image/png", "data": "QQ=="}},
    ]


def test_formatters_omit_empty_text_part():
    assert to_openai_content("", [_IMG]) == [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}},
    ]
    assert to_gemini_parts("", [_IMG]) == [
        {"inline_data": {"mime_type": "image/png", "data": "QQ=="}},
    ]


def test_formatters_fold_error_markers_into_text():
    content = to_openai_content("look", [{"error": "image not found: x.png"}])
    assert content == [{"type": "text", "text": "look\n[image not loaded: image not found: x.png]"}]


# ---------------------------------------------------------------------------
# Seam helpers: images -> native content, text-only unaffected
# ---------------------------------------------------------------------------

def test_seam_helpers_text_only_unaffected():
    msg = {"role": "user", "content": "just words"}
    assert content_for_openai(msg) == "just words"
    assert content_for_anthropic(msg) == "just words"
    assert parts_for_gemini(msg) == [{"text": "just words"}]


def test_seam_helpers_build_native_content_from_path(tmp_path):
    png = tmp_path / "s.png"
    png.write_bytes(_png_bytes())
    msg = {
        "role": "user",
        "content": "what is this",
        "images": [{"kind": "path", "ref": str(png), "mime": "image/png"}],
    }

    openai = content_for_openai(msg)
    assert isinstance(openai, list)
    assert openai[0] == {"type": "text", "text": "what is this"}
    assert openai[1]["image_url"]["url"].startswith("data:image/png;base64,")

    anthropic = content_for_anthropic(msg)
    assert anthropic[1]["type"] == "image"
    assert anthropic[1]["source"]["media_type"] == "image/png"

    gemini = parts_for_gemini(msg)
    assert gemini[0] == {"text": "what is this"}
    assert "inline_data" in gemini[1]


def test_the_image_guard_refuses_the_tailnet_and_mapped_loopback(monkeypatch):
    """The /image fetcher shares web_fetch's address rules: the 100.64.0.0/10
    tailnet range and IPv4-mapped loopback are internal, not public."""
    import socket

    for address in ("100.64.1.1", "::ffff:127.0.0.1"):
        family = socket.AF_INET6 if ":" in address else socket.AF_INET
        monkeypatch.setattr(
            ip.socket, "getaddrinfo",
            lambda *_a, _addr=address, _fam=family, **_k: [(_fam, 0, 0, "", (_addr, 0))],
        )
        assert ip._is_public_host("example.test") is False, address
