"""Image reference resolution and provider-native image part shapes.

The single place image wire formats and byte resolution live. A ``Message``
carries provider-agnostic image REFERENCES (a local path or an http(s) url),
never bytes; this module turns those references into base64 at the wire seam
and formats the three provider-native content shapes.

Resolution NEVER raises: a reference that cannot be read or fetched becomes an
error marker so the caller (and, folded into the text, the model) can see the
failure rather than a silent drop. The url path is deliberately bounded --
scheme, host, size, time, and content-type are all guarded, since a
user-supplied url is still an SSRF-adjacent fetch.
"""

from __future__ import annotations

import base64
import ipaddress
import mimetypes
import socket
from pathlib import Path
from urllib.parse import urlparse

import httpx

from ..web.url_safety import is_blocked_ip

# Frontier vision APIs cap around 5 MB per image; anything larger is a mistake
# or an attempt to exhaust memory through the url fetch. Applied to both lanes.
MAX_IMAGE_BYTES = 5 * 1024 * 1024

# Bounds for the url lane specifically.
_FETCH_TIMEOUT_SECONDS = 10.0

# Extensions the /image command accepts for a local path. mimetypes maps each
# to an image/* type; the set is also the fast pre-check before touching disk.
IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
)


def resolve_images(refs: list[dict]) -> list[dict]:
    """Resolve each provider-agnostic ref to ``{"mime", "b64"}`` bytes.

    Each input ref is ``{"kind": "path"|"url", "ref": <str>, "mime": <str>}``.
    Each output entry is either ``{"mime", "b64"}`` on success or
    ``{"error": <message>}`` on failure -- never a raise, so one bad image can
    never take down a whole turn.
    """
    return [_resolve_one(ref) for ref in refs]


def _resolve_one(ref: dict) -> dict:
    kind = ref.get("kind")
    if kind == "path":
        return _resolve_path(ref)
    if kind == "url":
        return _resolve_url(ref)
    return {"error": f"unknown image reference kind: {kind!r}"}


def _resolve_path(ref: dict) -> dict:
    """Read a local image, bounded by size. Mirrors context.memory's encode."""
    raw = str(ref.get("ref", ""))
    try:
        path = Path(raw).expanduser()
        if not path.is_file():
            return {"error": f"image not found: {raw}"}
        size = path.stat().st_size
        if size > MAX_IMAGE_BYTES:
            return {"error": f"image too large ({size} bytes, max {MAX_IMAGE_BYTES})"}
        data = path.read_bytes()
        mime = ref.get("mime") or mimetypes.guess_type(str(path))[0] or "image/png"
        return {"mime": mime, "b64": base64.b64encode(data).decode("ascii")}
    except OSError as exc:
        return {"error": f"could not read image {raw}: {exc}"}


def _is_public_host(host: str) -> bool:
    """True only when every resolved address for *host* is public.

    The SSRF guard: a user-supplied url must not be a lever to reach loopback,
    link-local, or private-range services behind the machine. Fails closed --
    an unresolvable host is treated as not-public.
    """
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            return False
        # web_fetch's rule, so both fetchers agree on what is internal:
        # it also covers the 100.64.0.0/10 tailnet and IPv4-mapped forms.
        if is_blocked_ip(ip):
            return False
    return True


def _resolve_url(ref: dict) -> dict:
    """Fetch a remote image under strict bounds (SSRF/size/type/time).

    Guards, in order: http(s) scheme only; the host must resolve to public
    addresses only; redirects are NOT followed (a 3xx becomes an error, so a
    redirect cannot bounce the request onto an internal host); a 10s timeout;
    the declared and streamed body must stay within MAX_IMAGE_BYTES; the
    content-type must be image/*.
    """
    raw = str(ref.get("ref", ""))
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        return {"error": f"unsupported url scheme: {parsed.scheme or '(none)'}"}
    if not parsed.hostname:
        return {"error": f"invalid url: {raw}"}
    if not _is_public_host(parsed.hostname):
        return {"error": f"refusing to fetch from non-public host: {parsed.hostname}"}
    try:
        with httpx.Client(
            timeout=_FETCH_TIMEOUT_SECONDS, follow_redirects=False
        ) as client:
            with client.stream("GET", raw) as response:
                response.raise_for_status()
                content_type = (
                    response.headers.get("content-type", "")
                    .split(";")[0]
                    .strip()
                    .lower()
                )
                if not content_type.startswith("image/"):
                    return {
                        "error": f"not an image (content-type {content_type or 'unknown'})"
                    }
                declared = response.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > MAX_IMAGE_BYTES:
                    return {"error": f"image too large ({declared} bytes)"}
                buffer = bytearray()
                for chunk in response.iter_bytes():
                    buffer.extend(chunk)
                    if len(buffer) > MAX_IMAGE_BYTES:
                        return {"error": f"image exceeds {MAX_IMAGE_BYTES} bytes"}
    except httpx.HTTPError as exc:
        return {"error": f"could not fetch image {raw}: {exc}"}
    mime = content_type or ref.get("mime") or "image/png"
    return {"mime": mime, "b64": base64.b64encode(bytes(buffer)).decode("ascii")}


# ---------------------------------------------------------------------------
# Pure formatters: (text, resolved_images) -> provider-native content
# ---------------------------------------------------------------------------

def _partition(images: list[dict]) -> tuple[list[dict], list[str]]:
    """Split resolved images into successful entries and error messages."""
    ok = [im for im in images if "b64" in im]
    errors = [str(im["error"]) for im in images if "error" in im]
    return ok, errors


def _text_with_errors(text: str, errors: list[str]) -> str:
    """Fold any resolve failures into the text so nothing is dropped silently."""
    if not errors:
        return text
    notes = "\n".join(f"[image not loaded: {e}]" for e in errors)
    return f"{text}\n{notes}" if text else notes


def to_openai_content(text: str, images: list[dict]) -> list[dict]:
    """OpenAI/OpenRouter chat content: text part then image_url data-uri parts."""
    ok, errors = _partition(images)
    body = _text_with_errors(text, errors)
    parts: list[dict] = []
    if body:
        parts.append({"type": "text", "text": body})
    for im in ok:
        parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:{im['mime']};base64,{im['b64']}"},
        })
    return parts


def to_anthropic_content(text: str, images: list[dict]) -> list[dict]:
    """Anthropic message content: text block then base64 image source blocks."""
    ok, errors = _partition(images)
    body = _text_with_errors(text, errors)
    blocks: list[dict] = []
    if body:
        blocks.append({"type": "text", "text": body})
    for im in ok:
        blocks.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": im["mime"],
                "data": im["b64"],
            },
        })
    return blocks


def to_gemini_parts(text: str, images: list[dict]) -> list[dict]:
    """Gemini content parts: text part then inline_data image parts."""
    ok, errors = _partition(images)
    body = _text_with_errors(text, errors)
    parts: list[dict] = []
    if body:
        parts.append({"text": body})
    for im in ok:
        parts.append({
            "inline_data": {"mime_type": im["mime"], "data": im["b64"]},
        })
    return parts


# ---------------------------------------------------------------------------
# Seam helpers: a Message -> that provider's content value, resolving once
# ---------------------------------------------------------------------------

def content_for_openai(message: dict):
    """OpenAI content for one Message: a list when it carries images, else str."""
    images = message.get("images")
    if images:
        return to_openai_content(message["content"], resolve_images(images))
    return message["content"]


def content_for_anthropic(message: dict):
    """Anthropic content for one Message: a list when images, else the string."""
    images = message.get("images")
    if images:
        return to_anthropic_content(message["content"], resolve_images(images))
    return message["content"]


def parts_for_gemini(message: dict) -> list[dict]:
    """Gemini parts for one Message: inline_data parts when images, else text."""
    images = message.get("images")
    if images:
        return to_gemini_parts(message["content"], resolve_images(images))
    return [{"text": message["content"]}]
