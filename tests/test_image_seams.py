"""Each provider wire seam builds native image payloads from Message.images.

The plain-string payload must be unchanged when a message has no images. The
HTTP layer is mocked throughout -- no network, no real model.
"""

from unittest.mock import patch

import pytest

from cascade.providers.base import ProviderConfig
from cascade.providers.claude import ClaudeProvider
from cascade.providers.gemini import GeminiProvider
from cascade.providers.openai_compatible import OpenAICompatibleProvider
from cascade.providers.openai_provider import OpenAIProvider
from cascade.providers.openrouter import OpenRouterProvider


@pytest.fixture
def png(tmp_path):
    p = tmp_path / "shot.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"pix" * 8)
    return p


def _image_message(png):
    return {
        "role": "user",
        "content": "what is this",
        "images": [{"kind": "path", "ref": str(png), "mime": "image/png"}],
    }


# ---------------------------------------------------------------------------
# OpenAI-family seams that expose a message builder directly
# ---------------------------------------------------------------------------

def test_openrouter_build_api_messages_embeds_image(png):
    msgs = [_image_message(png)]
    built = OpenRouterProvider._build_api_messages(msgs)
    content = built[-1]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "what is this"}
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_openrouter_build_api_messages_plain_string_without_images():
    built = OpenRouterProvider._build_api_messages([{"role": "user", "content": "hi"}])
    assert built[-1]["content"] == "hi"


def test_openai_compatible_build_api_messages_embeds_image(png):
    built = OpenAICompatibleProvider._build_api_messages([_image_message(png)])
    content = built[-1]["content"]
    assert isinstance(content, list)
    assert content[1]["type"] == "image_url"


def test_openai_compatible_build_api_messages_plain_string_without_images():
    built = OpenAICompatibleProvider._build_api_messages([{"role": "user", "content": "hi"}])
    assert built[-1]["content"] == "hi"


# ---------------------------------------------------------------------------
# Gemini seam
# ---------------------------------------------------------------------------

def test_gemini_messages_to_contents_embeds_inline_data(png):
    provider = GeminiProvider(ProviderConfig(api_key="k", model="gemini-3.1-pro-preview"))
    contents = provider._messages_to_contents([_image_message(png)])
    parts = contents[-1]["parts"]
    assert parts[0] == {"text": "what is this"}
    assert "inline_data" in parts[1]
    assert parts[1]["inline_data"]["mime_type"] == "image/png"


def test_gemini_messages_to_contents_plain_text_without_images():
    provider = GeminiProvider(ProviderConfig(api_key="k", model="gemini-3.1-pro-preview"))
    contents = provider._messages_to_contents([{"role": "user", "content": "hi"}])
    assert contents[-1]["parts"] == [{"text": "hi"}]


# ---------------------------------------------------------------------------
# Streaming seams (payload inspected through a mocked HTTP client)
# ---------------------------------------------------------------------------

class _OkOpenAIStream:
    class _Resp:
        def raise_for_status(self):
            return None

        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"OK"}}]}'
            yield "data: [DONE]"

    def __enter__(self):
        return self._Resp()

    def __exit__(self, *a):
        return False


class _OkAnthropicStream:
    class _Resp:
        def raise_for_status(self):
            return None

        def iter_lines(self):
            yield 'data: {"type":"message_start","message":{"usage":{"input_tokens":5}}}'
            yield 'data: {"type":"content_block_delta","delta":{"text":"OK"}}'

    def __enter__(self):
        return self._Resp()

    def __exit__(self, *a):
        return False


def test_openai_stream_payload_carries_image_part(png):
    provider = OpenAIProvider(ProviderConfig(api_key="test", model="gpt-5.6-terra"))
    assert provider._use_cli_proxy is False
    with patch.object(provider.client, "stream", return_value=_OkOpenAIStream()) as mock_stream:
        list(provider.stream([_image_message(png)]))
    content = mock_stream.call_args.kwargs["json"]["messages"][-1]["content"]
    assert isinstance(content, list)
    assert any(part.get("type") == "image_url" for part in content)


def test_openai_stream_payload_plain_string_without_images():
    provider = OpenAIProvider(ProviderConfig(api_key="test", model="gpt-5.6-terra"))
    with patch.object(provider.client, "stream", return_value=_OkOpenAIStream()) as mock_stream:
        list(provider.stream([{"role": "user", "content": "hi"}]))
    assert mock_stream.call_args.kwargs["json"]["messages"][-1]["content"] == "hi"


def test_claude_stream_payload_carries_image_block(png):
    with patch("cascade.providers.claude.shutil.which", return_value=None):
        provider = ClaudeProvider(ProviderConfig(api_key="sk-ant-api03-test", model="claude-opus-5"))
    assert provider._use_cli_proxy is False
    with patch.object(provider.client, "stream", return_value=_OkAnthropicStream()) as mock_stream:
        list(provider.stream([_image_message(png)]))
    content = mock_stream.call_args.kwargs["json"]["messages"][-1]["content"]
    assert isinstance(content, list)
    assert any(block.get("type") == "image" for block in content)


def test_claude_stream_payload_plain_string_without_images():
    with patch("cascade.providers.claude.shutil.which", return_value=None):
        provider = ClaudeProvider(ProviderConfig(api_key="sk-ant-api03-test", model="claude-opus-5"))
    with patch.object(provider.client, "stream", return_value=_OkAnthropicStream()) as mock_stream:
        list(provider.stream([{"role": "user", "content": "hi"}]))
    # A no-image message keeps its string content (cache breakpoint wraps it into
    # a single text block, never an image block).
    content = mock_stream.call_args.kwargs["json"]["messages"][-1]["content"]
    assert all(block.get("type") != "image" for block in content)
