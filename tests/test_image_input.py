"""Ingestion, capability guard, conversation copy, and persistence for images."""

from types import SimpleNamespace

from cascade.commands import CommandHandler
from cascade.conversation import state_messages_to_provider
from cascade.history.branching import BranchingSession
from cascade.history.database import HistoryDB
from cascade.models import lane_supports_vision, model_supports_vision
from cascade.state import CascadeState, ChatMessage


# ---------------------------------------------------------------------------
# Capability signal
# ---------------------------------------------------------------------------

def _prov(model: str, *, cli_proxy: bool = False):
    return SimpleNamespace(config=SimpleNamespace(model=model), _use_cli_proxy=cli_proxy)


def test_model_supports_vision_allowlist():
    assert model_supports_vision("claude-opus-5")
    assert model_supports_vision("gpt-5.6-terra")
    assert model_supports_vision("gemini-3.1-pro-preview")
    assert not model_supports_vision("kimi-k3")
    assert not model_supports_vision("deepseek-v4-flash")
    assert not model_supports_vision("")


def test_the_current_planner_and_build_lanes_can_see_images():
    """OpenRouter lists image input for both (checked 2026-10-28); with only
    "gpt-5" on the list, a pasted image on the Sol planner was refused."""
    assert model_supports_vision("openai/gpt-6.1-sol")
    assert model_supports_vision("xiaomi/mimo-v2.6-flash")


def test_lane_supports_vision_blocks_cli_proxy_even_for_vision_model():
    assert lane_supports_vision(_prov("claude-opus-5")) is True
    # A subscription CLI proxy flattens the turn to text -> cannot see images.
    assert lane_supports_vision(_prov("claude-opus-5", cli_proxy=True)) is False


def test_lane_supports_vision_none_and_text_only():
    assert lane_supports_vision(None) is False
    assert lane_supports_vision(_prov("deepseek-v4-flash")) is False


# ---------------------------------------------------------------------------
# /image command
# ---------------------------------------------------------------------------

class _App:
    def __init__(self, provider_model: str, *, cli_proxy: bool = False):
        self.state = CascadeState()
        self.state.active_provider = "lane"
        self.cli_app = SimpleNamespace(
            providers={"lane": _prov(provider_model, cli_proxy=cli_proxy)}
        )

    def notify(self, _text):
        return None


def _handler(provider_model="claude-opus-5", *, cli_proxy=False):
    app = _App(provider_model, cli_proxy=cli_proxy)
    handler = CommandHandler(app)
    posted: list[str] = []
    handler._post_system = lambda text: posted.append(text)
    return app, handler, posted


def test_image_command_attaches_local_path(tmp_path):
    png = tmp_path / "shot.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 8)
    app, handler, posted = _handler()

    handler._cmd_image([str(png)])

    assert len(app.state.pending_images) == 1
    ref = app.state.pending_images[0]
    assert ref["kind"] == "path"
    assert ref["ref"] == str(png.resolve())
    assert ref["mime"] == "image/png"
    assert "Attached" in posted[-1]


def test_image_command_attaches_http_url():
    app, handler, posted = _handler()

    handler._cmd_image(["https://s3.evangeline.host/screenshot.png"])

    assert app.state.pending_images == [
        {"kind": "url", "ref": "https://s3.evangeline.host/screenshot.png", "mime": "image/png"}
    ]
    assert "Attached" in posted[-1]


def test_image_command_rejects_non_image_extension(tmp_path):
    doc = tmp_path / "notes.txt"
    doc.write_text("hi")
    app, handler, posted = _handler()

    handler._cmd_image([str(doc)])

    assert app.state.pending_images == []
    assert "not a recognized image" in posted[-1]


def test_image_command_rejects_missing_file(tmp_path):
    app, handler, posted = _handler()
    handler._cmd_image([str(tmp_path / "gone.png")])
    assert app.state.pending_images == []
    assert "not found" in posted[-1]


def test_image_command_requires_argument():
    app, handler, posted = _handler()
    handler._cmd_image([])
    assert app.state.pending_images == []
    assert "Usage" in posted[-1]


def test_image_command_dropped_on_non_vision_lane(tmp_path):
    png = tmp_path / "shot.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 8)
    app, handler, posted = _handler(provider_model="kimi-k3")

    handler._cmd_image([str(png)])

    assert app.state.pending_images == []
    assert "can't see images" in posted[-1]


def test_image_command_dropped_on_cli_proxy_lane(tmp_path):
    png = tmp_path / "shot.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 8)
    app, handler, posted = _handler(provider_model="claude-opus-5", cli_proxy=True)

    handler._cmd_image([str(png)])

    assert app.state.pending_images == []
    assert "can't see images" in posted[-1]


# ---------------------------------------------------------------------------
# One-shot handoff
# ---------------------------------------------------------------------------

def test_take_pending_images_returns_and_clears():
    state = CascadeState()
    state.pending_images = [{"kind": "path", "ref": "/a.png", "mime": "image/png"}]
    taken = state.take_pending_images()
    assert taken == [{"kind": "path", "ref": "/a.png", "mime": "image/png"}]
    assert state.pending_images == []


def test_reset_session_clears_pending_images():
    state = CascadeState()
    state.pending_images = [{"kind": "url", "ref": "https://x/y.png", "mime": "image/png"}]
    state.reset_session()
    assert state.pending_images == []


# ---------------------------------------------------------------------------
# Conversation copy: ChatMessage.metadata images -> Message.images
# ---------------------------------------------------------------------------

def test_state_messages_copies_images_into_user_message():
    ref = {"kind": "path", "ref": "/tmp/a.png", "mime": "image/png"}
    messages = [ChatMessage(role="you", content="see this", metadata={"images": [ref]})]
    out = state_messages_to_provider(messages, "claude", policy="off")
    user = [m for m in out if m["role"] == "user"][-1]
    assert user["content"].endswith("see this")
    assert user["images"] == [ref]


def test_state_messages_omit_images_key_when_absent():
    messages = [ChatMessage(role="you", content="plain")]
    out = state_messages_to_provider(messages, "claude", policy="off")
    user = [m for m in out if m["role"] == "user"][-1]
    assert "images" not in user


# ---------------------------------------------------------------------------
# Persistence: image refs survive add_message -> db -> read-back
# ---------------------------------------------------------------------------

def test_image_refs_persist_through_branching_and_readback(tmp_path):
    db = HistoryDB(db_path=str(tmp_path / "h.db"))
    session = db.create_session(provider="claude", model="claude-opus-5", title="t")
    branching = BranchingSession(db, session["id"])
    ref = {"kind": "url", "ref": "https://s3.evangeline.host/a.png", "mime": "image/png"}

    branching.add_message("user", "look", provider="", metadata={"images": [ref]})

    stored = db.get_session_messages(session["id"])
    assert len(stored) == 1
    meta = stored[0]["metadata"]
    assert meta["images"] == [ref]
    # Branching bookkeeping is preserved alongside the extra metadata.
    assert meta["provider"] == ""
    assert "parent_id" in meta
    db.close()
