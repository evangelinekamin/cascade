"""Token persistence for Cascade auth flows.

Stores provider tokens in ~/.config/cascade/tokens/{provider}.json.
All credential sources (CLI detection, OAuth, API key paste) funnel here.
"""

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Optional, Any


_TOKENS_DIR = Path("~/.config/cascade/tokens").expanduser()


def write_private_json(path: Path, data: Any, indent: int | None = None) -> None:
    """Write JSON only its owner can read, replacing *path* atomically.

    mkstemp creates the file 0600 before any byte of the secret lands, and the
    rename means a reader sees the old token or the new one, never half of
    either. A directory created on the way is 0700.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(data, out, indent=indent)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class TokenStore:
    """Read/write provider tokens to ~/.config/cascade/tokens/."""

    def __init__(self, base_dir: Optional[Path] = None):
        self._dir = base_dir or _TOKENS_DIR

    def _path(self, provider: str) -> Path:
        return self._dir / f"{provider}.json"

    def save(self, provider: str, token_data: dict[str, Any]) -> None:
        """Save token data for a provider."""
        write_private_json(self._path(provider), {**token_data, "saved_at": time.time()}, indent=2)

    def load(self, provider: str) -> Optional[dict[str, Any]]:
        """Load token data for a provider. Returns None if not found."""
        path = self._path(provider)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def is_expired(self, provider: str) -> bool:
        """Check if the stored token is expired.

        Returns True if expired or no token exists.
        """
        data = self.load(provider)
        if data is None:
            return True

        expires_in = data.get("expires_in")
        saved_at = data.get("saved_at")

        if expires_in is None or saved_at is None:
            # No expiry info -- assume valid (e.g. API keys)
            return False

        return time.time() > (saved_at + expires_in)

    def clear(self, provider: str) -> None:
        """Remove stored token for a provider."""
        path = self._path(provider)
        if path.exists():
            path.unlink()

    def list_providers(self) -> list[str]:
        """List providers with stored tokens."""
        if not self._dir.is_dir():
            return []
        return [
            p.stem for p in self._dir.glob("*.json")
        ]
