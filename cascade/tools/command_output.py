"""Recoverable command output, scoped to a workspace and kept out of its diff."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path

from ..runtime import ensure_private_dir, user_cache_path

OUTPUT_CAP = 4000


class CommandOutputStore:
    def __init__(self, workspace: str):
        scope = hashlib.sha256(str(Path(workspace).resolve()).encode()).hexdigest()
        self.root = user_cache_path("command-output", scope)

    def preview(self, output: str) -> str:
        if len(output) <= OUTPUT_CAP:
            return output
        excerpt = output[:1000] + "\n[...truncated...]\n" + output[-3000:]
        try:
            ensure_private_dir(self.root)
            artifact_id = uuid.uuid4().hex
            target = self.root / (artifact_id + ".txt")
            with target.open("xb") as handle:
                handle.write(output.encode("utf-8", errors="replace"))
        except OSError as exc:
            return excerpt + f"\nFull output could not be saved: {exc}"
        return (
            excerpt + f'\nFull output: read_command_output(artifact_id="{artifact_id}", '
            'offset=0, limit=4000). Offsets and limits are characters.'
        )

    def read(self, artifact_id: str, offset: int = 0, limit: int = 4000) -> str:
        if not re.fullmatch(r"[0-9a-f]{32}", artifact_id):
            return "Error: invalid command output id"
        if offset < 0 or not 1 <= limit <= OUTPUT_CAP:
            return "Error: offset must be nonnegative and limit must be 1..4000 characters"
        try:
            with (self.root / (artifact_id + ".txt")).open(encoding="utf-8", newline="") as handle:
                # Character offsets keep Unicode intact at page boundaries.
                # Skip in bounded chunks, including for a mistaken huge offset.
                remaining = offset
                while remaining:
                    chunk = handle.read(min(remaining, 65536))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                page = handle.read(limit)
                more = bool(handle.read(1))
        except OSError as exc:
            return f"Error reading command output: {exc}"
        suffix = f"Next offset: {offset + len(page)}" if more else "End of output"
        return page + "\n" + suffix
