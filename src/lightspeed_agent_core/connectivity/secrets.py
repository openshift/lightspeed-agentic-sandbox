"""Read resolved mounted credential files without exposing their contents."""

from pathlib import Path


def read_mounted_secret(path: Path) -> str | None:
    """Return stripped non-empty UTF-8 file contents.

    Returns ``None`` when the path is not a readable regular file, content is
    empty or whitespace-only, or decoding fails. Shared with MCP header resolution.
    """
    try:
        if not path.is_file():
            return None
        content = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return content or None
