"""Resolve a document's local image reference without leaving its asset directory."""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath


def resolve_contained_asset(base_dir: Path, anchor: str) -> Path | None:
    """Resolve `anchor` against `base_dir`, or return `None` if it could escape it.

    Absolute paths, drive-qualified paths, and `..` components are refused
    outright. The resolved path, with symbolic links followed, must also lie
    inside `base_dir`, so a link that points elsewhere is refused too. A
    `None` result means the file must not be hashed, read, or sent to a
    vision model.

    Parameters
    ----------
    base_dir : Path
        Directory the document's assets are allowed to come from.
    anchor : str
        The reference as written in the document (e.g. `"images/x.png"`).

    Returns
    -------
    Path | None
        The resolved file path, or `None` when the reference is not
        contained in `base_dir`. Existence is not checked.
    """
    if not anchor or "\0" in anchor:
        return None
    posix, windows = PurePosixPath(anchor), PureWindowsPath(anchor)
    if posix.is_absolute() or windows.is_absolute() or windows.drive or windows.root:
        return None
    if ".." in posix.parts or ".." in windows.parts:
        return None
    try:
        root = base_dir.resolve()
        candidate = (root / anchor).resolve()
    except (OSError, RuntimeError):
        return None
    return candidate if candidate.is_relative_to(root) else None
