"""Where uploaded documents are stored: one directory per dataset under the upload root."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

_DATASET_DIR_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_-]+")


def dataset_upload_dir(dataset_id: str, upload_root: Path) -> Path:
    """Return the dataset's own directory under `upload_root`.

    The name is a sanitized slug plus a digest of the exact `dataset_id`, so
    it is always a single safe path segment and two distinct dataset ids
    never share a directory.
    """
    slug = _DATASET_DIR_UNSAFE_RE.sub("_", dataset_id).strip("_")[:48] or "dataset"
    digest = hashlib.sha256(dataset_id.encode()).hexdigest()[:12]
    return upload_root / f"{slug}-{digest}"
