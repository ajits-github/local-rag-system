"""Regression tests for upload publication, lock pooling, discovery, and migration containment.

Covers AUDIT-01 (a superseded upload never overwrites the newer file),
AUDIT-04 (graph projection locks never draw from the main pool), AUDIT-09
(discovery skips files that resolve outside the root), and AUDIT-08 (the
legacy upload migration copies only contained, verified assets).
"""

from __future__ import annotations

import importlib.util
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from psycopg2.pool import PoolError

from rag.api.routers.ingest import _install_if_current
from rag.ingestion.pipeline import discover_files
from rag.vectorstore.pgvector import PgVectorStore

# --- AUDIT-01: fenced upload install ------------------------------------------


class _InstallStore:
    """Install-lock double reporting a fixed stored checksum."""

    def __init__(self, stored: str | None) -> None:
        self.stored = stored

    @contextmanager
    def document_install_lock(self, document_id: str) -> Iterator[str | None]:
        """Yield the configured stored checksum."""
        yield self.stored


class _Pipeline:
    def __init__(self, stored: str | None) -> None:
        self.vectorstore = _InstallStore(stored)


def _staged(tmp_path: Path, body: str) -> tuple[Path, Path]:
    """Create a staging directory holding `doc.md` and one extracted asset."""
    staging = tmp_path / "staging"
    (staging / "assets").mkdir(parents=True)
    (staging / "doc.md").write_text(body, encoding="utf-8")
    (staging / "assets" / "figure.png").write_bytes(body.encode())
    dest = tmp_path / "uploads" / "ds" / "doc.md"
    dest.parent.mkdir(parents=True)
    return staging, dest


def test_superseded_upload_does_not_overwrite_the_newer_file(tmp_path: Path):
    """Upload A committed first but installs last; B's file and assets stay published."""
    staging, dest = _staged(tmp_path, "version A")
    dest.write_text("version B", encoding="utf-8")

    _install_if_current(
        _Pipeline("checksum-B"), {"document_id": "doc-1", "checksum": "checksum-A"}, staging, dest
    )

    assert dest.read_text(encoding="utf-8") == "version B"
    assert not (dest.parent / "assets").exists()


def test_current_upload_installs_its_file_and_assets(tmp_path: Path):
    """The upload whose checksum is stored publishes both its file and its assets."""
    staging, dest = _staged(tmp_path, "version A")

    _install_if_current(
        _Pipeline("checksum-A"), {"document_id": "doc-1", "checksum": "checksum-A"}, staging, dest
    )

    assert dest.read_text(encoding="utf-8") == "version A"
    assert (dest.parent / "assets" / "figure.png").read_bytes() == b"version A"


# --- AUDIT-04: graph projection locks use their own pool ----------------------


class _Cursor:
    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def execute(self, sql: str, params: object = None) -> None:
        """Accept any statement."""

    def fetchone(self) -> tuple[str, str]:
        """Answer every SELECT with one row."""
        return ("checksum", "fingerprint")


class _Connection:
    def cursor(self) -> _Cursor:
        return _Cursor()

    def commit(self) -> None:
        """No-op."""

    def __enter__(self) -> _Connection:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


class _BoundedPool:
    """Pool double that raises `PoolError` when exhausted, like `ThreadedConnectionPool`."""

    instances: list[_BoundedPool] = []

    def __init__(self, minconn: int, maxconn: int, dsn: str, **_kwargs: object) -> None:
        self.maxconn = maxconn
        self.out = 0
        self.peak = 0
        _BoundedPool.instances.append(self)

    def getconn(self) -> _Connection:
        if self.out >= self.maxconn:
            raise PoolError("connection pool exhausted")
        self.out += 1
        self.peak = max(self.peak, self.out)
        return _Connection()

    def putconn(self, conn: _Connection, close: bool = False) -> None:
        self.out -= 1


@pytest.fixture
def bounded_store(monkeypatch: pytest.MonkeyPatch):
    """Build a PgVectorStore over a one-connection main pool and a one-slot lock pool."""
    _BoundedPool.instances = []
    monkeypatch.setattr("rag.vectorstore.pgvector.ThreadedConnectionPool", _BoundedPool)
    monkeypatch.setattr("rag.vectorstore.pgvector.register_vector", lambda conn: None)
    store = PgVectorStore(dsn="fake", maxconn=1, coordination_maxconn=1)
    main, coordination = _BoundedPool.instances
    return store, main, coordination


def test_projection_lock_leaves_the_main_pool_free_for_nested_queries(bounded_store):
    """With `maxconn=1`, database reads inside a projection lock still get a connection."""
    store, main, coordination = bounded_store

    with store.graph_projection_lock("doc-1"):
        assert store.get_document_revision("doc-1") == ("checksum", "fingerprint")
        assert coordination.out == 1 and main.out == 0

    assert main.peak == 1 and coordination.peak == 1
    assert main.out == 0 and coordination.out == 0


def test_projections_beyond_the_lock_pool_wait_instead_of_failing(bounded_store):
    """A second projection waits for the one slot rather than raising `PoolError`."""
    store, _, coordination = bounded_store
    first_holding, release_first = threading.Event(), threading.Event()
    second_entered = threading.Event()
    errors: list[BaseException] = []

    def first() -> None:
        with store.graph_projection_lock("doc-1"):
            first_holding.set()
            release_first.wait(5)

    def second() -> None:
        try:
            with store.graph_projection_lock("doc-2"):
                second_entered.set()
        except BaseException as exc:  # pragma: no cover - the failure being guarded
            errors.append(exc)

    t1 = threading.Thread(target=first)
    t1.start()
    assert first_holding.wait(5)
    t2 = threading.Thread(target=second)
    t2.start()
    assert not second_entered.wait(0.3)
    release_first.set()
    t1.join(5)
    t2.join(5)

    assert second_entered.is_set() and errors == []
    assert coordination.peak == 1


# --- AUDIT-09: discovery stays inside its root --------------------------------


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available on this platform")


def test_file_symlink_outside_the_root_is_never_discovered(tmp_path: Path):
    """A link inside the scan root to a document elsewhere is skipped and counted."""
    root = tmp_path / "kb"
    root.mkdir()
    (root / "inside.md").write_text("inside", encoding="utf-8")
    outside = tmp_path / "private.md"
    outside.write_text("outside the root", encoding="utf-8")
    _symlink_or_skip(root / "linked.md", outside)

    discovery = discover_files(root, [".md"])

    assert [p.name for p in discovery.files] == ["inside.md"]
    assert discovery.outside_root == 1


def test_file_symlink_inside_the_root_is_still_discovered(tmp_path: Path):
    """Containment is by resolved path, so a link between files under the root is kept."""
    root = tmp_path / "kb"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "real.md").write_text("real", encoding="utf-8")
    _symlink_or_skip(root / "alias.md", root / "docs" / "real.md")

    discovery = discover_files(root, [".md"])

    assert sorted(p.name for p in discovery.files) == ["alias.md", "real.md"]
    assert discovery.outside_root == 0


# --- AUDIT-08: legacy upload migration copies only contained, verified assets -


def _migration_module():
    path = Path(__file__).parents[2] / "scripts" / "migrate_legacy_uploads.py"
    spec = importlib.util.spec_from_file_location("migrate_legacy_uploads", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def legacy_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Create a legacy upload directory with one asset, an outside secret, and a dataset dir."""
    old_dir = tmp_path / "uploads"
    (old_dir / "assets").mkdir(parents=True)
    (old_dir / "assets" / "figure.png").write_bytes(b"figure")
    (tmp_path / "secret.png").write_bytes(b"not an upload")
    new_dir = old_dir / "ds"
    new_dir.mkdir()
    return old_dir, new_dir


def test_migration_quarantines_an_anchor_that_escapes_the_upload_directory(legacy_dirs):
    """A stored `../` anchor is reported, never copied."""
    old_dir, new_dir = legacy_dirs
    copies, quarantined = _migration_module()._plan_assets(
        ["../secret.png", "assets/figure.png"], old_dir, new_dir, "copied"
    )

    assert [anchor for anchor, _, _ in copies] == ["assets/figure.png"]
    assert quarantined == ["../secret.png"]


def test_migration_copies_no_assets_for_a_document_that_failed_verification(legacy_dirs):
    """A document whose bytes no longer match has its shared assets quarantined."""
    old_dir, new_dir = legacy_dirs
    copies, quarantined = _migration_module()._plan_assets(
        ["assets/figure.png"], old_dir, new_dir, "foreign_bytes"
    )

    assert copies == []
    assert quarantined == ["assets/figure.png"]
