"""`POST /ingest`: upload files and run them through `IngestionPipeline`."""

from __future__ import annotations

import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from rag.api.auth import VerifiedIdentity
from rag.api.deps import get_config, get_current_identity, get_ingestion_pipeline, get_rate_limiter
from rag.audit import log_audit_event, pseudonymous_subject
from rag.config import AppConfig
from rag.ingestion.governance import IngestCallerContext, IngestGovernanceError
from rag.ingestion.pipeline import IngestionPipeline
from rag.ingestion.upload_paths import dataset_upload_dir

logger = logging.getLogger(__name__)
router = APIRouter()
_limiter = get_rate_limiter()

# Uploads land under a per-dataset subdirectory of this, under their original
# filename (path components stripped, see `_safe_upload_path`), so
# re-uploading the same file to the same dataset keeps the same `source`
# identity (and therefore the same document_id), and the same filename in two
# datasets never shares a physical file. Checksum comparison decides whether it
# needs re-indexing. The upload itself is never streamed directly to this
# final path; see `_ingest_upload_atomically`, which stages it (under its own
# original filename, just a randomized parent directory) and installs it here
# only once ingestion succeeds and its revision is still the stored one.
UPLOAD_DIR = Path("data/uploads")


_UPLOAD_CHUNK_BYTES = 1024 * 1024
_TMP_UPLOAD_PREFIX = ".upload-tmp-"


class IngestResult(BaseModel):
    """Per-file outcome of an ingest request."""

    filename: str
    document_id: str
    chunks_written: int
    changed: bool


def _dataset_upload_dir(dataset_id: str) -> Path:
    """Return the dataset's own directory under `UPLOAD_DIR` (see `dataset_upload_dir`)."""
    return dataset_upload_dir(dataset_id, UPLOAD_DIR)


def _safe_upload_path(filename: str, dataset_id: str) -> Path:
    """Return `<dataset upload dir> / <basename of filename>`, stripping any path components.

    Parameters
    ----------
    filename : str
        The client-supplied original filename.
    dataset_id : str
        The dataset the upload is ingested into.

    Returns
    -------
    Path
        A destination path guaranteed to stay inside the dataset's own
        directory under `UPLOAD_DIR`, even if `filename` contains `../` or
        an absolute path.
    """
    return _dataset_upload_dir(dataset_id) / Path(filename.replace("\\", "/")).name


async def _save_upload_bounded(upload: UploadFile, dest: Path, max_bytes: int) -> None:
    """Stream `upload` to `dest`, rejecting it once it exceeds `max_bytes`.

    Parameters
    ----------
    upload : UploadFile
        The incoming file upload.
    dest : Path
        Destination path to write to.
    max_bytes : int
        Maximum allowed upload size, in bytes.

    Raises
    ------
    HTTPException
        413, once the streamed byte count exceeds `max_bytes`. The
        partial file is removed rather than left on disk.
    """
    size = 0
    with dest.open("wb") as f:
        while chunk := await upload.read(_UPLOAD_CHUNK_BYTES):
            size += len(chunk)
            if size > max_bytes:
                f.close()
                dest.unlink(missing_ok=True)
                log_audit_event("oversized_request_rejected", field="upload", limit=max_bytes)
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds maximum size of {max_bytes} bytes",
                )
            f.write(chunk)


def _enforce_ingest_authorization(identity: VerifiedIdentity | None, config: AppConfig) -> None:
    """Reject an ingest request whose verified roles aren't allow-listed.

    A no-op unless `security.auth.enabled=True` **and** a verified
    identity was actually supplied. Ingestion stays wide-open by default
    when auth is disabled or when `insecure_dev_mode` let an
    unauthenticated caller through.

    Parameters
    ----------
    identity : VerifiedIdentity | None
        The verified caller identity, or `None`.
    config : AppConfig
        Application configuration.

    Raises
    ------
    HTTPException
        403, when `identity.roles` doesn't intersect `security.auth.ingest_roles`.
    """
    if not config.security.auth.enabled or identity is None:
        return
    allowed = set(config.security.auth.ingest_roles)
    if not allowed.intersection(identity.roles):
        log_audit_event(
            "authorization_denied",
            subject=pseudonymous_subject(identity.subject),
            action="ingest",
            tenant_id=identity.tenant_id,
        )
        raise HTTPException(
            status_code=403, detail="Caller's roles are not authorized to ingest documents"
        )


def _staging_dir(dest: Path) -> Path:
    """Return a unique per-upload staging directory, alongside `dest`.

    A sibling of `dest` (same filesystem/volume), so every install step
    in `_ingest_upload_atomically`, including the main file and any extracted
    image assets, is a same-volume, atomic `os.replace`, never a
    cross-filesystem copy+delete.

    Parameters
    ----------
    dest : Path
        The final, stable destination path.

    Returns
    -------
    Path
    """
    return dest.parent / f"{_TMP_UPLOAD_PREFIX}{uuid.uuid4().hex}"


def _install_staged_assets(staging_dir: Path, upload_dir: Path) -> None:
    """Promote any images `resolve_image_asset` extracted during staging into place.

    A PDF/DOCX loader with no pre-existing sibling `assets/` folder next
    to the file it's reading extracts its own embedded images and writes
    them there (`loaders/base.py:resolve_image_asset`). During a staged
    upload, "next to the file it's reading" is `staging_dir/assets/`, not
    the final `<dataset upload dir>/assets/` a persisted `source_anchor` (e.g.
    `"assets/report.pdf-figure-01.png"`, later resolved against the
    document's stable `source`) actually points at, so those files need
    moving into place before the staging directory is discarded, or the
    reference would dangle. A no-op when the document had no images to
    extract (no `assets/` subdirectory was ever created).

    Parameters
    ----------
    staging_dir : Path
        The per-upload staging directory ingestion just ran against.
    upload_dir : Path
        The dataset's upload directory, where extracted assets permanently
        live alongside that dataset's documents.
    """
    staged_assets = staging_dir / "assets"
    if not staged_assets.is_dir():
        return
    final_assets = upload_dir / "assets"
    final_assets.mkdir(exist_ok=True)
    for asset_file in staged_assets.iterdir():
        os.replace(asset_file, final_assets / asset_file.name)


async def _ingest_upload_atomically(
    upload: UploadFile,
    dest: Path,
    dataset_id: str,
    pipeline: IngestionPipeline,
    caller: IngestCallerContext | None,
    max_upload_bytes: int,
) -> dict[str, Any]:
    """Stream, ingest, and install an upload without ever writing directly to `dest`.

    Staged first under a unique per-request directory (`_staging_dir`),
    keeping `dest`'s own filename (only the parent directory is
    randomized). Loaders derive some metadata straight from the physical
    path they're given (a `path.stem` title fallback, and PDF/DOCX
    embedded-image naming via `loaders/base.py:resolve_image_asset`);
    keeping the filename identical means that metadata comes out correct
    with no loader change, and no `.upload-tmp-*` fragment can leak into
    it (`source_override` alone can't fix this, since it only overrides
    the final persisted `source` string, not a loader's own path-derived
    fields).

    Size-bounding, loader parsing, governance resolution, and the
    ingestion DB write all run against the staged file. Only once
    ingestion succeeds, and only if its checksum is still the stored one
    (see `_install_if_current`), are any extracted image assets promoted
    into `dest.parent/assets/` and the staged file installed as `dest`
    (`os.replace`). Any ingestion failure removes the whole staging
    directory, leaving an existing `dest`/`dest.parent/assets/` untouched.

    Parameters
    ----------
    upload : UploadFile
        The incoming file upload.
    dest : Path
        Final, stable destination path; the document's `source` identity.
    dataset_id : str
        Namespace tag stored on every chunk.
    pipeline : IngestionPipeline
        Ingestion pipeline to run the staged file through.
    caller : IngestCallerContext | None
        Governance context; see `IngestionPipeline.ingest_file`.
    max_upload_bytes : int
        Maximum allowed upload size, in bytes.

    Returns
    -------
    dict[str, Any]
        `IngestionPipeline.ingest_file`'s result dict.

    Raises
    ------
    HTTPException
        413, if the upload exceeds `max_upload_bytes`.
    IngestGovernanceError
        Propagated from `ingest_file` for the caller to map to a 403.
    """
    staging_dir = _staging_dir(dest)
    staging_dir.mkdir(parents=True)
    physical_path = staging_dir / dest.name
    try:
        await _save_upload_bounded(upload, physical_path, max_upload_bytes)
        # ingest_file is fully synchronous (disk I/O, chunking, embedding-model
        # inference, DB writes) and can run for the full ingestion duration.
        # Calling it directly on the event loop thread would block every other
        # in-flight request (/query, /health, open SSE streams) for that whole
        # time; run_in_threadpool offloads it the same way FastAPI would
        # auto-threadpool this route if it were a plain `def` instead of `async def`.
        result = await run_in_threadpool(
            pipeline.ingest_file,
            physical_path,
            dataset_id,
            caller=caller,
            source_override=str(dest),
        )
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    await run_in_threadpool(_install_if_current, pipeline, result, staging_dir, dest)
    shutil.rmtree(staging_dir, ignore_errors=True)
    return result


def _install_if_current(
    pipeline: IngestionPipeline, result: dict[str, Any], staging_dir: Path, dest: Path
) -> None:
    """Install the staged file and assets only if this upload's revision is still the stored one.

    Concurrent uploads of the same document can commit in one order and
    reach this step in the other; under the per-document install lock, the
    one whose checksum is no longer stored skips the install, so the file
    on disk always matches the committed chunks.
    """
    with pipeline.vectorstore.document_install_lock(result["document_id"]) as stored:
        if stored != result["checksum"]:
            logger.info(
                "upload_install_superseded",
                extra={"document_id": result["document_id"], "dest": str(dest)},
            )
            return
        _install_staged_assets(staging_dir, dest.parent)
        os.replace(staging_dir / dest.name, dest)


def _build_ingest_caller_context(
    identity: VerifiedIdentity | None, config: AppConfig
) -> IngestCallerContext | None:
    """Build the governance context `IngestionPipeline.ingest_file` resolves `tenant_id` from.

    `None` whenever there's no verified identity at all (JWT auth disabled,
    or `insecure_dev_mode` let an unauthenticated request through).
    Ingestion then behaves exactly as it did before this fix, matching
    every other identity-less ingestion path (the CLI, `make ingest`).

    Parameters
    ----------
    identity : VerifiedIdentity | None
        The verified caller identity, or `None`.
    config : AppConfig
        Application configuration; reads
        `security.authorization.cross_tenant_support_roles`, the same role
        list retrieval-time cross-tenant access already uses.

    Returns
    -------
    IngestCallerContext | None
    """
    if identity is None:
        return None
    privileged = bool(
        set(identity.roles) & set(config.security.authorization.cross_tenant_support_roles)
    )
    return IngestCallerContext(tenant_id=identity.tenant_id, is_privileged=privileged)


def _ingest_rate_limit_string() -> str:
    """Return a stricter per-minute budget than `/query`'s, for `/ingest`'s higher per-request cost.

    `/ingest` does file I/O, chunking, embedding-model inference, and DB
    writes per call, all considerably more expensive than a single
    retrieval+generation call. Budgeted at a quarter of the shared
    `security.rate_limit.requests_per_minute` value (minimum 1/minute)
    rather than reusing that same budget outright.
    """
    per_minute = max(1, get_config().security.rate_limit.requests_per_minute // 4)
    return f"{per_minute}/minute"


@router.post("/ingest", response_model=list[IngestResult])
@_limiter.limit(_ingest_rate_limit_string)
async def ingest(
    request: Request,
    dataset_id: str = Form(
        ..., max_length=200, description="Namespace tag stored on every chunk (e.g. 'techfusion')."
    ),
    files: list[UploadFile] = File(...),
    identity: VerifiedIdentity | None = Depends(get_current_identity),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    config: AppConfig = Depends(get_config),
) -> list[IngestResult]:
    """Save each upload to the dataset's directory under `UPLOAD_DIR` and ingest it.

    Parameters
    ----------
    request : Request
        The raw HTTP request, required by `slowapi`'s rate-limit decorator.
    dataset_id : str
        Namespace tag stored on every chunk.
    files : list[UploadFile]
        Uploaded files to ingest.
    identity : VerifiedIdentity | None
        The verified caller identity (see `get_current_identity`), or
        `None` when JWT auth is disabled.
    pipeline : IngestionPipeline
        Injected ingestion pipeline singleton.
    config : AppConfig
        Application configuration.

    Returns
    -------
    list[IngestResult]
        One result per uploaded file, in the same order.

    Raises
    ------
    HTTPException
        403, when an authenticated caller's document (via front matter, if
        any) specifies a `tenant_id` different from their own verified
        tenant and they hold no cross-tenant support role (see
        `rag.ingestion.governance`).
    """
    _enforce_ingest_authorization(identity, config)
    caller = _build_ingest_caller_context(identity, config)
    max_upload_bytes = config.security.dos_limits.max_upload_bytes
    results = []
    for upload in files:
        if not upload.filename:
            raise HTTPException(status_code=422, detail="Uploaded file is missing a filename")
        dest = _safe_upload_path(upload.filename, dataset_id)
        try:
            result = await _ingest_upload_atomically(
                upload, dest, dataset_id, pipeline, caller, max_upload_bytes
            )
        except IngestGovernanceError as exc:
            assert identity is not None  # caller is only non-None when identity is
            log_audit_event(
                "cross_tenant_attempt",
                subject=pseudonymous_subject(identity.subject),
                action="ingest",
                verified_tenant_id=identity.tenant_id,
            )
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        results.append(IngestResult(filename=upload.filename, **result))
    return results
