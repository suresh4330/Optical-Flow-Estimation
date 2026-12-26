"""External checkpoint resolution, SHA-256 verification, and resumable opt-in downloads."""

from __future__ import annotations

import logging
from pathlib import Path

from flowbench.exceptions import CheckpointMismatchError
from flowbench.io.download import download_with_resume
from flowbench.reproducibility import compute_sha256

logger = logging.getLogger(__name__)


def resolve_and_verify_weights(
    weights_path: Path,
    *,
    expected_sha256: str | None = None,
    download_url: str | None = None,
    allow_download: bool = False,
) -> tuple[Path, str]:
    """Ensure external checkpoint exists (atomic `.part` opt-in download) and verify SHA-256."""
    if not weights_path.is_file():
        if allow_download and download_url:
            weights_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading external weights from %s -> %s", download_url, weights_path)
            download_with_resume(
                download_url,
                weights_path,
                use_part_suffix=True,
                check_free_space=True,
            )
        else:
            raise CheckpointMismatchError(
                f"Pretrained weights not found at '{weights_path}'. "
                "Place the checkpoint in FLOW_WEIGHTS_DIR or set allow_download=true explicitly."
            )

    actual_sha = compute_sha256(weights_path)
    if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
        raise CheckpointMismatchError(
            f"SHA-256 mismatch for '{weights_path}': expected {expected_sha256}, got {actual_sha}."
        )
    return weights_path, actual_sha
