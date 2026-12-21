from __future__ import annotations

import pytest

from bvr.errors import ModelChecksumError, ModelUnavailableError
from bvr.models import (
    CAMPPUS_MODEL,
    GTCRN_MODEL,
    MODEL_ASSETS,
    SILERO_VAD_MODEL,
    TITANET_LARGE_MODEL,
    WESPEAKER_EN_R34_LM_MODEL,
    ensure_models,
    model_status,
)


def test_manifest_pins_checksums_and_sizes() -> None:
    assert {
        CAMPPUS_MODEL,
        SILERO_VAD_MODEL,
        TITANET_LARGE_MODEL,
        GTCRN_MODEL,
        WESPEAKER_EN_R34_LM_MODEL,
    }.issubset(MODEL_ASSETS)
    for asset in MODEL_ASSETS:
        assert len(asset.sha256) == 64
        assert asset.size > 0
        assert asset.url.startswith("https://")


def test_status_reports_missing_models_without_network(tmp_path) -> None:
    rows = model_status(tmp_path)
    assert len(rows) == len(MODEL_ASSETS)
    assert {r["key"] for r in rows} == {a.key for a in MODEL_ASSETS}
    assert "convtasnet_libri3mix_16k" in {r["key"] for r in rows}
    assert all(not row["present"] and not row["valid"] for row in rows)


def test_offline_mode_distinguishes_missing_and_corrupt_models(tmp_path) -> None:
    with pytest.raises(ModelUnavailableError):
        ensure_models(
            tmp_path, include_denoiser=False, include_semantic=False, download=False
        )
    (tmp_path / CAMPPUS_MODEL.filename).write_bytes(b"corrupt")
    with pytest.raises(ModelChecksumError):
        ensure_models(
            tmp_path, include_denoiser=False, include_semantic=False, download=False
        )
