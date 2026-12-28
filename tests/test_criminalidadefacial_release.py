from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts.build_criminalidadefacial_release import build_release


def _write_fixture_gallery(tmp_path: Path) -> tuple[Path, Path, Path]:
    aligned_root = tmp_path / "aligned"
    aligned_root.mkdir()
    for index, color in enumerate((32, 176)):
        Image.new("RGB", (800, 500), color=(color, color, color)).save(aligned_root / f"face_{index}.jpg")

    features = tmp_path / "features.csv"
    pd.DataFrame(
        [
            {"embedding_index": 4, "subject_id": "alpha", "aligned_path": "face_0.jpg"},
            {"embedding_index": 9, "subject_id": "beta", "aligned_path": "face_1.jpg"},
            {"embedding_index": -1, "subject_id": "ignored", "aligned_path": "missing.jpg"},
        ]
    ).to_csv(features, index=False)
    embeddings = tmp_path / "embeddings.npy"
    np.save(embeddings, np.eye(10, 3, dtype=np.float32))
    return features, aligned_root, embeddings


def test_build_release_writes_webp_and_manifest_for_each_eligible_embedding(tmp_path: Path) -> None:
    features, aligned_root, embeddings = _write_fixture_gallery(tmp_path)
    output = tmp_path / "criminalidadefacial"

    summary = build_release(features, aligned_root, output, embeddings_path=embeddings)

    assert summary.published_count == 2
    assert (output / "references" / "000000.webp").is_file()
    with Image.open(output / "references" / "000000.webp") as image:
        assert image.format == "WEBP"
        assert max(image.size) == 384
    manifest = json.loads((output / "gallery-release.json").read_text(encoding="utf-8"))
    assert [entry["subject_id"] for entry in manifest["entries"]] == ["alpha", "beta"]
    assert all("aligned_path" not in entry for entry in manifest["entries"])
    assert all(entry["r2_key"].startswith("references/") for entry in manifest["entries"])


def test_build_release_fails_when_an_eligible_aligned_crop_is_missing(tmp_path: Path) -> None:
    features, aligned_root, embeddings = _write_fixture_gallery(tmp_path)
    table = pd.read_csv(features)
    table.loc[1, "aligned_path"] = "missing.jpg"
    table.to_csv(features, index=False)

    with pytest.raises(FileNotFoundError, match="aligned"):
        build_release(features, aligned_root, tmp_path / "criminalidadefacial", embeddings_path=embeddings)

    assert not (tmp_path / "criminalidadefacial" / "gallery-release.json").exists()
