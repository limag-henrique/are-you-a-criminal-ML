#!/usr/bin/env python3
"""Build the WebP reference release used by the public similarity service."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from PIL import Image, ImageOps


@dataclass(frozen=True)
class ReleaseSummary:
    output_dir: Path
    published_count: int
    source_manifest_sha256: str
    embeddings_sha256: str | None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_aligned_path(value: object, aligned_root: Path, features_path: Path) -> Path:
    raw = str(value).strip()
    if not raw or raw.lower() == "nan":
        raise FileNotFoundError("aligned crop path is empty")
    path = Path(raw)
    candidates = [path] if path.is_absolute() else [aligned_root / path, aligned_root / path.name, features_path.parent / path, ROOT_DIR / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"aligned crop not found: {raw}")


def _write_webp(source: Path, target: Path, max_side: int, quality: int) -> None:
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        image.save(target, format="WEBP", quality=quality, method=6)


def build_release(
    features_path: Path,
    aligned_root: Path,
    output_dir: Path,
    *,
    embeddings_path: Path | None = None,
    max_side: int = 384,
    quality: int = 72,
    limit: int | None = None,
) -> ReleaseSummary:
    """Create an atomic WebP release for every eligible embedding row."""
    if max_side < 1:
        raise ValueError("max_side must be positive")
    if not 0 <= quality <= 100:
        raise ValueError("quality must be between zero and 100")
    if output_dir.exists():
        raise FileExistsError(f"release output already exists: {output_dir}")

    table = pd.read_csv(features_path)
    required = {"embedding_index", "subject_id", "aligned_path"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"features file is missing columns: {', '.join(sorted(missing))}")
    eligible = table.loc[table["embedding_index"].astype(int) >= 0].copy().reset_index(drop=True)
    if limit is not None:
        eligible = eligible.head(max(0, int(limit))).copy()
    if eligible.empty:
        raise ValueError("no eligible embeddings found for release")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-", dir=output_dir.parent))
    try:
        references_dir = stage_dir / "references"
        references_dir.mkdir()
        entries: list[dict[str, object]] = []
        for match_id, (_, row) in enumerate(eligible.iterrows()):
            source = _resolve_aligned_path(row["aligned_path"], aligned_root, features_path)
            filename = f"{match_id:06d}.webp"
            _write_webp(source, references_dir / filename, max_side=max_side, quality=quality)
            entries.append(
                {
                    "match_id": match_id,
                    "embedding_index": int(row["embedding_index"]),
                    "subject_id": str(row["subject_id"]),
                    "r2_key": f"references/{filename}",
                }
            )

        embeddings_hash = _sha256(embeddings_path) if embeddings_path and embeddings_path.is_file() else None
        manifest = {
            "version": 1,
            "source_manifest_sha256": _sha256(features_path),
            "embeddings_sha256": embeddings_hash,
            "image_format": "webp",
            "max_side": int(max_side),
            "quality": int(quality),
            "entries": entries,
        }
        (stage_dir / "gallery-release.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        stage_dir.replace(output_dir)
        return ReleaseSummary(
            output_dir=output_dir,
            published_count=len(entries),
            source_manifest_sha256=manifest["source_manifest_sha256"],
            embeddings_sha256=embeddings_hash,
        )
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the public WebP similarity-gallery release.")
    parser.add_argument("--features", type=Path, default=ROOT_DIR / "artifacts" / "embedding_manifest.csv")
    parser.add_argument("--aligned-root", type=Path, default=ROOT_DIR / "artifacts" / "aligned")
    parser.add_argument("--embeddings", type=Path, default=ROOT_DIR / "artifacts" / "embeddings.npy")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "criminalidadefacial" / "release")
    parser.add_argument("--max-side", type=int, default=384)
    parser.add_argument("--quality", type=int, default=72)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_release(
        args.features,
        args.aligned_root,
        args.out_dir,
        embeddings_path=args.embeddings,
        max_side=args.max_side,
        quality=args.quality,
        limit=args.limit,
    )
    print(json.dumps({key: str(value) if isinstance(value, Path) else value for key, value in asdict(summary).items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
