#!/usr/bin/env python3
"""Unify all verified research contributions into two clean sibling folders
under D:\\Artigos:
  1. D:\\Artigos\\Weizenbaum2027_Pesquisa_Cientifica  (code, docs, configs, tests, aggregate results)
  2. D:\\Artigos\\Weizenbaum2027_Artigo_LaTeX         (LaTeX sources, style, figures, compiler, PDFs)

Non-destructive: never deletes or modifies files in ia-uspJailer or Revisao_TEA.
Strictly excludes photos, raw embeddings, .sensitive/, .checkpoints/, and row-level records.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

SRC = Path(r"D:\Artigos\ia-uspJailer")
ARTIGOS = Path(r"D:\Artigos")
RESEARCH_DIR = ARTIGOS / "Weizenbaum2027_Pesquisa_Cientifica"
ARTICLE_DIR = ARTIGOS / "Weizenbaum2027_Artigo_LaTeX"

sys.path.insert(0, str(SRC))
from research_audit_v2.second_phase.src.privacy_scan import write_privacy_report


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_file(src: Path, dst: Path, manifest: list[dict[str, str]], category: str) -> None:
    if not src.exists():
        print(f"SKIP (missing): {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    manifest.append({
        "category": category,
        "source": str(src),
        "destination": str(dst.relative_to(RESEARCH_DIR)),
        "bytes": str(dst.stat().st_size),
        "sha256": sha256(dst),
    })


def main() -> None:
    manifest: list[dict[str, str]] = []

    # Ensure directory skeletons exist
    for p in [
        RESEARCH_DIR / "code" / "scripts",
        RESEARCH_DIR / "code" / "configs",
        RESEARCH_DIR / "docs" / "protocols_and_evidence",
        RESEARCH_DIR / "docs" / "internal_specs",
        RESEARCH_DIR / "results" / "weizenbaum_2027_generated",
        RESEARCH_DIR / "results" / "weizenbaum_2027_generated_audit",
        RESEARCH_DIR / "results" / "weizenbaum_2027_archival_check",
        RESEARCH_DIR / "results" / "figures",
        ARTICLE_DIR / "figures",
        ARTICLE_DIR / "output",
    ]:
        p.mkdir(parents=True, exist_ok=True)

    # 1. Scripts & core code
    for rel in [
        "scripts/run_weizenbaum_generated_audit.py",
        "scripts/verify_weizenbaum_archival.py",
        "scripts/make_weizenbaum_figure.py",
    ]:
        copy_file(SRC / rel, RESEARCH_DIR / "code" / rel, manifest, "script")

    copy_file(
        SRC / "research_audit_v2" / "second_phase" / "configs" / "confirmatory_locked.yaml",
        RESEARCH_DIR / "code" / "configs" / "confirmatory_locked.yaml",
        manifest,
        "config",
    )
    copy_file(SRC / "requirements.txt", RESEARCH_DIR / "code" / "requirements.txt", manifest, "config")
    copy_file(
        SRC / "research_audit_v2" / "environment" / "requirements-lock.txt",
        RESEARCH_DIR / "code" / "requirements-lock.txt",
        manifest,
        "config",
    )

    # Copy clean research_audit_v2 Python source, configs, and tests (no .sensitive, .checkpoints, outputs)
    ra_src = SRC / "research_audit_v2"
    for item in sorted(ra_src.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(ra_src)
        parts = set(rel.parts)
        if parts & {".sensitive", ".checkpoints", "__pycache__", "outputs", "demographic_composition"}:
            continue
        if item.suffix.lower() not in {".py", ".yaml", ".yml", ".md", ".txt", ".json", "Dockerfile"}:
            if item.name != "Dockerfile":
                continue
        dst = RESEARCH_DIR / "code" / "research_audit_v2" / rel
        copy_file(item, dst, manifest, "research_audit_v2")

    # 2. Documentation (unified protocols, primary-source legal coding, ledger, review notes)
    for name in [
        "weizenbaum-2027-notice-evidence.md",
        "weizenbaum-2027-evidence-ledger.md",
        "weizenbaum-2027-generated-protocol.md",
        "weizenbaum-2027-review-notes.md",
        "weizenbaum-2027-venue-notes.md",
    ]:
        copy_file(
            SRC / "docs" / "manuscript" / name,
            RESEARCH_DIR / "docs" / "protocols_and_evidence" / name,
            manifest,
            "protocol_doc",
        )

    copy_file(
        SRC / "docs" / "manuscript" / "weizenbaum-2027-submission-spec.md",
        RESEARCH_DIR / "docs" / "internal_specs" / "weizenbaum-2027-submission-spec.md",
        manifest,
        "internal_spec",
    )
    copy_file(
        SRC / "docs" / "manuscript" / "Weizenbaum2027_Submission_Audit.json",
        RESEARCH_DIR / "docs" / "protocols_and_evidence" / "previous_docx_audit_reference.json",
        manifest,
        "audit_ref",
    )

    # 3. Privacy-passed aggregate results ONLY
    for folder, files in [
        ("weizenbaum_2027_generated", ["evidence.json", "run_manifest.json", "benchmark_resources.json"]),
        (
            "weizenbaum_2027_generated_audit",
            ["scientific_results.json", "paired_repeats.csv", "cutoff_sensitivity.csv", "runtime_metadata.json", "privacy_report.json"],
        ),
        ("weizenbaum_2027_archival_check", ["archival_verification.json", "privacy_report.json"]),
    ]:
        for fname in files:
            copy_file(
                SRC / "artifacts" / folder / fname,
                RESEARCH_DIR / "results" / folder / fname,
                manifest,
                f"results_{folder}",
            )

    # 4. Run privacy scan on copied results/
    findings = write_privacy_report(
        RESEARCH_DIR / "results",
        RESEARCH_DIR / "results" / "unified_results_privacy_report.json",
    )

    # 5. Also save unification manifest
    manifest_payload = {
        "unified_research_dir": str(RESEARCH_DIR),
        "article_latex_dir": str(ARTICLE_DIR),
        "total_files_copied": len(manifest),
        "privacy_scan_results_status": "passed" if not findings else "failed",
        "privacy_finding_count": len(findings),
        "files": manifest,
    }
    (RESEARCH_DIR / "docs" / "unification_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "total_files_copied": len(manifest),
        "privacy_scan_results_status": manifest_payload["privacy_scan_results_status"],
        "privacy_finding_count": len(findings),
    }, indent=2))


if __name__ == "__main__":
    main()
