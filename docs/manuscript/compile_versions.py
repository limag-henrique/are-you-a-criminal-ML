#!/usr/bin/env python3
"""Compile, audit, and package all unified LaTeX versions inside docs/manuscript/.

Versions:
  1. abstract  -> abstract_250w.tex            -> output/Abstract_250w_BLIND.pdf + output/Abstract.txt (<= 250 words)
  2. extended  -> extended_abstract_blind.tex  -> output/Weizenbaum2027_Extended_Abstract_BLIND.pdf (<= 5,500 chars PDF)
  3. full      -> full_article_blind.tex       -> output/Weizenbaum2027_Full_Article_BLIND.pdf (complete unified article)
  4. all       -> compiles all three + anonymity/limit audit + Overleaf ZIP package.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "output"
BUILD_DIR = HERE / ".build"

VERSIONS = {
    "abstract": {
        "tex": "abstract_250w.tex",
        "pdf_name": "Abstract_250w_BLIND.pdf",
        "label": "Short Abstract (max. 250 words)",
        "max_words": 250,
    },
    "extended": {
        "tex": "extended_abstract_blind.tex",
        "pdf_name": "Weizenbaum2027_Extended_Abstract_BLIND.pdf",
        "label": "Anonymized Extended Abstract (max. 5,500 chars PDF)",
        "max_pdf_chars": 5500,
    },
    "full": {
        "tex": "full_article_blind.tex",
        "pdf_name": "Weizenbaum2027_Full_Article_BLIND.pdf",
        "label": "Full Unified Article (LaTeX + TikZ + Tables + Vector Figs)",
    },
}

FORBIDDEN_PATTERNS = [
    r"\bhenrique\b",
    r"\blima\b",
    r"\bgusm[aã]o\b",
    r"\bufmg\b",
    r"\bzenodo\b",
    r"\bisbn\b",
    r"978-65-02-26124-8",
    r"21659240",
    r"21536403",
    r"21632858",
    r"0009-0003-5884-2489",
    r"\bgithub\b",
    r"\bkaggle\b",
    r"\blinkedin\b",
    r"\bhampf\b",
    r"previous publication",
    r"prior monograph",
    r"portuguese monograph",
    r"earlier version",
    r"paper-v1\.1-final",
    r"are-you-a-criminal",
    r"criminalidadefacial",
    r"ia-uspjailer",
    r"@[a-z0-9.-]+\.[a-z]{2,}",
]


def find_tectonic() -> Path:
    candidates = [
        shutil.which("tectonic"),
        r"C:\Users\Henrique Lima\.gemini\antigravity-ide\tools\tectonic.exe",
        str(Path.home() / ".gemini" / "antigravity-ide" / "tools" / "tectonic.exe"),
        str(Path.home() / ".local" / "bin" / "tectonic.exe"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    raise FileNotFoundError("tectonic.exe nao encontrado.")


def extract_pdf_info(pdf_path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"pages": None, "pymupdf_chars": None, "pypdf_chars": None, "metadata": {}, "text_pymupdf": ""}
    try:
        import pymupdf
        doc = pymupdf.open(pdf_path)
        info["pages"] = len(doc)
        full = "\n".join(page.get_text("text") for page in doc)
        norm = re.sub(r"[ \t]+", " ", full)
        norm_single = re.sub(r"\n{2,}", "\n", norm).strip()
        info["text_pymupdf"] = norm_single
        info["pymupdf_chars"] = len(norm_single)
        info["pymupdf_chars_no_newlines"] = len(norm_single.replace("\n", " "))
        info["words_pymupdf"] = len(norm_single.split())
        info["metadata"] = {k: str(v or "") for k, v in (doc.metadata or {}).items()}
        doc.close()
    except ImportError:
        pass
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf_path))
        if info["pages"] is None:
            info["pages"] = len(reader.pages)
        txt = "\n".join((p.extract_text() or "") for p in reader.pages)
        norm = re.sub(r"[ \t]+", " ", txt)
        norm_single = re.sub(r"\n{2,}", "\n", norm).strip()
        info["pypdf_chars"] = len(norm_single)
        info["pypdf_chars_no_newlines"] = len(norm_single.replace("\n", " "))
        if not info["metadata"] and reader.metadata:
            info["metadata"] = {str(k): str(v or "") for k, v in reader.metadata.items()}
    except ImportError:
        pass
    return info


def extract_abstract_body_words(tex_path: Path) -> tuple[str, int]:
    raw = tex_path.read_text(encoding="utf-8")
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", raw, re.S)
    if not m:
        return "", 0
    clean = m.group(1)
    for pat, rep in [
        (r"\\textit\{([^}]*)\}", r"\1"),
        (r"\\textbf\{([^}]*)\}", r"\1"),
        (r"\\text\{([^}]*)\}", r"\1"),
        (r"\$\\geq\$", "≥"),
        (r"\$\\leq\$", "≤"),
        (r"\$([^$]+)\$", r"\1"),
        (r"\\_", "_"),
        (r"\\%", "%"),
        (r"\\ ", " "),
        (r"--", "–"),
        (r"~", " "),
        (r"\\geq", "≥"),
        (r"\\leq", "≤"),
        (r"\\Delta", "Δ"),
    ]:
        clean = re.sub(pat, rep, clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean, len(clean.split())


def scan_anonymity(text: str, metadata: dict[str, str]) -> list[str]:
    blob = text + "\n" + "\n".join(f"{k}: {v}" for k, v in metadata.items())
    return [pat for pat in FORBIDDEN_PATTERNS if re.search(pat, blob, re.I)]


def compile_one(key: str, tectonic: Path) -> dict[str, Any]:
    spec = VERSIONS[key]
    tex_file = HERE / spec["tex"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [str(tectonic), "--keep-logs", "--outdir", str(BUILD_DIR), str(tex_file)]
    print(f"\n>>> Compilando [{key}]: {spec['label']} ...")
    proc = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        return {"key": key, "status": "FAILED", "returncode": proc.returncode, "stderr_tail": proc.stderr[-1200:]}

    built_pdf = BUILD_DIR / (Path(spec["tex"]).stem + ".pdf")
    final_pdf = OUT_DIR / spec["pdf_name"]
    shutil.copy2(built_pdf, final_pdf)

    pinfo = extract_pdf_info(final_pdf)
    text_for_scan = pinfo.pop("text_pymupdf", "") or tex_file.read_text(encoding="utf-8")
    anon_hits = scan_anonymity(text_for_scan, pinfo.get("metadata", {}))

    result: dict[str, Any] = {
        "key": key,
        "label": spec["label"],
        "status": "OK",
        "pdf": str(final_pdf.name),
        "bytes": final_pdf.stat().st_size,
        "pages": pinfo.get("pages"),
        "pymupdf_chars": pinfo.get("pymupdf_chars"),
        "pypdf_chars": pinfo.get("pypdf_chars"),
        "words_pymupdf": pinfo.get("words_pymupdf"),
        "metadata": pinfo.get("metadata"),
        "anonymity_hits": anon_hits,
        "anonymity_pass": len(anon_hits) == 0,
    }
    if key == "abstract":
        abs_txt, word_count = extract_abstract_body_words(tex_file)
        (OUT_DIR / "Abstract.txt").write_text(abs_txt + "\n", encoding="utf-8")
        result["abstract_txt_words"] = word_count
        result["limit_pass"] = word_count <= spec["max_words"]
        print(f"    Abstract.txt: {word_count} palavras (<= 250) -> {'PASS' if result['limit_pass'] else 'FAIL'}")

    if "max_pdf_chars" in spec:
        vals = [x for x in [pinfo.get("pymupdf_chars"), pinfo.get("pypdf_chars")] if x is not None]
        worst = max(vals) if vals else None
        result["worst_pdf_chars"] = worst
        result["limit_pass"] = worst is not None and worst <= spec["max_pdf_chars"]
        print(f"    PDF chars: pymupdf={pinfo.get('pymupdf_chars')}, pypdf={pinfo.get('pypdf_chars')} (<= 5500) -> {'PASS' if result['limit_pass'] else 'FAIL'}")

    print(f"    Paginas={result['pages']} | Bytes={result['bytes']:,} | Anonimato={'PASS' if result['anonymity_pass'] else f'FAIL {anon_hits}'}")
    return result


def build_overleaf_zip() -> dict[str, Any]:
    zip_path = OUT_DIR / "Weizenbaum2027_Overleaf_Complete.zip"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    include = [
        "sbc-weizenbaum.sty",
        "abstract_250w.tex",
        "extended_abstract_blind.tex",
        "full_article_blind.tex",
        "references_unified.bib",
        "figures/fig1_weizenbaum2027.png",
        "figures/fig1_weizenbaum2027.pdf",
        "figures/fig2_stability_curves.png",
        "figures/fig2_stability_curves.pdf",
        "README.md",
    ]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in include:
            p = HERE / rel
            if p.exists():
                zf.write(p, arcname=rel)
    print(f"\n>>> Pacote Overleaf criado: {zip_path.name} ({zip_path.stat().st_size:,} B)")
    return {"zip": zip_path.name, "bytes": zip_path.stat().st_size}


def clean_aux() -> None:
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
        print("Pasta temporaria .build removida.")
    else:
        print("Nada para limpar.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=["abstract", "extended", "full", "all", "clean"], default="all", nargs="?")
    args = parser.parse_args()
    if args.target == "clean":
        clean_aux()
        return

    tectonic = find_tectonic()
    print(f"Usando Tectonic: {tectonic}")
    targets = ["abstract", "extended", "full"] if args.target == "all" else [args.target]
    results = [compile_one(t, tectonic) for t in targets]
    extra = {"overleaf_zip": build_overleaf_zip()} if args.target == "all" else {}
    (OUT_DIR / "build_audit.json").write_text(json.dumps({"results": results, **extra}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RESUMO ===")
    all_ok = True
    for r in results:
        ok = r["status"] == "OK" and r.get("anonymity_pass", False) and r.get("limit_pass", True)
        all_ok = all_ok and ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {r['key']:10s} -> {r.get('pdf', 'ERR')} (paginas={r.get('pages')})")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
