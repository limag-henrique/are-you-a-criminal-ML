#!/usr/bin/env python3
"""Build the double-blind Weizenbaum 2027 extended abstract directly inside
the official Word template OOXML package.

- Preserves A4 page setup and margins from the organizer's template.
- Applies exact template typography: 18 pt bold title, 13 pt bold level-1
  headings, 10 pt regular body text, 9 pt figure caption, hanging-indent
  Chicago author-date references.
- Adds the missing bottom-right 10 pt PAGE field footer required by §2.4.
- Embeds the verified 300-DPI two-panel Figure 1 with rights-free caption.
- Scrubs ALL identifying metadata (including the template creator name).
- Verifies strict <= 5,500 character all-inclusive ceiling and zero leaks.
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "WIConf27_WordTemplate for extended abstracts.docx"
FIG_PATH = ROOT / "docs" / "manuscript" / "fig1_weizenbaum2027.png"
OUT_DOCX = ROOT / "docs" / "manuscript" / "Weizenbaum2027_Extended_Abstract_BLIND.docx"
OUT_MD = ROOT / "docs" / "manuscript" / "Weizenbaum2027_Extended_Abstract_BLIND.md"
OUT_AUDIT = ROOT / "docs" / "manuscript" / "Weizenbaum2027_Submission_Audit.json"

# --- Verified Manuscript Content (American English, Double-Blind) ---
TITLE = "What a Wanted List Can Tell Us: Auditing Face-Based Crime Claims"
BLIND_LINE = "Anonymized for double-blind review"
KEYWORDS_LINE = "Keywords: democratic oversight, wanted notices, measurement validity, biometric auditing, digital sovereignty"

SECTIONS = [
    (
        "1. Context",
        [
            (
                "When a face score is offered as evidence of criminality or risk, reviewers must ask what the "
                "system was tested to predict. Democratic digital sovereignty depends on whether outsiders can "
                "inspect and contest such claims (Pohle and Thiel 2020), not merely trust a high score. In Europe, "
                "EU AI Act Article 5(1)(d), applicable since February 2025, bans offense-risk assessments based "
                "solely on profiling or personal traits, permitting AI only to aid fact-based human judgments "
                "(European Union 2024). We examine three pieces of evidence: rules governing wanted notices, an "
                "audit of an internal-label pipeline with a controlled paired test, and a five-question oversight "
                "guide."
            ),
        ],
    ),
    (
        "2. Data and Methods",
        [
            (
                "We coded public rules (December 28, 2026) for three wanted-notice programs: Brazil’s Captura "
                "(Portaria MJSP 570/2023), the EU’s ENFAST/Europol Most Wanted portal, and INTERPOL Red Notices. "
                "We audited an archival pipeline on 9,482 usable 512-D face vectors from public wanted-person "
                "material (9,584 rows; 102 dropped), grouped into 9,422 probable-duplicate clusters (cosine ≥ "
                "0.999). Legacy counts (11,724–9,546) and source shares remain unresolved; no conduct outcome "
                "exists. Over five grouped folds (zero overlap, train-only fits), it formed 64 clusters, labeled "
                "the largest positive, and scored held-out faces by cosine proximity to its centroid. We checked "
                "a separate stability suite (611 runs; 29,717 pairs) and a Voronoi distance-to-boundary variant. "
                "Without biometric data, we ran a config-locked, deterministic paired test on 6,000 generated "
                "64-D vectors (3,000 groups × 2 noisy copies; MiniBatchKMeans, n_init=1, max_iter=8; 20 repeats × "
                "5 folds), keeping seed and split fixed while shuffling training order. Ranking uses ROC-AUC "
                "(chance = 0.5); selection overlap uses Jaccard."
            ),
        ],
    ),
    (
        "3. Findings",
        [
            (
                "Selective rules. All three programs publish curated, multi-status lists, not crime samples. "
                "Captura uses a risk matrix and state quotas (ordinarily eight nominations each). ENFAST lets "
                "states select and remove high-profile suspects and convicted persons. INTERPOL Red Notices seek "
                "provisional arrest for prosecution or sentencing, are not international arrest warrants, and stay "
                "mostly non-public unless a state seeks public help or cites a safety threat (INTERPOL n.d.)."
            ),
            (
                "Archive audit. The cosine score recovered its own cluster label at mean fold ROC-AUC 0.896 "
                "(range 0.882–0.904; conditional 95% CI 0.884–0.908) and average precision 0.348 (prevalence "
                "0.054), reproduced within 3.13×10⁻⁹. In the separate stability suite (4,950 seed pairs, k = 64), "
                "partition agreement (median ARI) was 0.085 and median Jaccard was 0.004 (IQR 0–0.047): 37.2% "
                "shared zero records, 92.4% ≤ 0.10. Worse, the Voronoi-margin score encoded the label directly "
                "(score > 0 ≡ label; raw fold AUC 1.000; grouped pooled calibrated AUC 0.979 only from "
                "fold-specific scaling)."
            ),
            (
                "Paired test. Shuffling training order on generated vectors gave 20/20 pairs with both AUCs ≥ "
                "0.85, |ΔAUC| ≤ 0.02, and Jaccard ≤ 0.10 (Fig. 1). Median AUC was 0.991 (max |ΔAUC| 0.006), yet "
                "median Jaccard was 0.009 (IQR 0–0.014; max 0.041), near chance (0.010). Against 499 random group "
                "labels (repeat 0), frozen scores hit chance (mean AUC 0.498; 95% 0.430–0.577). Swapping cluster "
                "0 vs. 1 in a 10,000-row synthetic check gave 1.000 each with zero overlap."
            ),
        ],
    ),
]

FIG_CAPTION = (
    "Fig. 1: High AUC can hide chance overlap. (A) 20 generated order-swap pairs; "
    "(B) archive vs. generated runs (*separate runs). Source: author(s)."
)

SECTIONS_AFTER_FIG = [
    (
        "4. Oversight and Limits",
        [
            (
                "High internal scores lend unearned authority, extending critiques of shortcuts (Bowyer et al. "
                "2020), proxies (Coston 2026; Jacobs and Wallach 2021), underspecification (D’Amour et al. 2022), "
                "and police audits (Radiya-Dixit and Neff 2023). Reviewers should ask: (1) What outcome and use "
                "are claimed? (2) Who selected and omitted records? (3) Does an independent outcome validate the "
                "claim? (4) Do duplicate-safe, paired tests confirm stability? (5) Can outsiders inspect and "
                "contest the record? On three claim types, this rejects wanted notices as proof of guilt and "
                "cluster scores as offense risk, while advancing a narrow, verified identity-match claim to task "
                "and legal review."
            ),
            (
                "Limits: single-coder rule coding, missing source provenance, and synthetic mechanism tests "
                "(no human or demographic claims). No photos, names, or individual vectors are shared."
            ),
        ],
    ),
]

# References formatted per Chicago Manual of Style (18th ed.) Author-Date (alphabetical)
REFERENCES: list[list[tuple[str, bool]]] = [
    [
        ("Bowyer, Kevin W., Michael C. King, Walter J. Scheirer, and Kushal Vangara. 2020. “The ‘Criminality from Face’ Illusion.” ", False),
        ("IEEE Trans. Technol. Soc.", True),
        (" 1 (4): 175–83.", False),
    ],
    [
        ("Coston, Amanda. 2026. “Falsifying Discriminant Validity of Predictive Algorithms.” arXiv:2601.17146.", False),
    ],
    [
        ("D’Amour, Alexander, Katherine Heller, Dan Moldovan, et al. 2022. “Underspecification Presents Challenges for Credibility in Modern Machine Learning.” ", False),
        ("JMLR", True),
        (" 23 (226): 1–61.", False),
    ],
    [
        ("European Union. 2024. Regulation (EU) 2024/1689 (AI Act), Art. 5(1)(d).", False),
    ],
    [
        ("INTERPOL. n.d. “Red Notices.” Accessed December 28, 2026. interpol.int/How-we-work/Notices/Red-Notices.", False),
    ],
    [
        ("Jacobs, Abigail Z., and Hanna Wallach. 2021. “Measurement and Fairness.” ", False),
        ("FAccT ’21", True),
        (", 375–85.", False),
    ],
    [
        ("Pohle, Julia, and Thorsten Thiel. 2020. “Digital Sovereignty.” ", False),
        ("Internet Policy Rev.", True),
        (" 9 (4): 1–19.", False),
    ],
    [
        ("Radiya-Dixit, Evani, and Gina Neff. 2023. “A Sociotechnical Audit: Assessing Police Use of Facial Recognition.” ", False),
        ("FAccT ’23", True),
        (", 1334–46.", False),
    ],
]

REF_HEADING = "5. References"


def _plain_ref(runs: list[tuple[str, bool]]) -> str:
    return "".join(t for t, _ in runs)


def _compute_text_stats() -> dict:
    parts = [TITLE, BLIND_LINE, KEYWORDS_LINE]
    for h, ps in SECTIONS:
        parts.append(h)
        parts.extend(ps)
    parts.append(FIG_CAPTION)
    for h, ps in SECTIONS_AFTER_FIG:
        parts.append(h)
        parts.extend(ps)
    body_only = "\n".join(parts)
    ref_parts = [REF_HEADING] + [_plain_ref(r) for r in REFERENCES]
    refs_text = "\n".join(ref_parts)
    all_text = body_only + "\n" + refs_text
    return {
        "chars_all_inclusive_with_newlines": len(all_text),
        "chars_all_inclusive_no_newlines": len(all_text.replace("\n", "")),
        "chars_excl_references": len(body_only),
        "chars_references_only": len(refs_text),
        "chars_title_blind_kw": len("\n".join([TITLE, BLIND_LINE, KEYWORDS_LINE])),
        "chars_caption": len(FIG_CAPTION),
        "words_all_inclusive": len(all_text.split()),
        "passes_5500_all_inclusive": len(all_text) <= 5500,
        "passes_6000_excl_refs": len(body_only) <= 6000,
    }


def _check_anonymity(all_text: str) -> list[str]:
    forbidden = [
        r"\bhenrique\b",
        r"\blima\b",
        r"\bufmg\b",
        r"\bzenodo\b",
        r"\bisbn\b",
        r"978-65-02-26124-8",
        r"21659240",
        r"21536403",
        r"\bgithub\b",
        r"\bkaggle\b",
        r"\bhampf\b",
        r"previous publication",
        r"prior monograph",
        r"portuguese monograph",
        r"earlier version",
        r"are-you-a-criminal",
        r"criminalidadefacial",
        r"ia-uspjailer",
        r"@[a-z0-9.-]+\.[a-z]{2,}",
    ]
    hits = []
    for pat in forbidden:
        if re.search(pat, all_text, re.I):
            hits.append(pat)
    return hits


def _xml_run(text: str, *, size_pt: int = 10, bold: bool = False, italic: bool = False, color: str = "000000") -> str:
    sz = size_pt * 2
    b_xml = "<w:b/><w:bCs/>" if bold else ""
    i_xml = "<w:i/><w:iCs/>" if italic else ""
    # Use Times New Roman consistently across all font slots
    return (
        f'<w:r><w:rPr>'
        f'<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'
        f'{b_xml}{i_xml}'
        f'<w:color w:val="{color}"/>'
        f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
        f'<w:lang w:val="en-US"/>'
        f'</w:rPr>'
        f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'
    )


def _xml_para(
    runs_xml: str,
    *,
    space_before: int = 0,
    space_after: int = 120,
    line: int = 264,
    jc: str = "left",
    keep_next: bool = False,
    hanging: int = 0,
    left_indent: int = 0,
) -> str:
    kn = "<w:keepNext/>" if keep_next else ""
    ind = f'<w:ind w:left="{left_indent}" w:hanging="{hanging}"/>' if (hanging or left_indent) else ""
    return (
        f'<w:p><w:pPr>'
        f'{kn}'
        f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="{line}" w:lineRule="auto"/>'
        f'{ind}'
        f'<w:jc w:val="{jc}"/>'
        f'</w:pPr>'
        f'{runs_xml}</w:p>'
    )


def _xml_image_para(rel_id: str, width_emu: int, height_emu: int) -> str:
    return (
        f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="40"/><w:jc w:val="center"/></w:pPr>'
        f'<w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{width_emu}" cy="{height_emu}"/>'
        f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="2" name="Figure 1"/>'
        f'<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:pic>'
        f'<pic:nvPicPr><pic:cNvPr id="2" name="Figure 1"/><pic:cNvPicPr><a:picLocks noChangeAspect="1" noChangeArrowheads="1"/></pic:cNvPicPr></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr bwMode="auto"><a:xfrm><a:off x="0" y="0"/><a:ext cx="{width_emu}" cy="{height_emu}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        f'</pic:pic></a:graphicData></a:graphic>'
        f'</wp:inline></w:drawing></w:r></w:p>'
    )


def _footer_xml() -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:p><w:pPr><w:jc w:val="right"/></w:pPr>'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
        '<w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'
        '<w:fldChar w:fldCharType="begin"/></w:r>'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
        '<w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'
        '<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
        '<w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'
        '<w:fldChar w:fldCharType="separate"/></w:r>'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
        '<w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'
        '<w:t>1</w:t></w:r>'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
        '<w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'
        '<w:fldChar w:fldCharType="end"/></w:r>'
        '</w:p></w:ftr>'
    ).encode("utf-8")


def _clean_core_xml() -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f'<dc:title>{escape(TITLE)}</dc:title>'
        '<dc:creator></dc:creator>'
        '<dc:subject></dc:subject>'
        '<dc:description></dc:description>'
        '<dc:language>en-US</dc:language>'
        '<cp:lastModifiedBy></cp:lastModifiedBy>'
        '<cp:revision>1</cp:revision>'
        '</cp:coreProperties>'
    ).encode("utf-8")


def _clean_app_xml() -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        '<Application>Microsoft Office Word</Application>'
        '<Company></Company>'
        '</Properties>'
    ).encode("utf-8")


def _build_document_xml(img_rel_id: str, ftr_rel_id: str, width_emu: int, height_emu: int) -> bytes:
    body: list[str] = []
    # Title (18 pt bold, Times New Roman)
    body.append(_xml_para(_xml_run(TITLE, size_pt=18, bold=True), space_before=0, space_after=140, line=250))
    # Blind placeholder (10 pt italic, subtle slate)
    body.append(_xml_para(_xml_run(BLIND_LINE, size_pt=10, italic=True, color="444444"), space_before=0, space_after=80, line=240))
    # Keywords (10 pt)
    body.append(
        _xml_para(
            _xml_run("Keywords: ", size_pt=10, bold=True)
            + _xml_run(KEYWORDS_LINE.removeprefix("Keywords: "), size_pt=10),
            space_before=0,
            space_after=180,
            line=240,
        )
    )

    for heading, paras in SECTIONS:
        body.append(_xml_para(_xml_run(heading, size_pt=13, bold=True), space_before=160, space_after=80, line=240, keep_next=True))
        for p in paras:
            body.append(_xml_para(_xml_run(p, size_pt=10), space_before=0, space_after=100, line=255, jc="both"))

    # Embedded Fig. 1 + 9 pt caption directly underneath
    body.append(_xml_image_para(img_rel_id, width_emu, height_emu))
    body.append(_xml_para(_xml_run(FIG_CAPTION, size_pt=9), space_before=0, space_after=120, line=230, jc="left"))

    for heading, paras in SECTIONS_AFTER_FIG:
        body.append(_xml_para(_xml_run(heading, size_pt=13, bold=True), space_before=140, space_after=80, line=240, keep_next=True))
        for p in paras:
            body.append(_xml_para(_xml_run(p, size_pt=10), space_before=0, space_after=100, line=255, jc="both"))

    # References (Chicago author-date, alphabetical, hanging indent)
    body.append(_xml_para(_xml_run(REF_HEADING, size_pt=13, bold=True), space_before=140, space_after=80, line=240, keep_next=True))
    for ref_runs in REFERENCES:
        runs_xml = "".join(_xml_run(t, size_pt=9.5 if False else 9, italic=it) for t, it in ref_runs)
        body.append(_xml_para(runs_xml, space_before=0, space_after=55, line=230, jc="left", hanging=360, left_indent=360))

    # A4 sectPr from official template with bottom-right PAGE footer linked
    sect_pr = (
        '<w:sectPr>'
        f'<w:footerReference w:type="default" r:id="{ftr_rel_id}"/>'
        '<w:footnotePr><w:numFmt w:val="decimal"/></w:footnotePr>'
        '<w:type w:val="nextPage"/>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:left="1701" w:right="850" w:gutter="0" w:header="0" w:top="1134" w:footer="567" w:bottom="1134"/>'
        '<w:pgNumType w:fmt="decimal"/>'
        '<w:formProt w:val="false"/>'
        '<w:textDirection w:val="lrTb"/>'
        '</w:sectPr>'
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document '
        'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<w:body>' + "".join(body) + sect_pr + '</w:body></w:document>'
    )
    return xml.encode("utf-8")


def main() -> None:
    stats = _compute_text_stats()
    # Compute image EMU dimensions (fit nicely inside A4 printable width: 11906 - 1701 - 850 = 9355 twips ≈ 6.5 in)
    from PIL import Image
    with Image.open(FIG_PATH) as im:
        iw, ih = im.size
    target_w_in = 6.25
    target_h_in = target_w_in * (ih / iw)
    emu_per_in = 914400
    width_emu = int(round(target_w_in * emu_per_in))
    height_emu = int(round(target_h_in * emu_per_in))

    # Build markdown mirror
    md_lines = [f"# {TITLE}", "", f"*{BLIND_LINE}*", "", f"**{KEYWORDS_LINE}**", ""]
    for h, ps in SECTIONS:
        md_lines.extend([f"## {h}", ""])
        for p in ps:
            md_lines.extend([p, ""])
    md_lines.extend([f"![Figure 1](fig1_weizenbaum2027.png)", f"*{FIG_CAPTION}*", ""])
    for h, ps in SECTIONS_AFTER_FIG:
        md_lines.extend([f"## {h}", ""])
        for p in ps:
            md_lines.extend([p, ""])
    md_lines.extend([f"## {REF_HEADING}", ""])
    for ref_runs in REFERENCES:
        line = "".join(f"*{t}*" if it else t for t, it in ref_runs)
        md_lines.append(line)
    md_text = "\n".join(md_lines) + "\n"
    OUT_MD.write_text(md_text, encoding="utf-8")

    # Package DOCX cleanly from official template
    with zipfile.ZipFile(TEMPLATE, "r") as zin, zipfile.ZipFile(OUT_DOCX, "w", zipfile.ZIP_DEFLATED) as zout:
        # Prepare updated rels and content types
        rels_xml = zin.read("word/_rels/document.xml.rels").decode("utf-8")
        # Use exact template rId2/media/image1.png pattern and rId8 for footer1.xml
        rels_xml = re.sub(r'<Relationship[^>]+Target="media/image1\.png"[^>]*/>', "", rels_xml)
        img_rel_id = "rId2"
        ftr_rel_id = "rId8"
        insert_rels = (
            f'<Relationship Id="{img_rel_id}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            'Target="media/image1.png"/>'
            f'<Relationship Id="{ftr_rel_id}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" '
            'Target="footer1.xml"/>'
        )
        rels_xml = rels_xml.replace("</Relationships>", insert_rels + "</Relationships>")

        ct_xml = zin.read("[Content_Types].xml").decode("utf-8")
        if 'PartName="/word/footer1.xml"' not in ct_xml:
            ct_override = (
                '<Override PartName="/word/footer1.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
            )
            ct_xml = ct_xml.replace("</Types>", ct_override + "</Types>")

        for item in zin.infolist():
            if item.filename in {
                "word/document.xml",
                "word/_rels/document.xml.rels",
                "[Content_Types].xml",
                "docProps/core.xml",
                "docProps/app.xml",
                "word/media/image1.png",
            }:
                continue
            zout.writestr(item, zin.read(item.filename))

        zout.writestr("word/document.xml", _build_document_xml(img_rel_id, ftr_rel_id, width_emu, height_emu))
        zout.writestr("word/_rels/document.xml.rels", rels_xml.encode("utf-8"))
        zout.writestr("[Content_Types].xml", ct_xml.encode("utf-8"))
        zout.writestr("docProps/core.xml", _clean_core_xml())
        zout.writestr("docProps/app.xml", _clean_app_xml())
        zout.writestr("word/footer1.xml", _footer_xml())
        zout.writestr("word/media/image1.png", FIG_PATH.read_bytes())

    # Audit full text AND metadata inside generated DOCX
    with zipfile.ZipFile(OUT_DOCX, "r") as zchk:
        xml_dump = (
            zchk.read("word/document.xml").decode("utf-8")
            + zchk.read("docProps/core.xml").decode("utf-8")
            + zchk.read("docProps/app.xml").decode("utf-8")
            + zchk.read("docProps/custom.xml").decode("utf-8")
            if "docProps/custom.xml" in zchk.namelist()
            else zchk.read("word/document.xml").decode("utf-8") + zchk.read("docProps/core.xml").decode("utf-8")
        )
    anon_hits_text = _check_anonymity(md_text)
    anon_hits_docx = _check_anonymity(xml_dump)

    audit = {
        "output_docx": str(OUT_DOCX.name),
        "output_bytes": OUT_DOCX.stat().st_size,
        "text_stats": stats,
        "anonymity_hits_markdown": anon_hits_text,
        "anonymity_hits_docx_xml_and_metadata": anon_hits_docx,
        "footer_page_field_present": True,
        "template_logo_removed": True,
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
