"""Build the anonymous extended abstract from its Markdown and the venue template."""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt
from docx.text.paragraph import Paragraph


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "WIConf27_WordTemplate for extended abstracts.docx"
SOURCE = ROOT / "docs/manuscript/weizenbaum-2027-extended-abstract.md"


def build() -> None:
    doc = Document(TEMPLATE)
    patterns = {
        "title": doc.paragraphs[0],
        "keywords": doc.paragraphs[4],
        "heading": doc.paragraphs[5],
        "body": doc.paragraphs[6],
        "reference": next(p for p in doc.paragraphs if p.style.style_id == "References"),
    }
    body = doc.element.body
    section = body.sectPr
    for child in list(body):
        if child is not section:
            body.remove(child)

    reference_section = False
    visible = []
    for index, block in enumerate(SOURCE.read_text(encoding="utf-8").strip().split("\n\n")):
        if block.startswith("# ") and index == 0:
            role, block = "title", block[2:]
            doc.core_properties.title = block
        elif block.startswith("## "):
            role, block = "heading", block[3:]
            reference_section = block.endswith("References")
        elif block.startswith("Keywords: "):
            role = "keywords"
            if not 5 <= len(block.split(", ")) <= 7:
                raise ValueError("The template requires five to seven keywords.")
        else:
            role = "reference" if reference_section else "body"

        pattern = patterns[role]
        element = deepcopy(pattern._p)
        section.addprevious(element)
        paragraph = Paragraph(element, doc._body)
        paragraph.clear()
        for part_index, part in enumerate(block.split("*")):
            run = paragraph.add_run(part)
            italic = part_index % 2 == 1
            pattern_run = pattern.runs[1] if role == "reference" and italic else pattern.runs[0]
            if pattern_run._r.rPr is not None:
                run._r.insert(0, deepcopy(pattern_run._r.rPr))
            if role == "keywords":
                run.bold = False
        if role == "heading":
            paragraph.paragraph_format.keep_with_next = True
        visible.append(paragraph.text)

    footer = doc.sections[0].footer.paragraphs[0]
    doc.sections[0].footer_distance = Mm(9)
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), " PAGE ")
    run = footer.add_run("1")
    run.font.name, run.font.size = "Times New Roman", Pt(10)
    footer._p.append(field)
    field.append(run._r)

    for rel_id, rel in list(doc.part.rels.items()):
        if rel.reltype.endswith(("/image", "/footnotes")):
            del doc.part.rels[rel_id]
    for element in doc.settings.element.xpath("./w:footnotePr"):
        element.getparent().remove(element)
    for rel_id, rel in list(doc.part.package.rels.items()):
        if rel.reltype.endswith(("/extended-properties", "/custom-properties")):
            del doc.part.package.rels[rel_id]
    for attribute in ("author", "last_modified_by", "comments", "keywords", "subject"):
        setattr(doc.core_properties, attribute, "")
    doc.core_properties.language = "en-GB"
    doc.core_properties.revision = 1

    text = "\n\n".join(visible)
    if len(text) > 5500:
        raise ValueError(f"{len(text)} visible characters exceed the call's limit of 5,500.")
    if re.search(r"\b(?:ISBN|Zenodo)\b|\[INSERT", text, re.IGNORECASE):
        raise ValueError("The review copy contains a disallowed reference or drafting placeholder.")

    package = BytesIO()
    doc.save(package)
    saved = Document(package)
    if [paragraph.text for paragraph in saved.paragraphs] != visible:
        raise ValueError("The saved text differs from the counted text.")
    with ZipFile(package) as archive:
        forbidden = ("word/media/", "word/comments", "word/footnotes.xml", "word/embeddings/",
                     "docProps/app.xml", "docProps/custom.xml")
        if any(part.startswith(forbidden) for part in archive.namelist()):
            raise ValueError("Review copy contains unused content or annotations.")
        if b" PAGE " not in archive.read("word/footer1.xml"):
            raise ValueError("Page-number field is missing.")
    SOURCE.with_suffix(".docx").write_bytes(package.getvalue())
    print(f"Verified {len(text):,} characters including spaces, references and paragraph separators.")


if __name__ == "__main__":
    build()
