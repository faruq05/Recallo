"""Report downloads. Word and Excel files are small zip archives of XML, written directly."""
import csv
import io
import re
import zipfile
from xml.sax.saxutils import escape

XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
BAD = re.compile(r"[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def xml(text) -> str:
    return escape(BAD.sub("", str(text)), {'"': "&quot;"})


def _zip(parts: dict) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, body in parts.items():
            archive.writestr(name, XML + body)
    return buffer.getvalue()


def _package(main: str, main_type: str, extra_types: str = "") -> dict:
    return {
        "[Content_Types].xml":
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f'<Override PartName="/{main}" ContentType="application/vnd.openxmlformats-officedocument.{main_type}"/>'
            f"{extra_types}</Types>",
        "_rels/.rels":
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            f'officeDocument" Target="{main}"/></Relationships>',
    }


def references(report: dict) -> list:
    lines = []
    for s in report["sources"]:
        who = ", ".join(filter(None, [s.get("authors"), str(s.get("year") or "")]))
        lines.append(f"[P{s['n']}] {s['title']}{f' ({who})' if who else ''}. File: {s['filename']}")
    return lines


# Word -----------------------------------------------------------------------------

def _runs(text: str) -> str:
    """Inline **bold** and *italics*; other Markdown marks are dropped."""
    out = []
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*\n]+\*)", text.replace("`", "")):
        if not part:
            continue
        style = ""
        if part.startswith("**") and part.endswith("**"):
            part, style = part[2:-2], "<w:b/>"
        elif len(part) > 2 and part.startswith("*") and part.endswith("*"):
            part, style = part[1:-1], "<w:i/>"
        out.append(f'<w:r><w:rPr>{style}</w:rPr><w:t xml:space="preserve">{xml(part)}</w:t></w:r>')
    return "".join(out)


def _paragraph(text: str, style: str = "") -> str:
    props = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{props}{_runs(text)}</w:p>"


def _markdown(text: str) -> str:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        bullet = re.match(r"(?:[-*•]|\d+\.)\s+(.*)", line)
        if bullet:
            out.append(_paragraph("•  " + bullet.group(1), "Bullet"))
        else:
            out.append(_paragraph(re.sub(r"^#+\s*", "", line)))
    return "".join(out)


def _word_table(table: dict) -> str:
    width = 14000 // len(table["columns"])

    def row(cells, header=False):
        out = []
        for cell in cells:
            lines = cell.split("\n") or [""]
            body = "".join(_paragraph(f"**{line}**" if header and line else line, "Cell") for line in lines)
            out.append(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/></w:tcPr>{body}</w:tc>')
        repeat = "<w:trPr><w:tblHeader/></w:trPr>" if header else ""
        return f"<w:tr>{repeat}{''.join(out)}</w:tr>"

    borders = "".join(f'<w:{side} w:val="single" w:sz="4" w:color="999999"/>'
                      for side in ("top", "left", "bottom", "right", "insideH", "insideV"))
    grid = "".join(f'<w:gridCol w:w="{width}"/>' for _ in table["columns"])
    return (f'<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/><w:tblBorders>{borders}</w:tblBorders></w:tblPr>'
            f"<w:tblGrid>{grid}</w:tblGrid>{row(table['columns'], True)}"
            f"{''.join(row(r) for r in table['rows'])}</w:tbl>") + "<w:p/>"


def docx(report: dict, container_name: str) -> bytes:
    body = [_paragraph(report["title"], "Title"),
            _paragraph(f"{container_name}  ·  {report['created_at'][:10]}", "Subtitle")]
    content = report["content"]
    for item in content.get("sections", []):
        body.append(_paragraph(item["title"], f"Heading{1 if item['level'] == 2 else 2}"))
        if item.get("badge"):
            body.append(_paragraph(f"**{item['badge']}**"))
        if item.get("meta"):
            body.append(_paragraph("   ".join(f"{k}: {v}" for k, v in item["meta"])))
        body.append(_markdown(item.get("markdown", "")))
        if item.get("table"):
            body.append(_word_table(item["table"]))
    if content.get("workflow"):
        body.append(_paragraph("Workflow", "Heading1"))
        body.append(_paragraph("  →  ".join(content["workflow"])))
    body.append(_paragraph("Sources", "Heading1"))
    body.extend(_paragraph(line) for line in references(report))
    wide = any(s.get("table") for s in content.get("sections", []))
    size = 'w:w="16838" w:h="11906" w:orient="landscape"' if wide else 'w:w="11906" w:h="16838"'
    w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'

    def style(ident, name, size_half, bold=False, extra=""):
        weight = "<w:b/>" if bold else ""
        return (f'<w:style w:type="paragraph" w:styleId="{ident}"><w:name w:val="{name}"/>'
                f'<w:pPr><w:spacing w:before="{120 if bold else 0}" w:after="120"/>{extra}</w:pPr>'
                f'<w:rPr>{weight}<w:sz w:val="{size_half}"/></w:rPr></w:style>')

    parts = _package("word/document.xml", "wordprocessingml.document.main+xml",
                     '<Override PartName="/word/styles.xml" ContentType="application/'
                     'vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>')
    parts["word/_rels/document.xml.rels"] = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/></Relationships>')
    parts["word/styles.xml"] = (
        f"<w:styles {w}>" + style("Normal", "Normal", 21) + style("Title", "Title", 40, True)
        + style("Subtitle", "Subtitle", 20) + style("Heading1", "heading 1", 30, True, '<w:outlineLvl w:val="0"/>')
        + style("Heading2", "heading 2", 24, True, '<w:outlineLvl w:val="1"/>')
        + style("Bullet", "List Bullet", 21, False, '<w:ind w:left="360" w:hanging="200"/>')
        + style("Cell", "Table Cell", 16) + "</w:styles>")
    parts["word/document.xml"] = (
        f"<w:document {w}><w:body>{''.join(body)}<w:sectPr><w:pgSz {size}/>"
        '<w:pgMar w:top="1000" w:right="1000" w:bottom="1000" w:left="1000"/></w:sectPr></w:body></w:document>')
    return _zip(parts)


# Spreadsheets ---------------------------------------------------------------------

def _first_table(report: dict) -> list:
    for item in report["content"].get("sections", []):
        if item.get("table"):
            table = item["table"]
            return [table["columns"], *table["rows"]]
    return []


def csv_file(report: dict) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    for row in [*_first_table(report), [], ["Sources"], *[[line] for line in references(report)]]:
        # A leading =, +, - or @ would run as a formula when the file is opened.
        writer.writerow([f"'{c}" if c[:1] in ("=", "+", "-", "@", "\t") else c for c in row])
    return buffer.getvalue().encode("utf-8-sig")


def xlsx(report: dict) -> bytes:
    def sheet(rows, width):
        out = []
        for number, row in enumerate(rows, 1):
            cells = "".join(
                f'<c t="inlineStr" s="{1 if number == 1 else 0}"><is><t xml:space="preserve">{xml(c[:32000])}</t></is></c>'
                for c in row)
            out.append(f'<row r="{number}">{cells}</row>')
        columns = max((len(r) for r in rows), default=1)
        return ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" state="frozen"/>'
                f'</sheetView></sheetViews><cols><col min="1" max="{columns}" width="{width}" customWidth="1"/></cols>'
                f"<sheetData>{''.join(out)}</sheetData></worksheet>")

    ns = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    parts = _package("xl/workbook.xml", "spreadsheetml.sheet.main+xml", "".join(
        f'<Override PartName="/{name}" ContentType="{ns}.{kind}+xml"/>' for name, kind in
        (("xl/worksheets/sheet1.xml", "worksheet"), ("xl/worksheets/sheet2.xml", "worksheet"),
         ("xl/styles.xml", "styles"))))
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    parts["xl/workbook.xml"] = (
        f'<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="{rel}"><sheets>'
        '<sheet name="Matrix" sheetId="1" r:id="rId1"/><sheet name="Sources" sheetId="2" r:id="rId2"/>'
        "</sheets></workbook>")
    parts["xl/_rels/workbook.xml.rels"] = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'<Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/>'
        f'<Relationship Id="rId2" Type="{rel}/worksheet" Target="worksheets/sheet2.xml"/>'
        f'<Relationship Id="rId3" Type="{rel}/styles" Target="styles.xml"/></Relationships>')
    parts["xl/styles.xml"] = (
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/>'
        '<name val="Calibri"/></font></fonts><fills count="2"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill></fills><borders count="1"><border/></borders>'
        '<cellStyleXfs count="1"><xf/></cellStyleXfs><cellXfs count="2">'
        '<xf applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf>'
        '<xf fontId="1" applyFont="1" applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf>'
        "</cellXfs></styleSheet>")
    parts["xl/worksheets/sheet1.xml"] = sheet(_first_table(report), 34)
    parts["xl/worksheets/sheet2.xml"] = sheet([["Source"], *[[line] for line in references(report)]], 120)
    return _zip(parts)
