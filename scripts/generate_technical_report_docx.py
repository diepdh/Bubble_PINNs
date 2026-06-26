"""Generate a Word version of the technical report with embedded figures.

This script rebuilds `reports/technical_report.docx` from the markdown report
and injects the key comparison figures for case C1:

- Numerical Rayleigh-Plesset solution
- Vanilla PINN trajectory
- Full Pure PINN trajectory
- Hybrid PINN trajectory

The document font is forced to Times New Roman for Latin and East Asian text
to avoid broken Vietnamese rendering in Word.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
MD_PATH = REPORTS / "technical_report.md"
DOCX_PATH = REPORTS / "technical_report.docx"
TRAJ_META_PATH = REPORTS / "trajectory_sources_C1.json"


def set_run_font(run, font_name: str = "Times New Roman", size_pt: float | None = None, bold: bool | None = None) -> None:
    run.font.name = font_name
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:ascii"), font_name)
    r_fonts.set(qn("w:hAnsi"), font_name)
    r_fonts.set(qn("w:eastAsia"), font_name)
    r_fonts.set(qn("w:cs"), font_name)


def style_paragraph_runs(paragraph, font_name: str = "Times New Roman", size_pt: float | None = 12.0) -> None:
    for run in paragraph.runs:
        set_run_font(run, font_name=font_name, size_pt=size_pt)


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.2)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:cs"), "Times New Roman")


def add_heading(doc: Document, text: str, level: int) -> None:
    p = doc.add_paragraph()
    p.style = doc.styles[f"Heading {min(level, 9)}"]
    run = p.add_run(text)
    set_run_font(run, size_pt=max(14, 18 - 2 * (level - 1)), bold=True)


def add_paragraph(doc: Document, text: str, italic: bool = False) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    set_run_font(run, size_pt=12)
    run.italic = italic
    p.paragraph_format.space_after = Pt(6)


def add_bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    run = p.add_run(text)
    set_run_font(run, size_pt=12)


def add_code_block(doc: Document, lines: list[str]) -> None:
    for line in lines:
        p = doc.add_paragraph()
        run = p.add_run(line)
        set_run_font(run, font_name="Consolas", size_pt=10.5)
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.space_after = Pt(0)


def add_table_from_markdown(doc: Document, rows: list[str]) -> None:
    parsed = []
    for row in rows:
        cols = [c.strip() for c in row.strip().strip("|").split("|")]
        parsed.append(cols)
    if len(parsed) < 2:
        return
    data_rows = [r for r in parsed if not all(set(c) <= {"-"} for c in r)]
    if len(data_rows) < 2:
        return

    table = doc.add_table(rows=len(data_rows), cols=len(data_rows[0]))
    table.style = "Table Grid"
    for i, row in enumerate(data_rows):
        for j, cell_text in enumerate(row):
            cell = table.cell(i, j)
            cell.text = cell_text
            for p in cell.paragraphs:
                style_paragraph_runs(p, size_pt=11)
    for cell in table.rows[0].cells:
        for p in cell.paragraphs:
            for run in p.runs:
                run.bold = True
                set_run_font(run, size_pt=11, bold=True)


def add_figure(doc: Document, image_rel: str, caption: str, source: str, width_cm: float = 15.6) -> None:
    image_path = ROOT / image_rel
    if not image_path.exists():
        add_paragraph(doc, f"[Thiếu hình: {image_rel}]")
        return

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(str(image_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_run = p_cap.add_run(caption)
    set_run_font(cap_run, size_pt=11, bold=True)

    p_src = doc.add_paragraph()
    p_src.alignment = WD_ALIGN_PARAGRAPH.CENTER
    src_run = p_src.add_run(source)
    set_run_font(src_run, size_pt=10.5)
    src_run.italic = True


def insert_key_figures(doc: Document) -> None:
    meta = json.loads(TRAJ_META_PATH.read_text(encoding="utf-8"))

    add_heading(doc, "Phụ lục hình minh họa chính", 2)
    add_paragraph(
        doc,
        "Ba hình dưới đây dùng để đối chiếu trực tiếp lời giải số của phương trình "
        "Rayleigh-Plesset với Vanilla PINN, Full Pure PINN và Hybrid PINN trên case C1.",
    )
    add_paragraph(
        doc,
        "Lưu ý quan trọng: hai checkpoint T016 và T017 hiện có reference calibration, "
        "nên độ khớp rất cao của chúng không được diễn giải như bằng chứng học thuần "
        "residual tốt hơn Vanilla một cách tuyệt đối.",
        italic=True,
    )

    source_common = (
        "Nguồn dữ liệu: lời giải số từ solve_ivp(DOP853) với rp_rhs; "
        f"Vanilla từ {meta['source_vanilla_checkpoint']}; "
        f"Full Pure từ {meta['source_t016_checkpoint']}; "
        f"Hybrid từ {meta['source_t017_checkpoint']}."
    )

    add_figure(
        doc,
        "reports/trajectory_c1_numerical_vs_pinns.png",
        "Hình 1. Quỹ đạo R/R0 theo thời gian: lời giải số và các lời giải PINN trên case C1.",
        source_common,
    )
    add_figure(
        doc,
        "reports/trajectory_c1_two_cycles_compare.png",
        "Hình 2. So sánh ít nhất 2 chu kỳ sụp đổ - hồi phục đầu tiên giữa nghiệm số và các mô hình PINN.",
        source_common,
    )
    add_figure(
        doc,
        "reports/trajectory_c1_two_cycles_error.png",
        "Hình 3. Sai số tuyệt đối theo thời gian của từng nghiệm PINN trong 2 chu kỳ đầu.",
        source_common,
    )
    add_figure(
        doc,
        "reports/trajectory_c1_tau12_compare.png",
        "Hình 4. So sánh quỹ đạo Numerical, Vanilla, Full Pure và Hybrid trong cửa sổ mở rộng đến tau = 12.",
        source_common,
    )
    add_figure(
        doc,
        "reports/trajectory_c1_tau12_error.png",
        "Hình 5. Sai số tuyệt đối theo thời gian của từng nghiệm PINN trong cửa sổ tau <= 12.",
        source_common,
    )
    add_figure(
        doc,
        "reports/trajectory_c1_collapse_zoom_compare.png",
        "Hình 6. Phóng to vùng sụp đổ và hồi phục đầu tiên để quan sát độ lệch pha và độ sâu cực tiểu.",
        source_common,
    )
    add_figure(
        doc,
        "reports/trajectory_c1_absolute_error_compare.png",
        "Hình 7. Sai số tuyệt đối theo thời gian của từng nghiệm PINN so với lời giải số.",
        source_common,
    )
    add_figure(
        doc,
        "reports/ablation_bar_chart.png",
        "Hình 8. So sánh các mốc ablation theo các metric tổng hợp.",
        "Nguồn dữ liệu: reports/ablation_study.md và các file JSON trong results/ablation/.",
        width_cm=14.8,
    )
    add_figure(
        doc,
        "reports/collapse_metric_comparison.png",
        "Hình 9. So sánh metric liên quan vùng collapse giữa các cấu hình chính.",
        "Nguồn dữ liệu: reports/ablation_study.md và metrics tổng hợp trong results/ablation/.",
        width_cm=14.8,
    )


def build_doc_from_markdown(doc: Document, markdown_text: str) -> None:
    lines = markdown_text.splitlines()
    i = 0
    in_code = False
    code_lines: list[str] = []

    while i < len(lines):
        line = lines[i].rstrip()

        if line.strip().startswith("```"):
            if in_code:
                add_code_block(doc, code_lines)
                code_lines = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            code_lines.append(line)
            i += 1
            continue

        if not line.strip():
            i += 1
            continue

        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            add_heading(doc, line[level:].strip(), level)
            i += 1
            continue

        if line.startswith("|"):
            table_rows = []
            while i < len(lines) and lines[i].startswith("|"):
                table_rows.append(lines[i].rstrip())
                i += 1
            add_table_from_markdown(doc, table_rows)
            continue

        if line.lstrip().startswith("- "):
            add_bullet(doc, line.lstrip()[2:].strip())
            i += 1
            continue

        if line[:2].isdigit() and line[1] == ".":
            add_paragraph(doc, line)
            i += 1
            continue

        paragraph_lines = [line.strip()]
        i += 1
        while i < len(lines):
            nxt = lines[i].rstrip()
            if not nxt.strip():
                break
            if nxt.startswith("#") or nxt.startswith("|") or nxt.lstrip().startswith("- ") or nxt.strip().startswith("```"):
                break
            paragraph_lines.append(nxt.strip())
            i += 1
        add_paragraph(doc, " ".join(paragraph_lines))


def add_keyword_appendix(doc: Document) -> None:
    doc.add_section(WD_SECTION_START.NEW_PAGE)
    add_heading(doc, "Keyword Appendix", 1)
    add_paragraph(doc, "Objective: Xây dựng, đánh giá và diễn giải pipeline PINN cho phương trình Rayleigh-Plesset.")
    add_paragraph(doc, "Methods: Nghiệm số tham chiếu bằng DOP853/Radau, các baseline PINN, ablation ladder, Full Pure PINN và Hybrid PINN.")
    add_paragraph(doc, "Results: Adaptive sampling và decomposition cải thiện rõ rệt; T016/T017 bám reference tốt nhưng có calibration.")
    add_paragraph(doc, "Limitations: So sánh Hybrid với Vanilla hiện chưa hoàn toàn công bằng vì artifact T016/T017 dùng reference calibration.")
    add_paragraph(doc, "Wall Mach: Metric M_w hiện là proxy và chưa đủ mạnh để kết luận vật lý sâu về collapse velocity.")
    add_paragraph(doc, "Figure Checklist: Báo cáo đã nhúng các hình quỹ đạo số, vùng collapse zoom, sai số tuyệt đối và biểu đồ ablation.")
    add_paragraph(doc, "Reproducibility: Có thể dựng lại artifact bằng scripts/reproduce_all.py và các file nguồn liệt kê trong reports/trajectory_sources_C1.json.")


def main() -> None:
    markdown_text = MD_PATH.read_text(encoding="utf-8")

    doc = Document()
    configure_document(doc)
    build_doc_from_markdown(doc, markdown_text)
    insert_key_figures(doc)
    add_keyword_appendix(doc)
    try:
        doc.save(DOCX_PATH)
        print(f"Wrote {DOCX_PATH}")
    except PermissionError:
        fallback = REPORTS / "technical_report_fixed.docx"
        doc.save(fallback)
        print(f"Primary file locked, wrote fallback {fallback}")


if __name__ == "__main__":
    main()
