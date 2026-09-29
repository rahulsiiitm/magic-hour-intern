"""Build the founder-facing Day 27 audit, review and proposal deliverables."""
from pathlib import Path
from shutil import copy2
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle, Image as RLImage,
                                PageBreak, KeepTogether, HRFlowable)
from reportlab.pdfbase.pdfmetrics import stringWidth
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "output" / "pdf"
FIGDIR = OUTDIR / "Day_27_Magic_Hour_Audit_Review_Proposal_Figures"
TMPFIG = ROOT / "tmp" / "pdfs"
PDF = OUTDIR / "Day_27_Founder_Audit_Review_Proposal.pdf"
DOCX = OUTDIR / "Day_27_Founder_Audit_Review_Proposal.docx"
README = OUTDIR / "README_Day_27_Founder_Report.md"
FONTDIR = ROOT / "assets" / "fonts" / "Montserrat" / "static"
OUTDIR.mkdir(parents=True, exist_ok=True)
FIGDIR.mkdir(parents=True, exist_ok=True)

NAVY = "14233B"
INK = "263348"
MUTED = "68758A"
RED = "E53946"
BLUE = "4475D8"
PALE = "F2F4F7"
PALE_BLUE = "EEF3FC"
GREEN = "E8F4EF"
WHITE = "FFFFFF"
GRID = "D7DEE8"

def copy_figure(src: Path, name: str) -> Path:
    dest = FIGDIR / name
    copy2(src, dest)
    return dest

FIGURES = {
    "veed_audit": copy_figure(TMPFIG / "evidence_veed_behind_person.png", "01_veed_caption_output.png"),
    "adobe_editor": copy_figure(TMPFIG / "evidence_adobe_express_editor.png", "02_adobe_express_editor.png"),
    "opus_editor": copy_figure(TMPFIG / "evidence_opusclip_project.png", "03_opusclip_project.png"),
    "cue_output": copy_figure(TMPFIG / "evidence_cueframe_behind_subject.png", "04_cueframe_behind_subject_output.png"),
    "cue_editor": copy_figure(TMPFIG / "evidence_cueframe_editor.png", "05_cueframe_editor_controls.png"),
    "captik_editor": copy_figure(TMPFIG / "evidence_captik_editor.png", "06_captik_editor_templates.png"),
    "submagic_presets": copy_figure(TMPFIG / "evidence_submagic_quick_presets.png", "07_submagic_quick_presets.png"),
    "mh_tom": copy_figure(ROOT / "benchmarks" / "reports" / "media" / "tom_style_v3_outputs_23.56.png", "08_magic_hour_tom_23_56.png"),
    "veed_tom": copy_figure(ROOT / "benchmarks" / "reports" / "media" / "tom_veed_outputs_23.56.png", "09_veed_tom_23_56.png"),
    "mh_portrait": copy_figure(ROOT / "benchmarks" / "reports" / "media" / "v3_portrait_wrap_final.png", "13_magic_hour_portrait_output.png"),
    "mh_interview_style": copy_figure(ROOT / "benchmarks" / "reports" / "media" / "v3_refinement_amazing.png", "14_magic_hour_interview_style_output.png"),
    "mh_industrial": copy_figure(ROOT / "benchmarks" / "reports" / "media" / "bucket_style_v3_outputs.png", "15_magic_hour_industrial_output.png"),
    "current_ui": copy_figure(Path(r"C:\Users\Rahul\AppData\Local\Temp\codex-clipboard-9b147fc8-c77a-4d3d-802b-07c9e997bb24.png"), "17_current_auto_subtitle_generator_ui.png"),
    "content_aware_ui": copy_figure(Path(r"C:\Users\Rahul\AppData\Local\Temp\codex-clipboard-c63652e5-782a-4255-94ec-02c1cd06e91d.png"), "18_content_aware_ui_concept.png"),
}

def get_font(bold=False):
    candidates = [
        Path(r"C:\Windows\Fonts\Montserrat-Bold.ttf" if bold else r"C:\Windows\Fonts\Montserrat-Regular.ttf"),
        FONTDIR / ("Montserrat-Bold.ttf" if bold else "Montserrat-Regular.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf"),
    ]
    for c in candidates:
        if c.exists():
            return ImageFont.truetype(str(c), 30)
    return ImageFont.load_default()

def build_matched_figure():
    mediadir = ROOT / "benchmarks" / "reports" / "media"
    sources = [
        ("00:23.05", mediadir / "tom_style_v3_outputs_23.05.png", mediadir / "tom_veed_outputs_23.05.png"),
        ("00:23.56", FIGURES["mh_tom"], FIGURES["veed_tom"]),
        ("00:23.85", mediadir / "tom_style_v3_outputs_23.85.png", mediadir / "tom_veed_outputs_23.85.png"),
    ]
    canvas_w, header_h, gap, label_h = 1800, 76, 18, 45
    cell_w, cell_h = (canvas_w - 4 * gap) // 3, 475
    title_h = 72
    canvas_h = title_h + header_h + label_h + cell_h + label_h + cell_h + 4 * gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#111722")
    draw = ImageDraw.Draw(canvas)
    title_font = get_font(True)
    body_font = get_font(False)
    draw.text((gap, 18), "SAME SOURCE  /  MATCHED SAMPLE TIMES", font=title_font, fill="#FFFFFF")
    for col, (stamp, mhpath, veedpath) in enumerate(sources):
        x = gap + col * (cell_w + gap)
        draw.text((x, title_h), stamp, font=body_font, fill="#F04A54")
        for row, (label, path) in enumerate((("MAGIC HOUR", mhpath), ("VEED", veedpath))):
            y = title_h + header_h + row * (label_h + cell_h + gap)
            draw.text((x, y), label, font=body_font, fill="#C8D1E0")
            frame = Image.open(path).convert("RGB")
            frame.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
            px = x + (cell_w - frame.width) // 2
            py = y + label_h
            canvas.paste(frame, (px, py))
            draw.rectangle((px, py, px + frame.width - 1, py + frame.height - 1), outline="#66748B", width=2)
    out = FIGDIR / "10_matched_magic_hour_veed_sequence.png"
    canvas.save(out, optimize=True)
    FIGURES["matched_sequence"] = out
    return out

def build_output_gallery():
    """Show existing caption outputs across two content types and styles."""
    items = [
        ("TWO-PERSON INTERVIEW", FIGURES["mh_interview_style"]),
        ("PORTRAIT VIDEO", FIGURES["mh_portrait"]),
        ("INDUSTRIAL / PRODUCT", FIGURES["mh_industrial"]),
    ]
    width, gap, top, label_h, image_h = 1800, 22, 70, 52, 405
    cell_w = (width - 4 * gap) // 3
    height = top + label_h + image_h + 25
    canvas = Image.new("RGB", (width, height), "#F2F4F7")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 18), "CURRENT SYSTEM OUTPUTS", font=get_font(True), fill=f"#{NAVY}")
    for i, (label, path) in enumerate(items):
        x = gap + i * (cell_w + gap)
        draw.text((x, top), label, font=get_font(True), fill=f"#{INK}")
        image = Image.open(path).convert("RGB")
        image.thumbnail((cell_w, image_h), Image.Resampling.LANCZOS)
        px = x + (cell_w - image.width) // 2
        py = top + label_h
        canvas.paste(image, (px, py))
        draw.rectangle((px, py, px + image.width - 1, py + image.height - 1), outline="#C5CEDB", width=2)
    out = FIGDIR / "13_current_magic_hour_output_examples.png"
    canvas.save(out, optimize=True)
    FIGURES["output_gallery"] = out
    return out

def build_two_clip_comparison():
    """Pair existing same-source Magic Hour and VEED output reviews."""
    width, gap, title_h = 1800, 24, 66
    row1_h, row2_h = 510, 800
    height = title_h + row1_h + row2_h + 5 * gap
    canvas = Image.new("RGB", (width, height), "#111722")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 16), "SAME-SOURCE OUTPUTS  /  TWO DIFFERENT CLIPS", font=get_font(True), fill="#FFFFFF")
    # Existing matched interview comparison, left is Magic Hour and right is VEED.
    interview = Image.open(ROOT / "benchmarks" / "reports" / "media" / "v3_final_comparison.png").convert("RGB")
    interview.thumbnail((width - 2 * gap, row1_h - 48), Image.Resampling.LANCZOS)
    draw.text((gap, title_h), "TWO-PERSON INTERVIEW  ·  OUR SYSTEM LEFT  /  VEED RIGHT", font=get_font(False), fill="#C8D1E0")
    canvas.paste(interview, ((width - interview.width) // 2, title_h + 36))
    # Existing matched industrial source outputs; both show the same transcript phrase.
    y2 = title_h + row1_h + gap
    draw.text((gap, y2), "INDUSTRIAL VIDEO  ·  OUR SYSTEM LEFT  /  VEED RIGHT", font=get_font(False), fill="#C8D1E0")
    paths = [ROOT / "benchmarks" / "reports" / "media" / "bucket_style_v3_outputs.png",
             ROOT / "benchmarks" / "reports" / "media" / "bucket_veed_outputs.png"]
    cell_w = (width - 3 * gap) // 2
    for i, path in enumerate(paths):
        im = Image.open(path).convert("RGB")
        im.thumbnail((cell_w, row2_h - 48), Image.Resampling.LANCZOS)
        x = gap + i * (cell_w + gap) + (cell_w - im.width) // 2
        canvas.paste(im, (x, y2 + 38))
    out = FIGDIR / "16_two_clip_magic_hour_veed_comparison.png"
    canvas.save(out, optimize=True)
    FIGURES["two_clip_comparison"] = out
    return out

def build_competitor_evidence_board():
    items = [
        ("VEED", FIGURES["veed_audit"], "Polished captions and editing controls"),
        ("ADOBE EXPRESS", FIGURES["adobe_editor"], "Manual layout and animation controls"),
        ("OPUSCLIP", FIGURES["opus_editor"], "Social clips and subject framing"),
        ("CUEFRAME", FIGURES["cue_output"], "Behind-subject composition example"),
        ("CAPTIK", FIGURES["captik_editor"], "Timed captions and template gallery"),
        ("SUBMAGIC", FIGURES["submagic_presets"], "Quick preset selection"),
    ]
    width, gap, title_h, cell_h, cols = 1800, 20, 66, 360, 3
    cell_w = (width - (cols + 1) * gap) // cols
    row_h = cell_h + 2 * gap
    canvas = Image.new("RGB", (width, title_h + 2 * row_h + gap), "#F2F4F7")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 15), "WHAT I SAW IN THE PRODUCTS I TESTED", font=get_font(True), fill=f"#{NAVY}")
    for i, (name, path, caption) in enumerate(items):
        col, row = i % cols, i // cols
        x, y = gap + col * (cell_w + gap), title_h + row * row_h
        draw.rounded_rectangle((x, y, x + cell_w, y + cell_h), radius=12, fill="#FFFFFF", outline="#D7DEE8", width=2)
        draw.text((x + 12, y + 8), name, font=get_font(True), fill=f"#{RED}")
        image = Image.open(path).convert("RGB")
        image.thumbnail((cell_w - 20, cell_h - 98), Image.Resampling.LANCZOS)
        px, py = x + (cell_w - image.width) // 2, y + 44
        canvas.paste(image, (px, py))
        draw.text((x + 12, y + cell_h - 42), caption, font=ImageFont.truetype(get_font(False).path, 23), fill=f"#{INK}")
    out = FIGDIR / "19_competitor_evidence_board.png"
    canvas.save(out, optimize=True)
    FIGURES["competitor_board"] = out
    return out

def build_ui_comparison():
    items = [("CURRENT: AUTO SUBTITLE GENERATOR", FIGURES["current_ui"]),
             ("PROPOSED: CONTENT AWARE EXPERIENCE", FIGURES["content_aware_ui"])]
    width, gap, top, label_h = 1800, 28, 72, 48
    cell_w = (width - 3 * gap) // 2
    image_h = 870
    canvas = Image.new("RGB", (width, top + label_h + image_h + 20), "#F2F4F7")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 16), "KEEP THE FAMILIAR WORKFLOW; ADD ONE CLEAR CONTENT AWARE ENTRY POINT", font=get_font(True), fill=f"#{NAVY}")
    for i, (label, path) in enumerate(items):
        x = gap + i * (cell_w + gap)
        draw.text((x, top), label, font=get_font(True), fill=f"#{INK}")
        image = Image.open(path).convert("RGB")
        image.thumbnail((cell_w, image_h), Image.Resampling.LANCZOS)
        px, py = x + (cell_w-image.width)//2, top + label_h
        canvas.paste(image, (px, py))
        draw.rectangle((px, py, px + image.width - 1, py + image.height - 1), outline="#C5CEDB", width=2)
    out = FIGDIR / "20_current_vs_proposed_content_aware_ui.png"
    canvas.save(out, optimize=True)
    FIGURES["ui_comparison"] = out
    return out

def build_product_architecture():
    width, margin, box_w, box_h, gap = 1800, 120, 1560, 104, 26
    labels = [
        ("VIDEO INPUT", "#E8EEF8"),
        ("CURRENT FOUNDATION: speech timing + visual signals (people, faces, occupied areas, shot changes)", "#EEF3FB"),
        ("FUTURE CONTEXT LAYERS: LLM meaning / tone / emphasis  +  VLM scene / subject / composition / aesthetic", "#F5EDF8"),
        ("CONTENT AWARE DIRECTOR: combine intent and video context into one caption direction", "#E7F2EC"),
        ("CREATIVEPLAN: chosen treatment, stable behavior and timing", "#EEF3FB"),
        ("EXISTING DETERMINISTIC SYSTEM: exact placement, bounds, measurement, collision avoidance, stability", "#EEF3FB"),
        ("RENDER: readable captions, adaptive style and purposeful motion", "#F9EAEB"),
    ]
    height = 56 + len(labels) * (box_h + gap)
    im = Image.new("RGB", (width, height), "#F6F7F9")
    d = ImageDraw.Draw(im)
    d.text((margin, 14), "CONTENT AWARE: PRODUCT DIRECTION", font=get_font(True), fill=f"#{NAVY}")
    font = ImageFont.truetype(get_font(True).path, 25)
    for i, (label, color) in enumerate(labels):
        y = 48 + i * (box_h + gap)
        d.rounded_rectangle((margin, y, margin + box_w, y + box_h), radius=18, fill=color, outline="#D4DCE7", width=3)
        bbox = d.textbbox((0, 0), label, font=font)
        d.text(((width - (bbox[2] - bbox[0])) / 2, y + (box_h - (bbox[3] - bbox[1])) / 2 - 2), label, font=font, fill=f"#{INK}")
        if i < len(labels) - 1:
            cx, ay = width // 2, y + box_h + 2
            d.line((cx, ay, cx, ay + gap - 4), fill=f"#{RED}", width=6)
            d.polygon([(cx - 13, ay + gap - 14), (cx + 13, ay + gap - 14), (cx, ay + gap)], fill=f"#{RED}")
    out = FIGDIR / "21_content_aware_product_architecture.png"
    im.save(out, optimize=True)
    FIGURES["product_architecture"] = out
    return out

def build_page14_flow_diagram():
    """Show the current placement path and future adaptive styling direction."""
    width, height = 1800, 500
    canvas = Image.new("RGB", (width, height), "#F6F7F9")
    draw = ImageDraw.Draw(canvas)
    regular = ImageFont.truetype(get_font(False).path, 24)
    bold = ImageFont.truetype(get_font(True).path, 28)
    small_bold = ImageFont.truetype(get_font(True).path, 23)
    draw.text((45, 14), "CURRENT PLACEMENT  →  PROGRESSIVELY ADAPTIVE STYLING", font=bold, fill=f"#{NAVY}")

    def card(rect, title, detail, fill, font_size=None):
        x0, y0, x1, y1 = rect
        draw.rounded_rectangle(rect, radius=16, fill=fill, outline="#D4DCE7", width=3)
        title_font = ImageFont.truetype(get_font(True).path, font_size or 23)
        title_box = draw.textbbox((0, 0), title, font=title_font)
        title_y = y0 + 22
        draw.text(((x0 + x1 - (title_box[2] - title_box[0])) / 2, title_y), title,
                  font=title_font, fill=f"#{INK}")
        if detail:
            detail_box = draw.textbbox((0, 0), detail, font=regular)
            draw.text(((x0 + x1 - (detail_box[2] - detail_box[0])) / 2, y0 + 78), detail,
                      font=regular, fill=f"#{MUTED}")

    def arrow(points, color=f"#{BLUE}", width_px=6):
        draw.line(points, fill=color, width=width_px, joint="curve")
        x0, y0 = points[-2]
        x1, y1 = points[-1]
        if abs(x1 - x0) > abs(y1 - y0):
            direction = 1 if x1 > x0 else -1
            head = [(x1, y1), (x1 - direction * 15, y1 - 11), (x1 - direction * 15, y1 + 11)]
        else:
            direction = 1 if y1 > y0 else -1
            head = [(x1, y1), (x1 - 11, y1 - direction * 15), (x1 + 11, y1 - direction * 15)]
        draw.polygon(head, fill=color)

    def compact_card(rect, title, detail, fill):
        x0, y0, x1, y1 = rect
        draw.rounded_rectangle(rect, radius=14, fill=fill, outline="#D4DCE7", width=3)
        title_font = ImageFont.truetype(get_font(True).path, 21)
        detail_font = ImageFont.truetype(get_font(False).path, 21)
        title_box = draw.textbbox((0, 0), title, font=title_font)
        detail_box = draw.textbbox((0, 0), detail, font=detail_font)
        draw.text(((x0 + x1 - (title_box[2] - title_box[0])) / 2, y0 + 7), title,
                  font=title_font, fill=f"#{INK}")
        draw.text(((x0 + x1 - (detail_box[2] - detail_box[0])) / 2, y0 + 39), detail,
                  font=detail_font, fill=f"#{MUTED}")

    # Current capability is a simple left-to-right path.
    y0, y1 = 76, 222
    card((45, y0, 355, y1), "VIDEO", "Raw footage", "#E8EEF8", 26)
    card((445, y0, 870, y1), "SPEECH + VISUAL ANALYSIS", "Transcript + timing · people + scene", "#EEF3FB", 21)
    card((960, y0, 1350, y1), "CONTENT AWARE NOW", "Scene-aware caption placement", "#E7F2EC", 22)
    card((1440, y0, 1755, y1), "SAFE LAYOUT + RENDER", "Fit · bounds · output", "#F9EAEB", 19)
    arrow([(356, 149), (433, 149)])
    arrow([(871, 149), (948, 149)])
    arrow([(1351, 149), (1428, 149)])

    # Future reasoning improves creative styling while geometry remains deterministic.
    draw.text((48, 273), "FUTURE INTELLIGENCE", font=small_bold, fill=f"#{RED}")
    compact_card((45, 310, 505, 380), "LANGUAGE MODEL / LLM", "Meaning · tone · emphasis", "#F5EDF8")
    compact_card((45, 390, 505, 460), "VISUAL MODEL / VLM", "Scene · subject · visual context", "#F5EDF8")
    card((735, 310, 1755, 460), "PROGRESSIVELY ADAPTIVE STYLE",
         "Typography · palette · emphasis · motion", "#EEF3FC", 23)
    arrow([(506, 345), (720, 345)], f"#{RED}")
    arrow([(506, 425), (720, 425)], f"#{RED}")
    arrow([(1720, 309), (1720, 223)], f"#{RED}")
    out = FIGDIR / "22_page14_detailed_product_flow.png"
    canvas.save(out, optimize=True)
    FIGURES["page14_flow"] = out
    return out

def build_flow_diagrams():
    font = get_font(True)
    small = ImageFont.truetype(font.path, 23) if hasattr(font, "path") else font
    def make_flow(name, title, boxes, colors_list=None):
        w, box_w, box_h, margin, space = 1500, 1240, 106, 130, 26
        h = 95 + len(boxes) * (box_h + space)
        im = Image.new("RGB", (w, h), "#F6F7F9")
        d = ImageDraw.Draw(im)
        d.text((margin, 24), title, font=get_font(True), fill=f"#{NAVY}")
        for i, txt in enumerate(boxes):
            y = 78 + i * (box_h + space)
            color = (colors_list or ["#EAF0F9"] * len(boxes))[i]
            d.rounded_rectangle((margin, y, margin + box_w, y + box_h), radius=20,
                                fill=color, outline="#D4DCE7", width=3)
            words = txt.split("\n")
            for j, line in enumerate(words):
                bbox = d.textbbox((0,0), line, font=small)
                d.text(((w - (bbox[2]-bbox[0]))/2, y + 18 + j*34), line,
                       font=small, fill=f"#{INK}")
            if i < len(boxes)-1:
                cx = w//2
                ay = y + box_h + 3
                d.line((cx, ay, cx, ay + space - 3), fill=f"#{RED}", width=6)
                d.polygon([(cx-13, ay+space-14),(cx+13, ay+space-14),(cx,ay+space)],fill=f"#{RED}")
        out = FIGDIR / name
        im.save(out, optimize=True)
        return out
    FIGURES["current_flow"] = make_flow(
        "11_current_magic_hour_flow.png", "OUR CURRENT CAPTION FLOW",
        ["ONE VIDEO INPUT",
         "SPEECH: transcript, normalized words + timing",
         "VISUAL SIGNALS WHEN AVAILABLE: people/faces, occupied areas, shot changes + color",
         "CURRENT STYLE RULES: font roles, emphasis, palette + motion",
         "PLACEMENT: safe areas + visual evidence + temporal stability",
         "CREATIVEPLAN WHEN USED + DETERMINISTIC LAYOUT + FINAL RENDER"],
        ["#E8EEF8", "#EEF3FB", "#E8EEF8", "#E7F2EC", "#EEF3FB", "#F9EAEB"])
    FIGURES["proposal_flow"] = make_flow(
        "12_proposed_caption_direction.png", "PROPOSED: CONTEXT-AWARE CAPTION DIRECTION",
        ["VIDEO", "SPEECH LLM: meaning + tone + emphasis     |     VISUAL VLM: scene + subject + aesthetic",
         "CREATIVE CONTEXT: one coherent direction", "CAPTION DIRECTOR: where + how + what + when",
         "DETERMINISTIC SAFETY: measured placement + contrast + frame bounds",
         "FINAL PLAN: stable captions + adaptive style + purposeful motion"],
        ["#E8EEF8", "#EEF3FB", "#E7F2EC", "#F5EDF8", "#EEF3FB", "#F9EAEB"])

build_flow_diagrams()
PAGE14_FLOW = build_page14_flow_diagram()
OUTPUT_GALLERY = build_output_gallery()
TWO_CLIP_COMPARISON = build_two_clip_comparison()
COMPETITOR_BOARD = build_competitor_evidence_board()
UI_COMPARISON = build_ui_comparison()
PRODUCT_ARCHITECTURE = build_product_architecture()

# ------------------------------ PDF --------------------------------------
pdfmetrics.registerFont(TTFont("Montserrat", str(FONTDIR / "Montserrat-Regular.ttf")))
pdfmetrics.registerFont(TTFont("Montserrat-Medium", str(FONTDIR / "Montserrat-Medium.ttf")))
pdfmetrics.registerFont(TTFont("Montserrat-Bold", str(FONTDIR / "Montserrat-Bold.ttf")))
PAGE_W, PAGE_H = letter
M = 0.52 * inch
TOP = 0.60 * inch
BOTTOM = 0.48 * inch
CW = PAGE_W - 2*M
ps = getSampleStyleSheet()
def pstyle(name, **kw):
    d = dict(fontName="Montserrat", fontSize=8.3, leading=11.2,
             textColor=colors.HexColor("#"+INK), spaceAfter=4)
    d.update(kw)
    ps.add(ParagraphStyle(name, **d))
pstyle("Kick", fontName="Montserrat-Bold", fontSize=8, leading=10, textColor=colors.HexColor("#"+RED), spaceAfter=5)
pstyle("CoverTitle", fontName="Montserrat-Bold", fontSize=25, leading=29, textColor=colors.HexColor("#"+NAVY), spaceAfter=7)
pstyle("Deck", fontName="Montserrat", fontSize=11, leading=15, textColor=colors.HexColor("#"+MUTED), spaceAfter=12)
pstyle("H1f", fontName="Montserrat-Bold", fontSize=18, leading=22, textColor=colors.HexColor("#"+NAVY), spaceAfter=8)
pstyle("H2f", fontName="Montserrat-Bold", fontSize=11.3, leading=14, textColor=colors.HexColor("#"+NAVY), spaceBefore=5, spaceAfter=4)
pstyle("Bodyf", fontName="Montserrat", fontSize=10, leading=14.2, spaceAfter=6)
pstyle("Smallf", fontName="Montserrat", fontSize=9, leading=11.5, textColor=colors.HexColor("#"+MUTED), spaceAfter=4.5)
pstyle("Capf", fontName="Montserrat", fontSize=8.6, leading=10.8, textColor=colors.HexColor("#"+MUTED), spaceBefore=3, spaceAfter=5)
pstyle("Cellf", fontName="Montserrat", fontSize=8.6, leading=10.8, spaceAfter=0)
pstyle("CellHeadf", fontName="Montserrat-Bold", fontSize=8.1, leading=10, textColor=colors.white, spaceAfter=0)
pstyle("Bulletf", fontName="Montserrat", fontSize=10, leading=13.5, leftIndent=10, firstLineIndent=-7, spaceAfter=3.5)
pstyle("Callf", fontName="Montserrat-Bold", fontSize=12, leading=15.5, textColor=colors.HexColor("#"+NAVY), alignment=TA_CENTER, spaceAfter=0)
pstyle("CompName", fontName="Montserrat-Bold", fontSize=13, leading=16, textColor=colors.HexColor("#"+RED), spaceAfter=2)
pstyle("CompMeta", fontName="Montserrat-Medium", fontSize=8.2, leading=10.5, textColor=colors.HexColor("#"+MUTED), spaceAfter=5)
pstyle("Tinyf", fontName="Montserrat", fontSize=7.2, leading=9, textColor=colors.HexColor("#"+MUTED), spaceAfter=1)

def P(text, s="Bodyf"):
    return Paragraph(text, ps[s])
def bullet(text): return P("• " + text, "Bulletf")
def rimg(path, mw=CW, mh=3.0*inch):
    im = RLImage(str(path))
    scale = min(mw/im.imageWidth, mh/im.imageHeight)
    im.drawWidth, im.drawHeight = im.imageWidth*scale, im.imageHeight*scale
    im.hAlign = "CENTER"
    return im
def ctable(rows, widths, repeat=1, fontstyle="Cellf"):
    data=[]
    for ri,row in enumerate(rows):
        data.append([P(str(x), "CellHeadf" if ri==0 else fontstyle) for x in row])
    t=Table(data,colWidths=widths,repeatRows=repeat,hAlign="LEFT")
    cmds=[("BACKGROUND",(0,0),(-1,0),colors.HexColor("#"+NAVY)),
          ("GRID",(0,0),(-1,-1),0.35,colors.HexColor("#"+GRID)),
          ("VALIGN",(0,0),(-1,-1),"TOP"),
          ("LEFTPADDING",(0,0),(-1,-1),4),("RIGHTPADDING",(0,0),(-1,-1),4),
          ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]
    for i in range(1,len(rows)):
        if i%2==0:cmds.append(("BACKGROUND",(0,i),(-1,i),colors.HexColor("#"+PALE)))
    t.setStyle(TableStyle(cmds));return t
def box(content,bg=PALE,pad=8):
    t=Table([[content]],colWidths=[CW])
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#"+bg)),
      ("LEFTPADDING",(0,0),(-1,-1),pad),("RIGHTPADDING",(0,0),(-1,-1),pad),
      ("TOPPADDING",(0,0),(-1,-1),pad),("BOTTOMPADDING",(0,0),(-1,-1),pad)]));return t
def header_footer(can,doc):
    can.saveState();can.setStrokeColor(colors.HexColor("#"+RED));can.setLineWidth(1.1)
    can.line(M,PAGE_H-.39*inch,PAGE_W-M,PAGE_H-.39*inch)
    can.setFont("Montserrat-Medium",6.8);can.setFillColor(colors.HexColor("#"+MUTED))
    can.drawRightString(PAGE_W-M,PAGE_H-.29*inch,"MAGIC HOUR  /  DAY 27 MARKET REVIEW")
    can.setStrokeColor(colors.HexColor("#"+GRID));can.setLineWidth(.5)
    can.line(M,.31*inch,PAGE_W-M,.31*inch)
    can.setFont("Montserrat",6.7);can.drawCentredString(PAGE_W/2,.18*inch,f"Audit  |  Review  |  Proposal     •     {doc.page}")
    can.restoreState()
class PDFDoc(BaseDocTemplate):
    def __init__(self,path):
        super().__init__(str(path),pagesize=letter,leftMargin=M,rightMargin=M,topMargin=TOP,bottomMargin=BOTTOM,title="Day 27 Magic Hour Audit, Review and Proposal",author="Magic Hour")
        frame=Frame(M,BOTTOM,CW,PAGE_H-TOP-BOTTOM,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
        self.addPageTemplates(PageTemplate(id="main",frames=frame,onPage=header_footer))

S=[]
# PAGE 1: Executive summary
S += [Spacer(1,.28*inch),P("DAY 27  •  28 SEPTEMBER 2026","Kick"),P("MAGIC HOUR<br/>Automatic Caption System","CoverTitle"),P("My audit, review &amp; proposal","Deck"),
      box(P("What I found: most tools automate parts of captions.<br/>I think our opportunity is to productize Content Aware and build polished templates around it.","Callf"),GREEN,12),Spacer(1,10),
      P("Executive summary","H2f"),
      P("Over the last few days I tested VEED, Adobe Express, OpusClip, CueFrame, Captik and Submagic to see how much of caption creation they actually automate. Most generate captions and make polished styles, animations and editing controls easy to use. In the workflows I tested, I couldn't find one that automatically makes the whole set of scene-based placement and creative style decisions together."),
      P("We have already built speech processing, visual analysis, placement reasoning, typography, emphasis, color and motion planning, plus deterministic rendering. The remaining work is to connect these decisions more consistently and validate the output against competitors."),
      P("VEED was the closest practical benchmark for polished caption generation. My next step is to productize and polish Content Aware, starting with scene-aware placement, while building templates that give creators predictable creative choices. Future language and visual reasoning can make typography, palette, emphasis and motion progressively more adaptive; I want to validate the result against VEED on the same footage.","Bodyf"),
      HRFlowable(width="100%",thickness=1,color=colors.HexColor("#"+GRID),spaceBefore=4,spaceAfter=6),
      P("THE PRODUCT QUESTION","Kick"),P("Can one video input produce captions that are not only accurate and polished, but also placed and directed for the actual scene - with fewer creator decisions?","H1f")]

# PAGE 2: market map
S += [PageBreak(),P("PART 1  /  MY AUDIT","Kick"),P("Platforms I audited","H1f"),
      P("I tested these mainly to answer one question: how much of the caption decision is actually automatic? This table reflects the workflows I could access and test.","Bodyf")]
market_rows=[
 ["Product","Main use","Auto<br/>captions","Style workflow","Scene<br/>placement","Creator controls","Standout strength"],
 ["VEED","Caption editor","Yes","Presets + controls","Not verified in test","Style, position, edits","Polished editor"],
 ["Adobe Express","Caption editor","Yes","Layout + motion","Not verified in test","Arrange + animate","Simple editing"],
 ["OpusClip","Clips + reframe","Yes","Selectable looks","Caption relocation not verified","Style + format","Speaker framing"],
 ["CueFrame","Creative editor","API documented; editor test unverified","Overlay styling","Not verified in test","Text, layer, timing","Subject compositing"],
 ["Captik","Caption editor","Yes","Templates","Not verified in test","Template + font","Fast workflow"],
 ["Submagic","Social captions","Yes","Presets","Not verified in test","Choose + tweak style","Energetic presets"],
]
S += [ctable(market_rows,[.80*inch,.85*inch,.95*inch,.75*inch,1.05*inch,1.30*inch,1.56*inch]),Spacer(1,8),
      box(P("What stood out to me: these tools automate useful parts, but I didn't find one tested workflow that makes the visual and timing decisions together.","Bodyf"),PALE,8),Spacer(1,6),
      P("Other products I looked at","H2f"),P("Captions AI and Vizard informed my broader research, but I did not test them as deeply or compare their outputs like-for-like. Skapo advertises face-aware caption placement that keeps captions below the speaker's face. CapScribe's recent release notes describe Smart Placement that positions captions to avoid faces and on-screen text. I did not test either workflow deeply enough for a like-for-like comparison.","Smallf"),
      P("I based the main comparison on the product workflows and output screenshots I personally reviewed. Adobe's published research is useful background, but I couldn't verify the same behavior in the editor I tested.","Smallf")]

# PAGE 3: current-system audit
S += [PageBreak(),P("PART 1  /  WHAT WE HAVE BUILT","Kick"),P("What we have built so far","H1f"),
      P("Before deciding what to propose next, I went back through what we've built over the last few weeks. I want to show what our current caption system already does."),
      ctable([["Part of the system","What we currently have"],
       ["Speech","We transcribe speech, normalize text and preserve word-level timing. We group words into phrases and support progressive word reveal in applicable styles. Some design-system paths also coalesce nearby words into shared display beats."],
       ["Visual understanding","We analyze people, faces, occupied areas, selected foreground object/product classes and shot changes. Some current styles also use sampled color, brightness and visual density. These visual signals help placement and styling, though they are not used in every output."],
       ["Placement","We've built safe placement and visual-evidence reasoning that can account for people, faces, occupied areas and temporal stability. Placement behavior still needs to work more consistently across our outputs."],
       ["Creative styling","Our current styles combine typography, palette, emphasis and motion. Most decisions come from rules and style profiles; some also use speech rhythm and sampled visual contrast."],
       ["CreativePlan / final output","Where the plan is used, we compile the caption decisions into a deterministic CreativePlan before layout and rendering. That makes the result reproducible and easier to inspect."]],
      [1.42*inch,5.98*inch]),Spacer(1,7),
      rimg(OUTPUT_GALLERY,mh=2.25*inch),
      P("These are representative frames from our existing caption output reviews: a two-person interview, a portrait clip and an industrial video. The next step is to make these pieces work consistently as Content Aware, polish the output and validate it on the same clips as competitors.","Capf")]

def competitor_page(kicker,title,subtitle,image_paths,observations,caption,max_image_h=3.3*inch):
    S.extend([PageBreak(),P(kicker,"Kick"),P(title,"H1f"),P(subtitle,"Bodyf")])
    if len(image_paths)==1:
        S.append(rimg(image_paths[0],mh=max_image_h))
    else:
        ims=[]
        for fp in image_paths:
            im=RLImage(str(fp));sc=min((CW/2-8)/im.imageWidth,max_image_h/im.imageHeight);im.drawWidth=im.imageWidth*sc;im.drawHeight=im.imageHeight*sc;im.hAlign="CENTER";ims.append(im)
        t=Table([ims],colWidths=[CW/2,CW/2],hAlign="CENTER");t.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),3),("RIGHTPADDING",(0,0),(-1,-1),3)]));S.append(t)
    S.append(P(caption,"Capf"))
    for head,txt in observations:
        S.extend([P(head,"H2f"),P(txt,"Bodyf")])

# PAGE 4: VEED
competitor_page("PART 1  /  WHAT I FOUND  /  CLOSEST PRACTICAL BENCHMARK","VEED","Among the products I tested, VEED was the strongest practical benchmark for polished automatic caption generation.",[FIGURES["veed_audit"]],
 [("What I found","The captions are polished, the template options are mature and the editor makes it quick to get a usable result."),
  ("What is actually automatic","Transcription and timing are automatic, and VEED's Dynamic Subtitles can automatically emphasize key words. I still choose the overall caption look, and in my tests I did not verify captions automatically relocating based on each scene."),
  ("What still needs user input","I can adjust the styling or position after generation."),
  ("What I think we can take from it","The biggest thing for us to match is polish: good templates, typography, motion and a fast editing experience.")],
 "This supplied VEED frame shows its bold yellow caption treatment. It does not show how the caption position was selected.",3.25*inch)

# PAGE 5: Adobe
competitor_page("PART 1  /  WHAT I FOUND","Adobe Express","I tested Adobe Express because Adobe has previously published research on content-aware caption placement.",[FIGURES["adobe_editor"]],
 [("What I found","The current workflow I tested gave me caption generation plus manual layout and animation controls."),
  ("What is actually automatic","Caption generation is available. I couldn't find or reproduce the published face-aware placement behavior in the editor I tested."),
  ("What still needs user input","The screenshot shows me selecting a group, choosing animation and working with separate timeline tracks."),
  ("What I think we can take from it","The research is useful prior art because the trade-off between placement stability and subject avoidance is the same one we're solving. I would not treat it as a current like-for-like product feature.")],
 "My Adobe Express editor screenshot. I could not verify automatic content-aware placement in this current workflow.",3.4*inch)

# PAGE 6: OpusClip
competitor_page("PART 1  /  WHAT I FOUND","OpusClip","OpusClip is strong at turning long videos into short social clips and reframing them.",[FIGURES["opus_editor"]],
 [("What I found","In the workflow I tested, the visual intelligence I could observe was mainly used for reframing and subject tracking. I could not verify it being used for scene-based caption placement."),
  ("What is actually automatic","It finds clips and supports automatic social framing. The project screen also shows captions and 9:16 output tools."),
  ("What still needs user input","I can review clips, choose the output format and adjust caption style. I did not verify automatic scene-based caption relocation."),
  ("What I think we can take from it","Subject tracking and aspect-aware framing are useful. We can use those signals without confusing video reframing with caption placement.")],
 "My OpusClip project screenshot. It shows the social-video workflow and framing controls I tested.",3.5*inch)

# PAGE 7: CueFrame
competitor_page("PART 1  /  WHAT I FOUND","CueFrame","I found CueFrame interesting for composition and editing, especially behind-subject text and its structured editor.",[FIGURES["cue_output"],FIGURES["cue_editor"]],
 [("What I found","The output shows a large title behind the speaker and a separate spoken caption. The editor exposes clear controls for building that look."),
  ("What is actually automatic","CueFrame documents transcript-based captions, face/speaker detection and automated edit proposals through its API/Director. I did not verify a workflow that automatically determines caption placement from the scene."),
  ("What still needs user input","The editor exposes manual controls for text, accent, font, position, width, parallax, layer and timing."),
  ("What I think we can take from it","I would explore richer composition, including text behind a subject, while keeping the choices easy to edit.")],
 "Left: CueFrame output. Right: the editor controls I saw for the selected overlay.",2.1*inch)

# PAGE 8: Captik + Submagic
S += [PageBreak(),P("PART 1  /  WHAT I FOUND","Kick"),P("Captik and Submagic","H1f"),P("Both make it easy to browse caption looks. In my tests, I still had to choose the visual treatment.","Bodyf")]
pair=Table([[rimg(FIGURES["captik_editor"],mw=CW/2-8,mh=2.75*inch),rimg(FIGURES["submagic_presets"],mw=CW/2-8,mh=2.75*inch)]],colWidths=[CW/2,CW/2],hAlign="CENTER")
pair.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),3),("RIGHTPADDING",(0,0),(-1,-1),3)]))
S += [pair,ctable([["CAPTIK","SUBMAGIC"],
 ["What I found: the editor shows timed captions, a template gallery and saved presets.","What I found: a quick-presets gallery makes creator-ready looks easy to browse."],
 ["What is automatic: captions and timing can be generated; I choose a template and style settings.","What is automatic: after I choose a preset, the system applies the treatment automatically."],
 ["What still needs me: selecting the template, font and detailed styling.","What still needs me: selecting the preset and adjusting it if needed."],
 ["What I would take: fast generation and direct controls.","What I would take: lively looks and simple style discovery."]],[CW/2,CW/2]),Spacer(1,7),
     box(P("In neither workflow did I verify a one-input system that automatically decides placement, typography, emphasis, color and motion together.","Bodyf"),PALE,8)]

# PAGE 9: paired same-source comparisons across two clips
S += [PageBreak(),P("PART 1  /  SAME-SOURCE OUTPUT REVIEW","Kick"),P("Our output and VEED across two clips","H1f"),
      P("I compared our output with VEED on two clips: a two-person interview and an industrial video. Both show the same source footage with captions in different positions."),
      rimg(TWO_CLIP_COMPARISON,mh=4.55*inch),
      P("The examples show different placement behavior on the same footage across a two-person interview and an industrial scene with a person beside large equipment. These are selected comparisons to make the behavior visible, not proof that one system wins every scene.","Capf"),
      P("What I take from this","H2f"),bullet("This makes the placement difference easier to see across two kinds of footage."),
      bullet("I don't have clean matching exports for every other product, so those pages show the workflows I tested rather than a direct output comparison.")]

# PAGE 10: wins and losses
S += [PageBreak(),P("PART 2  /  REVIEW","Kick"),P("Where I think we are right now","H1f")]
wl=Table([[P("WHERE I THINK WE ARE AHEAD","CellHeadf"),P("WHERE COMPETITORS ARE AHEAD","CellHeadf")],
 [P("• We already have speech and visual signals available to the caption pipeline.<br/>• We have placement reasoning that can account for faces, occupied areas and temporal stability.<br/>• We have rule-based typography, emphasis, palette and motion decisions that can be gathered into a repeatable plan.<br/><b>What I think this gives us:</b> a strong base for making more of the caption decisions automatically.","Cellf"),
  P("• In the outputs I reviewed, VEED and Submagic looked more polished across several styles.<br/>• Their template galleries and preview/editing flows are easier to understand quickly.<br/>• OpusClip is strong at social reframing; CueFrame demonstrates subject compositing such as text behind the subject.<br/>• We still need broader same-source comparisons.<br/><b>What I don't claim:</b> our output is already better across the board.","Cellf")]],colWidths=[CW/2,CW/2])
wl.setStyle(TableStyle([("BACKGROUND",(0,0),(0,0),colors.HexColor("#"+BLUE)),("BACKGROUND",(1,0),(1,0),colors.HexColor("#"+RED)),("BACKGROUND",(0,1),(-1,1),colors.HexColor("#"+PALE)),("GRID",(0,0),(-1,-1),.5,colors.HexColor("#"+GRID)),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),8),("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8)]))
S += [wl,Spacer(1,10),P("My take","H2f"),box(P("I think our biggest advantage is that we've built the pieces needed to solve the whole caption decision problem together, instead of treating placement, style and emphasis as completely separate features. None of this matters unless the output actually looks better, so that's what I want to prove next.","Callf"),GREEN,10),Spacer(1,8),
      P("What I have seen so far","H2f"),P("In the selected examples on page 9, the placement choices are visibly different between our system and VEED. I want to test more scenes before claiming that one approach is consistently better.","Bodyf")]

# PAGE 11: lessons from each
S += [PageBreak(),P("PART 2  /  REVIEW","Kick"),P("What I would take from each product","H1f"),
      ctable([["Product","What I would take from it","Why it matters to us"],
       ["VEED","Template polish, typography, motion and simple editing.","It is the closest practical benchmark for a fast, polished result."],
       ["Adobe","The trade-off between placement stability and subject avoidance. Simple correction UX.","Useful prior research, even though I could not verify it in the current editor."],
       ["OpusClip","Strong subject tracking and aspect-aware behavior.","Those signals can inform framing without conflating reframing with caption placement."],
       ["CueFrame","Richer composition such as text behind the subject.","A useful creative option that should remain editable."],
       ["Captik","Simple controls and quick preset browsing.","Make corrections and style choices easy to understand."],
       ["Submagic","Energy and variety in creator-ready presets.","Help people get a polished look quickly."]],
       [0.78*inch,3.25*inch,3.37*inch]),Spacer(1,12),
      box(P("I want us to take the product lessons without treating another editor's implementation as our blueprint.","Callf"),PALE_BLUE,9),Spacer(1,10),
      P("What stood out to me","H2f"),P("Competitors make individual steps easy. I think we can connect placement, typography, emphasis, color, motion and timing to the same view of speech and video, then keep that visual identity coherent across the clip.")]

# PAGE 12: current flow
S += [PageBreak(),P("PART 2  /  CURRENT SYSTEM","Kick"),P("Our current flow","H1f"),
      rimg(FIGURES["current_flow"],mh=4.0*inch),
      P("This is what our current system does: it combines speech timing, visual evidence where available and style decisions, then turns the plan into measured captions and rendered frames.","Bodyf"),
      ctable([["What is already in the current system","What I still want us to improve or prove"],
       ["Transcription, normalized words, word timing, phrase grouping and reveal behavior in current styles.","Consistent timing and grouping across our common video types."],
       ["People, faces, occupied areas and shot changes can inform placement and styling.","Placement quality with moving subjects and multi-person scenes."],
       ["Typography, palette, phrase emphasis and motion are shaped by our current styles and rules.","Make the look respond better to the full scene without losing one coherent style."],
       ["Where we use it, a deterministic CreativePlan can be inspected and replayed before layout and rendering.","Bring the useful decisions together more consistently and validate output quality with creator feedback."]],
       [3.56*inch,3.84*inch]),Spacer(1,7),P("One clear limit","H2f"),P("Placement and visual analysis are not yet used consistently in every output. Our current style choices mostly come from rules and profiles. The LLM/VLM reasoning shown later is a proposal, not something we have already shipped.","Bodyf")]

# PAGE 13: productize the existing Content Aware engine
S += [PageBreak(),P("PART 3  /  MY PROPOSAL","Kick"),P("Productize Content Aware","H1f"),
      P("The main thing I took from the audit is that I could not verify a production system in the products I tested that consistently relocates captions based on scene and subject over time. Competitors have useful pieces - polished templates, face detection, tracking, reframing and text behind a person - but those are not the same as captions that continuously use scene context to decide where they should appear."),
      box(P("We already have most of the core pipeline needed for Content Aware. My next step is to make it reliable, consistent and polished enough to ship.","Callf"),GREEN,9),Spacer(1,7)]
ui_pair=Table([[P("CURRENT SUBTITLE GENERATOR","CellHeadf"),P("CONTENT AWARE PRODUCT DIRECTION","CellHeadf")],
               [rimg(FIGURES["current_ui"],mw=CW/2-12,mh=1.72*inch),rimg(FIGURES["content_aware_ui"],mw=CW/2-12,mh=1.72*inch)]],
              colWidths=[CW/2,CW/2],hAlign="CENTER")
ui_pair.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#"+NAVY)),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                             ("GRID",(0,0),(-1,-1),.35,colors.HexColor("#"+GRID)),
                             ("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),
                             ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
S += [ui_pair,Spacer(1,5),
      P("Our Subtitle Generator already has four caption templates, so we can extend the existing experience instead of redesigning it from scratch. I would add one clear option above them: <b>Content Aware Subtitles</b> - Automatically adapts caption placement to the video."),
      P("Behind that simple choice, the system can use speech timing, faces and people, occupied and open regions, speaker cues, shot changes and temporal stability to choose a readable place for captions. Creators should see one Content Aware option, not a row of detector and placement toggles."),
      P("Based on the products I tested, this appears to be an area where we can differentiate rather than simply match an existing caption workflow. I would use VEED, Submagic and others as references for typography, composition, emphasis, animation and creator-facing polish - not as a blueprint for automatic placement.","Bodyf")]

# PAGE 14: develop adaptive templates alongside Content Aware
S += [PageBreak(),P("PART 3  /  BUILD AND PROVE","Kick"),P("Develop Content Aware and templates in parallel","H1f"),
      P("The caption pipeline, planning system and renderer are already available. We can keep improving Content Aware placement while expanding the template library; we do not need to finish one before starting the other."),
      P("The template defines the creative language, while Content Aware decides how that language should fit the actual footage. Placement is the immediate Content Aware capability; typography, palette, emphasis and motion can become progressively more adaptive. That gives us the polish and predictability of templates without losing scene awareness."),
      ctable([["TRACK A  /  CONTENT AWARE","TRACK B  /  DYNAMIC TEMPLATES"],
              ["Improve placement consistency, speaker-relative behavior, multi-person scenes, shot changes, temporal stability and natural positioning.",
               "Build richer typography, caption composition, motion and emphasis, with polished creator-ready looks."]],[CW/2,CW/2]),
      P("Both tracks can use the same CreativePlan and renderer.","Smallf"),
      P("How the pieces fit together","H2f"),
      rimg(PAGE14_FLOW,mw=CW,mh=2.65*inch),
      P("What I would do next","H2f"),
      ctable([["Next step","What I would work on"],
              ["1. Validate and polish Content Aware","Improve placement across single-person scenes, multi-person scenes, moving subjects and shot changes."],
              ["2. Polish the output","Use competitor examples to improve typography, emphasis, animation and overall caption quality."],
              ["3. Expand templates","Build richer dynamic template styles on the existing pipeline."],
              ["4. Add stronger reasoning","Use LLM/VLM for semantic emphasis, tone, visual context and style intent; keep exact layout deterministic."],
              ["5. Benchmark continuously","Compare identical clips and timestamps against VEED and other competitors."]],
             [1.62*inch,CW-1.62*inch]),Spacer(1,6),
      box(P("The audit did not give me a like-for-like system that combines the full Content Aware behavior we are building. It showed that this broader system may itself be the product opportunity. I think we should productize and polish Content Aware while using competitors to guide the quality and variety of our caption templates.","Bodyf"),GREEN,7),Spacer(1,4),
      P("References: hands-on screens and outputs reviewed 28 Sep 2026. Prior research: <link href='https://research.adobe.com/news/content-aware-video-captioning-in-adobe-express/' color='#4475D8'>Adobe content-aware captioning</link>. Product pages: <link href='https://www.veed.io/tools/auto-subtitle-generator-online/dynamic-subtitles' color='#4475D8'>VEED</link>, <link href='https://helpx.adobe.com/express/web/video-creation-and-editing/edit-videos/caption-video.html' color='#4475D8'>Adobe Express</link>, <link href='https://www.opus.pro/captions' color='#4475D8'>OpusClip</link>, <link href='https://docs.cueframe.ai/docs/quickstart' color='#4475D8'>CueFrame</link>, <link href='https://captik.in/' color='#4475D8'>Captik</link>, <link href='https://www.submagic.co/' color='#4475D8'>Submagic</link>, <link href='https://skapo.io/' color='#4475D8'>Skapo</link> and <link href='https://apps.apple.com/gb/app/capscribe-auto-captions/id6801041856?platform=vision' color='#4475D8'>CapScribe</link>.","Tinyf")]

PDFDoc(PDF).build(S)

# ------------------------------ DOCX -------------------------------------
doc = Document()
sec=doc.sections[0]
sec.top_margin=Inches(.62);sec.bottom_margin=Inches(.55);sec.left_margin=Inches(.58);sec.right_margin=Inches(.58)
sec.header_distance=Inches(.28);sec.footer_distance=Inches(.28)
normal=doc.styles["Normal"];normal.font.name="Montserrat";normal.font.size=Pt(10);normal.font.color.rgb=RGBColor.from_string(INK)
normal.paragraph_format.space_after=Pt(4)
for sty_name,size,col in [("Title",25,NAVY),("Heading 1",18,NAVY),("Heading 2",12,NAVY),("Heading 3",10,NAVY)]:
    st=doc.styles[sty_name];st.font.name="Montserrat";st.font.size=Pt(size);st.font.bold=True;st.font.color.rgb=RGBColor.from_string(col)
    st.paragraph_format.space_before=Pt(5);st.paragraph_format.space_after=Pt(4)
header=sec.header.paragraphs[0];header.alignment=WD_ALIGN_PARAGRAPH.RIGHT
run=header.add_run("MAGIC HOUR  /  DAY 27 MARKET REVIEW");run.font.name="Montserrat";run.font.size=Pt(7);run.font.color.rgb=RGBColor.from_string(MUTED)
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
run=footer.add_run("Audit  |  Review  |  Proposal");run.font.name="Montserrat";run.font.size=Pt(7);run.font.color.rgb=RGBColor.from_string(MUTED)

def shade_cell(cell, fill):
    tcPr=cell._tc.get_or_add_tcPr();shd=OxmlElement("w:shd");shd.set(qn("w:fill"),fill);tcPr.append(shd)
def set_cell_text(cell,text,bold=False,color=INK,size=8):
    cell.text=""
    p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.0
    r=p.add_run(str(text).replace("<br/>"," "));r.bold=bold;r.font.name="Montserrat";r.font.size=Pt(size);r.font.color.rgb=RGBColor.from_string(color)
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
def dtbl(rows, widths=None, font_size=8.2):
    t=doc.add_table(rows=0,cols=len(rows[0]));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    if widths:
        for col,w in zip(t.columns,widths):col.width=Inches(w)
    for ri,row in enumerate(rows):
        cells=t.add_row().cells
        for ci,val in enumerate(row):
            if widths:cells[ci].width=Inches(widths[ci])
            set_cell_text(cells[ci],val,bold=ri==0,color=WHITE if ri==0 else INK,size=8.0 if ri==0 else font_size)
            shade_cell(cells[ci],NAVY if ri==0 else (PALE if ri%2==0 else WHITE))
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
    return t
def dpara(text="",style=None,bold_prefix=None,color=None,size=None,align=None):
    p=doc.add_paragraph(style=style)
    if align is not None:p.alignment=align
    if bold_prefix and text.startswith(bold_prefix):
        a=p.add_run(bold_prefix);a.bold=True;b=p.add_run(text[len(bold_prefix):]);runs=[a,b]
    else:runs=[p.add_run(text)]
    for r in runs:
        r.font.name="Montserrat"
        if color:r.font.color.rgb=RGBColor.from_string(color)
        if size:r.font.size=Pt(size)
    return p
def dh1(text):dpara(text,"Heading 1")
def dh2(text):dpara(text,"Heading 2")
def dkicker(text):dpara(text,color=RED,size=8,bold_prefix=text)
def dbullet(text):
    p=doc.add_paragraph(style="Normal");p.paragraph_format.left_indent=Inches(.16);p.paragraph_format.first_line_indent=Inches(-.12);p.paragraph_format.space_after=Pt(2)
    r=p.add_run("• "+text);r.font.name="Montserrat";r.font.size=Pt(9.5)
def dimage(path,width=6.75):
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(1)
    p.add_run().add_picture(str(path),width=Inches(width))
def dcaption(text):dpara(text,color=MUTED,size=8)
def dcallout(text):
    t=doc.add_table(rows=1,cols=1);c=t.cell(0,0);shade_cell(c,GREEN);set_cell_text(c,text,bold=True,color=NAVY,size=11)
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
def dpbreak():doc.add_page_break()

# DOCX PAGE 1
dpara("DAY 27  •  28 SEPTEMBER 2026",color=RED,size=8,bold_prefix="DAY 27  •  28 SEPTEMBER 2026")
dpara("MAGIC HOUR\nAutomatic Caption System","Title")
dpara("My audit, review & proposal",color=MUTED,size=11)
dcallout("What I found: most tools automate parts of captions.\nI think our opportunity is to productize Content Aware and build polished templates around it.")
dh2("Executive summary")
dpara("Over the last few days I tested VEED, Adobe Express, OpusClip, CueFrame, Captik and Submagic to see how much of caption creation they actually automate. Most generate captions and make polished styles, animations and editing controls easy to use. I couldn't find one tested workflow that makes the whole set of scene-based placement and creative style decisions together.")
dpara("We have already built speech processing, visual analysis, placement reasoning, typography, emphasis, color and motion planning, plus deterministic rendering. The remaining work is to connect these decisions more consistently and validate the output against competitors.")
dpara("VEED was the closest practical benchmark for polished caption generation. My next step is to productize and polish Content Aware, starting with scene-aware placement, while building templates that give creators predictable creative choices. Future language and visual reasoning can make typography, palette, emphasis and motion progressively more adaptive; I want to validate the result against VEED on the same footage.")
dh2("The product question");dpara("Can one video input produce captions that are not only accurate and polished, but also placed and directed for the actual scene - with fewer creator decisions?","Heading 1")

# DOCX PAGE 2
dpbreak();dkicker("PART 1  /  MY AUDIT");dh1("Platforms I audited")
dpara("I tested these mainly to answer one question: how much of the caption decision is actually automatic? This table reflects the workflows I could access and test.")
dtbl(market_rows,[.78,.88,.78,.75,1.00,1.35,1.80],8.0)
dcallout("What stood out to me: these tools automate useful parts, but I didn't find one tested workflow that makes the visual and timing decisions together.")
dh2("Other products I looked at");dpara("Captions AI and Vizard informed my broader research, but I did not test them as deeply or compare their outputs like-for-like. Skapo advertises face-aware caption placement that keeps captions below the speaker's face. CapScribe's recent release notes describe Smart Placement that positions captions to avoid faces and on-screen text. I did not test either workflow deeply enough for a like-for-like comparison.")
dpara("I based the main comparison on the product workflows and output screenshots I personally reviewed. Adobe's published research is useful background, but I couldn't verify the same behavior in the editor I tested.")

# DOCX PAGE 3
dpbreak();dkicker("PART 1  /  WHAT WE HAVE BUILT");dh1("What we have built so far")
dpara("Before deciding what to propose next, I went back through what we've built over the last few weeks. I want to show what our current caption system already does.")
dtbl([["Part of the system","What we currently have"],
 ["Speech","We transcribe speech, normalize text and preserve word-level timing. We group words into phrases and support progressive word reveal in applicable styles. Some design-system paths also coalesce nearby words into shared display beats."],
 ["Visual understanding","We analyze people, faces, occupied areas, selected foreground object/product classes and shot changes. Some current styles also use sampled color, brightness and visual density. These visual signals help placement and styling, though they are not used in every output."],
 ["Placement","We've built safe placement and visual-evidence reasoning that can account for people, faces, occupied areas and temporal stability. Placement behavior still needs to work more consistently across our outputs."],
 ["Creative styling","Our current styles combine typography, palette, emphasis and motion. Most decisions come from rules and style profiles; some also use speech rhythm and sampled visual contrast."],
 ["CreativePlan / final output","Where the plan is used, we compile the caption decisions into a deterministic CreativePlan before layout and rendering. That makes the result reproducible and easier to inspect."]],[1.42,5.98],8.1)
dimage(OUTPUT_GALLERY,6.6);dcaption("Existing output review frames: two-person interview, portrait clip and industrial video. The next step is to make these pieces work consistently as Content Aware, polish the output and validate it on the same clips as competitors.")

# DOCX PAGES 4-8 competitor audit
competitors=[
 ("VEED","Closest practical benchmark","Among the products I tested, VEED was the strongest practical benchmark for polished automatic caption generation.",FIGURES["veed_audit"],
  "What I found: the captions are polished, the template options are mature and the editor makes it quick to get a usable result.\nWhat is actually automatic: transcription and timing are automatic, and VEED's Dynamic Subtitles can automatically emphasize key words. I still choose the overall caption look, and in my tests I did not verify captions automatically relocating based on each scene.\nWhat still needs user input: I can adjust the styling or position after generation.\nWhat I think we can take from it: match the polish, typography, motion and fast editing experience.","This supplied VEED frame shows its bold yellow caption treatment. It does not show how the caption position was selected."),
 ("Adobe Express","My hands-on test","I tested Adobe Express because Adobe previously published research on content-aware caption placement.",FIGURES["adobe_editor"],
  "What I found: the workflow I tested gave me caption generation plus manual layout and animation controls.\nWhat is actually automatic: caption generation is available. I couldn't find or reproduce the published face-aware placement behavior in the editor I tested.\nWhat still needs user input: I select a group, choose animation and work with separate timeline tracks.\nWhat I think we can take from it: the research is useful prior art for the trade-off between placement stability and subject avoidance, not a current like-for-like product feature.","My Adobe Express editor screenshot. I could not verify automatic content-aware placement in this current workflow."),
 ("OpusClip","Strong social reframing","OpusClip is strong at turning long videos into short social clips and reframing them.",FIGURES["opus_editor"],
  "What I found: in the workflow I tested, the visual intelligence I could observe was mainly used for reframing and subject tracking. I could not verify it being used for scene-based caption placement.\nWhat is actually automatic: it finds clips and supports automatic social framing. The screen also shows captions and 9:16 output tools.\nWhat still needs user input: I can review clips, choose output format and adjust caption style. I didn't verify automatic scene-based caption relocation.\nWhat I think we can take from it: subject tracking and aspect-aware framing are useful signals, distinct from caption placement.","My OpusClip project screenshot shows the social-video workflow and framing controls I tested."),
 ("CueFrame","Composition and editing","I found CueFrame interesting for composition and editing, especially behind-subject text and its structured editor.",[FIGURES["cue_output"],FIGURES["cue_editor"]],
  "What I found: the output shows a large title behind the speaker and a separate spoken caption.\nWhat is actually automatic: CueFrame documents transcript-based captions, face/speaker detection and automated edit proposals through its API/Director. I did not verify a workflow that automatically determines caption placement from the scene.\nWhat still needs user input: the editor exposes manual controls for text, accent, font, position, width, parallax, layer and timing.\nWhat I think we can take from it: explore richer composition, including text behind the subject, while keeping the choices editable.","Left: CueFrame output. Right: the editor controls I saw for the selected overlay."),
 ("Captik","Caption editor","Captik gives a fast caption workflow with a template gallery and direct style controls.",FIGURES["captik_editor"],
  "What I found: the editor shows timed captions, a template gallery and saved presets.\nWhat is actually automatic: captions and timing can be generated; I choose a template and style settings.\nWhat still needs user input: I select the template, font and detailed styling.\nWhat I think we can take from it: keep generation fast and controls direct.","My Captik editor screenshot shows the gallery, saved presets and word-level timeline."),
 ("Submagic","Social caption presets","Submagic makes high-energy caption looks quick to browse and apply.",FIGURES["submagic_presets"],
  "What I found: the quick-presets screen makes creator-ready looks easy to browse.\nWhat is actually automatic: after I choose a preset, the system applies the treatment automatically.\nWhat still needs user input: I select the preset and adjust it if needed.\nWhat I think we can take from it: offer lively looks and simple style discovery.","My Submagic screenshot shows the quick-presets screen; the selected look is explicit.")]
for idx,(name,sub,desc,imgs,body,cap) in enumerate(competitors):
    dpbreak();dkicker("PART 1  /  WHAT I FOUND")
    if name=="VEED":dkicker("CLOSEST PRACTICAL CAPTION BENCHMARK")
    dh1(name);dpara(desc)
    if isinstance(imgs,list):
        t=doc.add_table(rows=1,cols=2);t.alignment=WD_TABLE_ALIGNMENT.CENTER
        for c,path in zip(t.rows[0].cells,imgs):
            p=c.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.add_run().add_picture(str(path),width=Inches(3.1))
    else:dimage(imgs,6.6)
    dcaption(cap)
    for line in body.split("\n"):
        if ":" in line:
            key,val=line.split(":",1);p=doc.add_paragraph();p.paragraph_format.space_after=Pt(3);r=p.add_run(key+":");r.bold=True;r.font.name="Montserrat";r.font.size=Pt(9);r=p.add_run(val);r.font.name="Montserrat";r.font.size=Pt(9)
        else:dpara(line)

# DOCX PAGE 9 matched outputs across two clips
dpbreak();dkicker("PART 1  /  SAME-SOURCE OUTPUT REVIEW");dh1("Our output and VEED across two clips")
dpara("I compared our output with VEED on two clips: a two-person interview and an industrial video. Both show the same source footage with captions in different positions.")
dimage(TWO_CLIP_COMPARISON,6.6)
dcaption("The examples show different placement behavior on the same footage across a two-person interview and an industrial scene with a person beside large equipment. These selected comparisons make the behavior visible; they don't prove one system wins every scene.")
dh2("What I take from this");dbullet("This makes the placement difference easier to see across two kinds of footage.")
dbullet("I don't have clean matching exports for every other product, so those pages show the workflows I tested, not direct output comparisons.")

# DOCX PAGE 10 wins/loses
dpbreak();dkicker("PART 2  /  REVIEW");dh1("Where I think we are right now")
dtbl([["Where I think we are ahead","Where competitors are ahead"],
 ["• We already have speech and visual signals available to the caption pipeline.\n• Our placement work can consider faces, occupied areas and temporal stability.\n• We have rule-based typography, emphasis, palette and motion decisions that can be gathered into a repeatable plan.\n\nI think this gives us a strong base for automating more of the caption decisions.","• In the outputs I reviewed, VEED and Submagic looked more polished across several styles.\n• Their template galleries and editing flows are easier to understand quickly.\n• OpusClip is strong at social reframing; CueFrame demonstrates subject compositing such as text behind the subject.\n• We still need broader same-source comparisons.\n\nI don't claim our output is already better across the board."]],[3.68,3.68],8)
dh2("My take");dcallout("I think our biggest advantage is that we've built the pieces needed to solve the whole caption decision problem together, instead of treating placement, style and emphasis as completely separate features. None of this matters unless the output actually looks better, so that's what I want to prove next.")
dh2("What I have seen so far");dpara("In the selected examples on page 9, the placement choices are visibly different between our system and VEED. I want to test more scenes before claiming that one approach is consistently better.")

# DOCX PAGE 11 lessons
dpbreak();dkicker("PART 2  /  REVIEW");dh1("What I would take from each product")
dtbl([["Product","What I would take from it","Why it matters to us"],
 ["VEED","Template polish, typography, motion and simple editing.","Closest practical benchmark for a fast, polished result."],
 ["Adobe","The trade-off between placement stability and subject avoidance. Simple correction UX.","Useful prior research, though I couldn't verify it in the current editor."],
 ["OpusClip","Strong subject tracking and aspect-aware behavior.","Those signals can inform framing without conflating reframing with caption placement."],
 ["CueFrame","Richer composition such as text behind the subject.","A creative option that should stay editable."],
 ["Captik","Simple controls and quick preset browsing.","Make corrections and style choices easy to understand."],
 ["Submagic","Energy and variety in creator-ready presets.","Help creators get a polished look quickly."]],[.88,3.1,3.38],8)
dcallout("I want us to take the product lessons without treating another editor's implementation as our blueprint.")
dh2("What stood out to me");dpara("Competitors make individual steps easy. I think we can connect placement, typography, emphasis, color, motion and timing to the same view of speech and video, then keep that identity coherent across the clip.")

# DOCX PAGE 12 current flow
dpbreak();dkicker("PART 2  /  CURRENT SYSTEM");dh1("Our current flow")
dimage(FIGURES["current_flow"],6.4)
dpara("This is what our current system does: it combines speech timing, visual evidence where available and style decisions, then turns the plan into measured captions and rendered frames.")
dtbl([["What is already in the current system","What I still want us to improve or prove"],
 ["Transcription, normalized words, word timing, phrase grouping and reveal behavior in current styles.","Consistent timing and grouping across common video types."],
 ["People, faces, occupied areas and shot changes can inform placement and styling.","Placement quality with moving subjects and multi-person scenes."],
 ["Typography, palette, phrase emphasis and motion are shaped by current styles and rules.","Make the look respond better to the scene without losing one coherent style."],
 ["Where we use it, a deterministic CreativePlan can be inspected and replayed before layout and rendering.","Bring the useful decisions together more consistently and validate output quality with creator feedback."]],[3.56,3.84],8)
dpara("One clear limit: placement and visual analysis are not yet used consistently in every output. Our current style choices mostly come from rules and profiles. The LLM/VLM reasoning shown later is a proposal, not something we have already shipped.")

# DOCX PAGE 13 proposal
dpbreak();dkicker("PART 3  /  MY PROPOSAL");dh1("Productize Content Aware")
dpara("The main thing I took from the audit is that I could not verify a production system in the products I tested that consistently relocates captions based on scene and subject over time. Competitors have useful pieces - polished templates, face detection, tracking, reframing and text behind a person - but those are not the same as captions that continuously use scene context to decide where they should appear.")
dcallout("We already have most of the core pipeline needed for Content Aware. My next step is to make it reliable, consistent and polished enough to ship.")
ui=doc.add_table(rows=2,cols=2);ui.alignment=WD_TABLE_ALIGNMENT.CENTER;ui.autofit=False
for c,label in zip(ui.rows[0].cells,["CURRENT SUBTITLE GENERATOR","CONTENT AWARE PRODUCT DIRECTION"]):set_cell_text(c,label,bold=True,color=WHITE,size=8);shade_cell(c,NAVY)
for c,path in zip(ui.rows[1].cells,[FIGURES["current_ui"],FIGURES["content_aware_ui"]]):
 c.width=Inches(3.4);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER;pimg=c.paragraphs[0];pimg.alignment=WD_ALIGN_PARAGRAPH.CENTER;pimg.add_run().add_picture(str(path),width=Inches(3.25))
dpara("Our Subtitle Generator already has four caption templates, so we can extend the existing experience instead of redesigning it from scratch. I would add one clear option above them: Content Aware Subtitles - Automatically adapts caption placement to the video.")
dpara("Behind that simple choice, the system can use speech timing, faces and people, occupied and open regions, speaker cues, shot changes and temporal stability to choose a readable place for captions. Creators should see one Content Aware option, not a row of detector and placement toggles.")
dpara("Based on the products I tested, this appears to be an area where we can differentiate rather than simply match an existing caption workflow. I would use VEED, Submagic and others as references for typography, composition, emphasis, animation and creator-facing polish - not as a blueprint for automatic placement.")

# DOCX PAGE 14 productization, parallel tracks, technical direction and next steps
dpbreak();dkicker("PART 3  /  BUILD AND PROVE");dh1("Develop Content Aware and templates in parallel")
dpara("The caption pipeline, planning system and renderer are already available. We can keep improving Content Aware placement while expanding the template library; we do not need to finish one before starting the other.")
dpara("The template defines the creative language, while Content Aware decides how that language should fit the actual footage. Placement is the immediate Content Aware capability; typography, palette, emphasis and motion can become progressively more adaptive. That gives us the polish and predictability of templates without losing scene awareness.")
dtbl([["Track A / Content Aware","Track B / Dynamic templates"],["Improve placement consistency, speaker-relative behavior, multi-person scenes, shot changes, temporal stability and natural positioning.","Build richer typography, caption composition, motion and emphasis, with polished creator-ready looks."],["Both tracks share the same CreativePlan and renderer.","Both tracks share the same CreativePlan and renderer."]],[3.68,3.68],8)
dh2("How the pieces fit together")
dimage(PAGE14_FLOW,6.65)
dh2("What I would do next")
dtbl([["Next step","What I would work on"],["1. Validate and polish Content Aware","Improve placement across single-person scenes, multi-person scenes, moving subjects and shot changes."],["2. Polish the output","Use competitor examples to improve typography, emphasis, animation and overall caption quality."],["3. Expand templates","Build richer dynamic template styles on the existing pipeline."],["4. Add stronger reasoning","Use LLM/VLM for semantic emphasis, tone, visual context and style intent; keep exact layout deterministic."],["5. Benchmark continuously","Compare identical clips and timestamps against VEED and other competitors."]],[1.62,5.78],8)
dcallout("The audit did not give me a like-for-like system that combines the full Content Aware behavior we are building. It showed that this broader system may itself be the product opportunity. I think we should productize and polish Content Aware while using competitors to guide the quality and variety of our caption templates.")
dpara("References: hands-on screens and outputs reviewed 28 Sep 2026; prior Adobe content-aware captioning research; VEED, Adobe Express, OpusClip, CueFrame, Captik, Submagic, Skapo and CapScribe product pages.",size=8)

doc.save(DOCX)

# Compact README documents every final figure and the evidence boundary.
figure_rows=[
 ("01_veed_caption_output.png","VEED output frame supplied in the direct audit; evidence of visible style only."),
 ("02_adobe_express_editor.png","User-supplied Adobe Express animation/editor screenshot."),
 ("03_opusclip_project.png","User-supplied OpusClip project/reframing screen."),
 ("04_cueframe_behind_subject_output.png","User-supplied CueFrame behind-subject output."),
 ("05_cueframe_editor_controls.png","User-supplied CueFrame overlay editor screen."),
 ("06_captik_editor_templates.png","User-supplied Captik caption editor and template gallery."),
 ("07_submagic_quick_presets.png","User-supplied Submagic quick-preset gallery."),
 ("08_magic_hour_tom_23_56.png","Existing Magic Hour V3 output review, Tom interview sample at 00:23.56."),
 ("09_veed_tom_23_56.png","Existing VEED output review from same Tom interview sample and timestamp."),
 ("10_matched_magic_hour_veed_sequence.png","Earlier interview-only sequence retained in the figures folder; the report now uses two different source clips."),
 ("11_current_magic_hour_flow.png","Current caption flow at product capability level; model reasoning remains in the proposal."),
 ("12_proposed_caption_direction.png","Next-phase LLM/VLM/context/geometry workflow; a proposal, not a claim about the current system."),
 ("13_current_magic_hour_output_examples.png","Three existing output review frames: multi-person interview with emphasis, portrait clip and industrial video."),
 ("14_magic_hour_interview_style_output.png","Existing Magic Hour interview frame showing mixed typography and emphasis."),
 ("15_magic_hour_industrial_output.png","Existing Magic Hour industrial-video caption output frame."),
 ("16_two_clip_magic_hour_veed_comparison.png","Existing same-source outputs compared across a two-person interview and an industrial clip."),
 ("17_current_auto_subtitle_generator_ui.png","User-supplied screenshot of the current Auto Subtitle Generator and visible template choices."),
 ("18_content_aware_ui_concept.png","User-supplied concept screenshot showing the proposed Content Aware option and adaptive template experience."),
 ("22_page14_detailed_product_flow.png","Page 14 flow chart showing the existing Content Aware foundation, future language/visual model inputs and deterministic layout and rendering."),
]
README.write_text("""# Day 27 Founder Report\n\n## Deliverables\n\n- `Day_27_Founder_Audit_Review_Proposal.pdf` - 14-page founder-facing report.\n- `Day_27_Founder_Audit_Review_Proposal.docx` - editable Word source document.\n- `Day_27_Magic_Hour_Audit_Review_Proposal_Figures/` - every image and diagram used in the report.\n\n## Pages\n\n1. Executive summary and decision question\n2. Platforms I audited\n3. What we have built so far\n4. VEED: my closest practical benchmark\n5. Adobe Express: current editor and prior research\n6. OpusClip: reframing and subject tracking\n7. CueFrame: composition and editing\n8. Captik and Submagic: caption workflows and presets\n9. Our output and VEED across two clips\n10. Where I think we are right now\n11. What I would take from each product\n12. Our current flow and what I want to prove\n13. Productize Content Aware\n14. Develop Content Aware and templates in parallel\n\n## Figure sources\n\n"""+"\n".join(f"- `{n}` - {desc}" for n,desc in figure_rows)+"\n\n## Competitor evidence used\n\nI personally reviewed the supplied screenshots and output samples for VEED, Adobe Express, OpusClip, CueFrame, Captik and Submagic. Existing same-source output frames were used only for our system and VEED. I excluded the older four-way sheet because it mixes source footage and has missing/misaligned exports. Adobe research is cited as prior art, not verified current product behavior.\n\n## Evidence boundary\n\nThe competitor descriptions reflect the workflows and outputs I reviewed on 28 September 2026. A screenshot shows only the visible UI or frame. The same-source examples show selected placement differences in two scenes; I do not use them to claim an overall winner. LLM/VLM reasoning and adaptive templates are proposals, not finished parts of our current system.\n",encoding="utf-8")
print(f"PDF: {PDF}\nDOCX: {DOCX}\nFIGURES: {FIGDIR}\nREADME: {README}")
