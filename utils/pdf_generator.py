"""
utils/pdf_generator.py — Resume PDF Generator
==============================================
Converts plain text resume into a cleanly formatted PDF using fpdf2.
Used for downloading optimized/tailored/rewritten resumes as PDF.
"""

import re
from fpdf import FPDF


# ── Section header detection ───────────────────────────────────────────────────

SECTION_KEYWORDS = [
    "SUMMARY", "OBJECTIVE", "PROFILE", "ABOUT",
    "EXPERIENCE", "WORK EXPERIENCE", "PROFESSIONAL EXPERIENCE",
    "EDUCATION", "ACADEMIC BACKGROUND",
    "SKILLS", "TECHNICAL SKILLS", "CORE COMPETENCIES",
    "PROJECTS", "PERSONAL PROJECTS", "KEY PROJECTS",
    "CERTIFICATIONS", "CERTIFICATES", "ACHIEVEMENTS", "AWARDS",
    "LANGUAGES", "INTERESTS", "VOLUNTEER", "PUBLICATIONS",
]


def _is_section_header(line: str) -> bool:
    """Return True if this line looks like a resume section header."""
    stripped = line.strip().upper().rstrip(":- ")
    return any(stripped == kw or stripped.startswith(kw + " ") for kw in SECTION_KEYWORDS)


def _is_bullet(line: str) -> bool:
    """Return True if this line is a bullet point."""
    return line.strip().startswith(("•", "-", "*", "–", "▸", "◦", "·"))


def _clean_bullet(line: str) -> str:
    """Remove the leading bullet character."""
    return re.sub(r"^[•\-\*–▸◦·]\s*", "", line.strip())


def _safe_text(text: str) -> str:
    """Replace characters that fpdf can't encode in Latin-1."""
    replacements = {
        "\u2013": "-", "\u2014": "-", "\u2022": "-",
        "\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
        "\u2026": "...", "\u00e2": "a",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "ignore").decode("latin-1")


# ── PDF Class ─────────────────────────────────────────────────────────────────

class ResumePDF(FPDF):
    def header(self):
        pass  # no automatic header

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", size=7)
        self.set_text_color(150, 150, 150)
        self.cell(0, 5, f"Page {self.page_no()}", align="C")


def generate_resume_pdf(resume_text: str) -> bytes:
    """
    Convert plain-text resume into a styled PDF.

    Args:
        resume_text: Resume as plain text (ALL CAPS section headers, • bullets)

    Returns:
        PDF as raw bytes (use with st.download_button)
    """
    pdf = ResumePDF()
    pdf.set_margins(left=18, top=18, right=18)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    lines = resume_text.splitlines()

    for i, line in enumerate(lines):
        raw = _safe_text(line)
        stripped = raw.strip()

        if not stripped:
            pdf.ln(2)
            continue

        if _is_section_header(stripped):
            # Section header — bold, colored
            pdf.ln(3)
            pdf.set_font("Helvetica", style="B", size=11)
            pdf.set_text_color(44, 62, 80)
            pdf.cell(0, 7, stripped.rstrip(":"), new_x="LMARGIN", new_y="NEXT")
            # Underline rule
            pdf.set_draw_color(189, 195, 199)
            pdf.set_line_width(0.3)
            x1, x2, y = pdf.l_margin, pdf.w - pdf.r_margin, pdf.get_y()
            pdf.line(x1, y, x2, y)
            pdf.ln(2)

        elif _is_bullet(stripped):
            # Bullet point
            pdf.set_font("Helvetica", size=9.5)
            pdf.set_text_color(44, 44, 44)
            pdf.set_x(pdf.l_margin + 4)
            pdf.cell(4, 5.5, "\u2022", new_x="RIGHT", new_y="TOP")
            pdf.multi_cell(0, 5.5, _clean_bullet(stripped), new_x="LMARGIN", new_y="NEXT")

        elif i < 4 and not _is_section_header(stripped):
            # Likely name or contact header area
            if i == 0:
                # Name
                pdf.set_font("Helvetica", style="B", size=18)
                pdf.set_text_color(52, 152, 219)
                pdf.cell(0, 10, stripped, new_x="LMARGIN", new_y="NEXT", align="C")
            else:
                # Contact info
                pdf.set_font("Helvetica", size=8.5)
                pdf.set_text_color(120, 120, 120)
                pdf.cell(0, 5, stripped, new_x="LMARGIN", new_y="NEXT", align="C")
        else:
            # Regular paragraph
            pdf.set_font("Helvetica", size=9.5)
            pdf.set_text_color(44, 44, 44)
            pdf.multi_cell(0, 5.5, stripped, new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())