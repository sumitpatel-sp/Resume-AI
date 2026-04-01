# """
# utils/pdf_generator.py — Professional Resume PDF Generator

# Converts optimized resume plain-text into a cleanly formatted,
# ATS-friendly PDF using fpdf2.

# Layout:
#   - Header:   Candidate name + contact line (auto-detected)
#   - Sections: Bold colored header + bullet/paragraph body
#   - Footer:   Page number
# """

# import io
# import re
# from typing import List, Tuple

# from fpdf import FPDF, XPos, YPos


# # ─── Color Palette ─────────────────────────────────────────────────────────────
# COLOR_PRIMARY   = (44, 62, 80)     # Dark navy — section headers
# COLOR_ACCENT    = (52, 152, 219)   # Blue — name / divider lines
# COLOR_BODY      = (44, 44, 44)     # Near-black — body text
# COLOR_LIGHT     = (120, 120, 120)  # Grey — contact / footer
# COLOR_RULE      = (189, 195, 199)  # Light grey — horizontal rules


# # ─── Section Header Keywords ───────────────────────────────────────────────────
# SECTION_KEYWORDS = [
#     "SUMMARY", "OBJECTIVE", "PROFILE",
#     "EXPERIENCE", "WORK EXPERIENCE", "PROFESSIONAL EXPERIENCE", "EMPLOYMENT",
#     "EDUCATION", "ACADEMIC",
#     "SKILLS", "TECHNICAL SKILLS", "CORE SKILLS", "KEY SKILLS",
#     "PROJECTS", "PROJECT",
#     "CERTIFICATIONS", "CERTIFICATES", "LICENSES",
#     "ACHIEVEMENTS", "AWARDS", "HONORS",
#     "LANGUAGES", "INTERESTS", "HOBBIES", "VOLUNTEER", "PUBLICATIONS",
#     "REFERENCES",
# ]

# def _is_section_header(line: str) -> bool:
#     """Return True if the line looks like a resume section header."""
#     stripped = line.strip().upper()
#     # Remove trailing colon/punctuation
#     stripped = stripped.rstrip(":- ")
#     return any(stripped == kw or stripped.startswith(kw + " ") for kw in SECTION_KEYWORDS)


# def _is_bullet(line: str) -> bool:
#     """Return True if line is a bullet point."""
#     s = line.strip()
#     return s.startswith(("•", "-", "*", "–", "▸", "◦", "·"))


# def _clean_bullet(line: str) -> str:
#     """Strip leading bullet character."""
#     return re.sub(r"^[•\-\*–▸◦·]\s*", "", line.strip())


# def _detect_name(lines: List[str]) -> str:
#     """
#     Heuristic: the name is usually the first non-empty line
#     that is NOT a section header and not a contact line.
#     """
#     for line in lines[:5]:
#         s = line.strip()
#         if not s:
#             continue
#         if _is_section_header(s):
#             break
#         # Looks like a name if it has no @ or digits-heavy patterns
#         if "@" not in s and not re.match(r".*\d{5,}", s):
#             return s
#     return ""


# def _detect_contact(lines: List[str], name: str) -> str:
#     """
#     Pull contact info (email, phone, LinkedIn, location) into one line.
#     Looks in the first 8 lines.
#     """
#     contact_parts = []
#     for line in lines[:8]:
#         s = line.strip()
#         if not s or s == name:
#             continue
#         if _is_section_header(s):
#             break
#         # Keep lines that look like contact info
#         if re.search(r"[@|linkedin|github|http|\+\d|\(\d{3}\)|\d{3}[-.\s]\d{3}]", s, re.I):
#             contact_parts.append(s)
#         elif re.match(r"^[\w\s,]+,\s*[A-Z]{2}(\s+\d{5})?$", s):  # City, ST
#             contact_parts.append(s)

#     return "  |  ".join(contact_parts) if contact_parts else ""


# class ResumePDF(FPDF):
#     """Custom FPDF subclass with resume-specific helpers."""

#     def __init__(self):
#         super().__init__(format="A4")
#         self.set_margins(left=18, top=18, right=18)
#         self.set_auto_page_break(auto=True, margin=15)
#         self.add_page()

#     # ── Fonts ──────────────────────────────────────────────────────────────────

#     def set_body_font(self, size: int = 10, bold: bool = False):
#         style = "B" if bold else ""
#         self.set_font("Helvetica", style=style, size=size)

#     # ── Header block (name + contact) ─────────────────────────────────────────

#     def draw_header(self, name: str, contact: str):
#         """Render the resume name + contact header."""
#         # Name
#         self.set_font("Helvetica", style="B", size=22)
#         self.set_text_color(*COLOR_ACCENT)
#         if name:
#             self.cell(0, 10, name, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
#         else:
#             self.cell(0, 10, "Optimized Resume", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")

#         # Contact line
#         if contact:
#             self.set_font("Helvetica", size=8.5)
#             self.set_text_color(*COLOR_LIGHT)
#             self.cell(0, 5, contact, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")

#         # Accent rule
#         self.ln(2)
#         self._draw_rule(color=COLOR_ACCENT, thickness=0.6)
#         self.ln(4)

#     # ── Section header ─────────────────────────────────────────────────────────

#     def draw_section_header(self, text: str):
#         """Render a bold section header with underline rule."""
#         self.set_font("Helvetica", style="B", size=11)
#         self.set_text_color(*COLOR_PRIMARY)
#         self.cell(0, 7, text.upper().rstrip(":"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
#         self._draw_rule(color=COLOR_RULE, thickness=0.3)
#         self.ln(1.5)

#     # ── Body text ──────────────────────────────────────────────────────────────

#     def draw_bullet(self, text: str):
#         """Render a bullet point line."""
#         self.set_font("Helvetica", size=9.5)
#         self.set_text_color(*COLOR_BODY)
#         # Indent + bullet symbol
#         self.set_x(self.l_margin + 4)
#         self.cell(4, 5.5, "\u2022", new_x=XPos.RIGHT, new_y=YPos.TOP)
#         self.multi_cell(
#             w=0, h=5.5, text=text.strip(),
#             new_x=XPos.LMARGIN, new_y=YPos.NEXT
#         )

#     def draw_paragraph(self, text: str):
#         """Render a regular paragraph line."""
#         self.set_font("Helvetica", size=9.5)
#         self.set_text_color(*COLOR_BODY)
#         self.multi_cell(0, 5.5, text.strip(), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

#     def draw_subsection(self, text: str):
#         """Render a subsection line (job title / company / date)."""
#         self.set_font("Helvetica", style="B", size=9.5)
#         self.set_text_color(*COLOR_PRIMARY)
#         self.multi_cell(0, 6, text.strip(), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

#     # ── Footer ─────────────────────────────────────────────────────────────────

#     def footer(self):
#         self.set_y(-12)
#         self.set_font("Helvetica", size=7)
#         self.set_text_color(*COLOR_LIGHT)
#         self.cell(0, 5, f"Page {self.page_no()}", align="C")

#     # ── Helper ─────────────────────────────────────────────────────────────────

#     def _draw_rule(self, color: Tuple, thickness: float = 0.3):
#         self.set_draw_color(*color)
#         self.set_line_width(thickness)
#         x1 = self.l_margin
#         x2 = self.w - self.r_margin
#         y  = self.get_y()
#         self.line(x1, y, x2, y)
#         self.ln(1)


# # ─── Public API ────────────────────────────────────────────────────────────────

# def generate_resume_pdf(resume_text: str) -> bytes:
#     """
#     Convert plain-text resume into a styled PDF.

#     Args:
#         resume_text: Full resume as plain text (with section headers + bullets)

#     Returns:
#         PDF file contents as raw bytes (ready for st.download_button)
#     """
#     lines = resume_text.splitlines()

#     # Auto-detect name and contact line for header
#     name    = _detect_name(lines)
#     contact = _detect_contact(lines, name)

#     pdf = ResumePDF()
#     pdf.draw_header(name, contact)

#     # Track which lines to skip (used as header)
#     skip_lines = set()
#     if name:
#         for i, line in enumerate(lines[:5]):
#             if line.strip() == name:
#                 skip_lines.add(i)
#                 break
#     # Skip contact lines already in header
#     if contact:
#         contact_raw = [p.strip() for p in contact.split("|  ")]
#         for i, line in enumerate(lines[:8]):
#             if line.strip() in contact_raw:
#                 skip_lines.add(i)

#     in_section = False

#     for i, line in enumerate(lines):
#         if i in skip_lines:
#             continue

#         stripped = line.strip()

#         if not stripped:
#             pdf.ln(1.5)
#             continue

#         if _is_section_header(stripped):
#             pdf.ln(2)
#             pdf.draw_section_header(stripped)
#             in_section = True
#             continue

#         if _is_bullet(stripped):
#             pdf.draw_bullet(_clean_bullet(stripped))
#             continue

#         # Detect sub-section lines: short, possibly bold-like (job title / dates)
#         # Heuristic: < 80 chars, title-case or has year, not a sentence
#         is_subsection = (
#             in_section
#             and len(stripped) < 90
#             and not stripped.endswith(".")
#             and (
#                 re.search(r"\b(20\d{2}|19\d{2})\b", stripped)   # contains a year
#                 or re.match(r"^[A-Z][^.]{0,60}$", stripped)      # short title-like
#             )
#         )

#         if is_subsection:
#             pdf.draw_subsection(stripped)
#         else:
#             pdf.draw_paragraph(stripped)

#     return bytes(pdf.output())









# utils/pdf_generator.py

from fpdf import FPDF


def generate_resume_pdf(text: str) -> bytes:
    """
    Stable PDF generator for resume text
    Fixes encoding issues and supports Streamlit download
    """

    # 🔧 Fix unsupported characters
    replacements = {
        "–": "-",
        "—": "-",
        "•": "-",
        "“": '"',
        "”": '"',
        "’": "'",
    }

    for k, v in replacements.items():
        text = text.replace(k, v)

    # 🔧 Force safe encoding
    text = text.encode("latin-1", "ignore").decode("latin-1")

    # 📄 Create PDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=10)

    pdf.set_font("Arial", size=10)

    # Write content
    for line in text.split("\n"):
        pdf.multi_cell(0, 6, line)

    # Return PDF as bytes
    return pdf.output(dest="S").encode("latin-1")