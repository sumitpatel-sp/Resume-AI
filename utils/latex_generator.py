# utils/latex_generator.py

def generate_latex_resume(text: str) -> str:
    """
    Convert resume text into LaTeX format (Jake-style simple)
    """

    # Escape LaTeX special characters
    replacements = {
        "&": "\\&",
        "%": "\\%",
        "$": "\\$",
        "#": "\\#",
        "_": "\\_",
        "{": "\\{",
        "}": "\\}",
    }

    for k, v in replacements.items():
        text = text.replace(k, v)

    # Format sections
    formatted = ""
    for line in text.split("\n"):
        line = line.strip()

        if not line:
            formatted += "\n"
            continue

        # Detect section headings
        if line.isupper():
            formatted += f"\\section*{{{line}}}\n"
        else:
            formatted += line + "\n"

    # Final LaTeX template
    latex_code = f"""
\\documentclass[a4paper,10pt]{{article}}

\\usepackage[margin=0.75in]{{geometry}}
\\usepackage{{enumitem}}
\\usepackage{{titlesec}}
\\usepackage{{hyperref}}

\\titleformat{{\\section}}{{\\large\\bfseries}}{{}}{{0em}}{{}}[\\titlerule]
\\setlist[itemize]{{noitemsep, topsep=0pt}}

\\pagestyle{{empty}}

\\begin{{document}}

\\begin{{center}}
{{\\LARGE \\textbf{{Optimized Resume}}}}
\\end{{center}}

\\vspace{{0.3cm}}

{formatted}

\\end{{document}}
"""

    return latex_code