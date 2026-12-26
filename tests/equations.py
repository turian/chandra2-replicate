"""Compare OCR'd equations with the authors' LaTeX, ignoring differences that print the same."""

import html
import re

INVISIBLE = (
    r"\\(left|right|bigg?|Bigg?|displaystyle|textstyle|limits|nonumber|quad|qquad|,|;|!|:"
    r"|operatorname\*?|mathrm|mathbf|boldsymbol|bm|text|textbf|mathit|rm|bf|mathop"
    r"|hspace\{[^}]*\})(?![a-zA-Z])"
)
SAME = [
    (r"\\lVert|\\rVert|\\\|", "||"),
    (r"\\lvert|\\rvert|\\vert|\\mid", "|"),
    (r"\\lbrace|\\\{", "<"),
    (r"\\rbrace|\\\}", ">"),
    (r"\\ldots|\\cdots|\\dots", "…"),
    (r"\\leq", r"\\le"),
    (r"\\geq", r"\\ge"),
    (r"\\stackrel|\\overset", r"\\stackrel"),
    (r"\\star|\\ast", "*"),
    (r"\\prime|'", "'"),
    (r"\\dfrac|\\tfrac", r"\\frac"),
    (r"\\begin\{(aligned|array|align)\}(\{[^}]*\})?|\\end\{(aligned|array|align)\}", ""),
    (r"\\\\\[[^\]]*\]", r"\\\\"),
]
MATH = (r"\$\$(.+?)\$\$", r"(?<![\$\\])\$([^\$\n]+?)\$(?!\$)")


def normalize(tex: str) -> str:
    tex = html.unescape(tex)
    tex = re.sub(r"\\(label|tag|eqno)\*?\s*\{[^}]*\}", "", tex)
    tex = re.sub(r"\\eqno\s*\(\d+\)|\\tag\s*\d+", "", tex)
    for pattern, replacement in SAME:
        tex = re.sub(pattern, replacement, tex)
    for _ in range(2):
        tex = re.sub(INVISIBLE, "", tex)
    tex = re.sub(r"\\(mathcal|mathbb|cal)", "", tex)
    tex = re.sub(r"[\s{}&~]", "", tex).replace("\\\\", "")
    tex = re.sub(r"\(\d+\)$", "", tex.rstrip(".,;")).rstrip(".,;").replace("^'", "'")
    tex = re.sub(r"(_[A-Za-z](?:,[a-z])?)'", r"'\1", tex)
    return re.sub(r"_(\w)\^(direct|diffuse)", r"^\2_\1", tex)


def display_equations(source: str) -> list[str]:
    source = re.sub(r"(?<!\\)%.*", "", source)
    blocks = r"\\begin\{(equation|align|gather)\*?\}(.*?)\\end\{\1\*?\}"
    return [m[2] for m in re.finditer(blocks, source, re.S)]


def mismatches(source: str, markdown: str) -> list[int]:
    """Positions of the source's display equations that aren't in the Markdown exactly."""
    found = {normalize(m) for pattern in MATH for m in re.findall(pattern, markdown, re.S)}
    return [i for i, eq in enumerate(display_equations(source)) if normalize(eq) not in found]
