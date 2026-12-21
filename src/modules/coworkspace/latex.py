import re

# Split out fenced code blocks and inline code spans so code is never altered
_CODE_SPAN_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")

# Delimiter normalization: \[ ... \] and \( ... \) (including double-escaped variants)
_BRACKET_DISPLAY_RE = re.compile(r"\\{1,2}\[([\s\S]+?)\\{1,2}\]")
_PAREN_INLINE_RE = re.compile(r"\\{1,2}\(([^\n]+?)\\{1,2}\)")

# Canonical math blocks: $$ ... $$ (display) or $ ... $ (inline, non-currency)
_MATH_BLOCK_RE = re.compile(
    r"(\$\$[\s\S]+?\$\$|(?<!\\)\$(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)\$)"
)

# Over-escaped LaTeX command: \\sin, \\\\frac, \\text, etc. (never touches \\ followed by whitespace/newline)
_DOUBLE_ESCAPED_CMD_RE = re.compile(r"\\{2,}([A-Za-z]+)")
_DOUBLE_ESCAPED_SYMBOL_RE = re.compile(r"\\{2,}([,;:!{}|%#&])")

# Markdown-escaped characters that break LaTeX inside math mode
_MD_ESCAPED_IN_MATH_RE = re.compile(r"\\([_*^])")

_UNICODE_SYMBOLS: dict[str, str] = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "theta": "θ",
    "lambda": "λ",
    "mu": "μ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "phi": "φ",
    "omega": "ω",
    "Delta": "Δ",
    "Sigma": "Σ",
    "Omega": "Ω",
    "sum": "∑",
    "prod": "∏",
    "int": "∫",
    "infty": "∞",
    "times": "×",
    "cdot": "·",
    "pm": "±",
    "leq": "≤",
    "le": "≤",
    "geq": "≥",
    "ge": "≥",
    "neq": "≠",
    "ne": "≠",
    "approx": "≈",
    "equiv": "≡",
    "rightarrow": "→",
    "to": "→",
    "leftarrow": "←",
    "Rightarrow": "⇒",
    "in": "∈",
    "notin": "∉",
    "subset": "⊂",
    "subseteq": "⊆",
    "forall": "∀",
    "exists": "∃",
    "partial": "∂",
    "nabla": "∇",
}


def _clean_math_body(body: str) -> str:
    """Deterministically un-corrupt double-escaped commands and Markdown escapes inside math."""
    cleaned = body
    # Collapse \\cmd, \\\\cmd -> \cmd (preserves \\ followed by whitespace/newline for matrix rows)
    cleaned = _DOUBLE_ESCAPED_CMD_RE.sub(r"\\\1", cleaned)
    cleaned = _DOUBLE_ESCAPED_SYMBOL_RE.sub(r"\\\1", cleaned)
    # Unescape Markdown-escaped _, *, ^ inside math (e.g. PE\_{(pos,2i)} -> PE_{(pos,2i)})
    cleaned = _MD_ESCAPED_IN_MATH_RE.sub(r"\1", cleaned)
    return cleaned


def _normalize_non_code_segment(segment: str) -> str:
    # Normalize \[...\] -> $$...$$ and \(...\) -> $...$
    text = _BRACKET_DISPLAY_RE.sub(
        lambda m: f"$${_clean_math_body(m.group(1).strip())}$$",
        segment,
    )
    text = _PAREN_INLINE_RE.sub(
        lambda m: f"${_clean_math_body(m.group(1).strip())}$",
        text,
    )

    def _fix_span(match: re.Match[str]) -> str:
        raw = match.group(0)
        if raw.startswith("$$") and raw.endswith("$$"):
            inner = raw[2:-2]
            return f"$${_clean_math_body(inner)}$$"
        inner = raw[1:-1]
        return f"${_clean_math_body(inner)}$"

    return _MATH_BLOCK_RE.sub(_fix_span, text)


def normalize_latex_markdown(markdown_text: str) -> str:
    """Deterministically repair corrupted/double-escaped LaTeX math in Markdown without touching code blocks."""
    if not markdown_text or ("$" not in markdown_text and "\\" not in markdown_text):
        return markdown_text

    parts = _CODE_SPAN_RE.split(markdown_text)
    for idx in range(0, len(parts), 2):
        parts[idx] = _normalize_non_code_segment(parts[idx])
    return "".join(parts)


def _extract_braced(s: str, start: int) -> tuple[str, int] | None:
    """Extract `{...}` balanced group starting at `start`; returns `(inner, next_idx)`."""
    if start >= len(s) or s[start] != "{":
        return None
    depth = 0
    for i in range(start, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start + 1 : i], i + 1
    return None


def _replace_frac_and_sqrt(expr: str) -> str:
    """Iteratively replace nested `\\frac{a}{b}` -> `(a) / (b)` and `\\sqrt{x}` -> `√(x)`."""
    out = expr
    for _ in range(8):
        pos = out.find(r"\frac{")
        if pos == -1:
            break
        num = _extract_braced(out, pos + 5)
        if num is None:
            break
        num_text, after_num = num
        den = _extract_braced(out, after_num)
        if den is None:
            break
        den_text, after_den = den
        out = f"{out[:pos]}({num_text}) / ({den_text}){out[after_den:]}"

    for _ in range(8):
        pos = out.find(r"\sqrt{")
        if pos == -1:
            break
        inner = _extract_braced(out, pos + 5)
        if inner is None:
            break
        inner_text, after = inner
        out = f"{out[:pos]}√({inner_text}){out[after:]}"

    return out


def _math_expr_to_plain_unicode(expr: str) -> str:
    s = _clean_math_body(expr.strip())
    s = _replace_frac_and_sqrt(s)
    # Strip sizing / formatting wrappers
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\s*", "", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^}]*)\}", r"\1", s)
    # Replace known Greek & math symbols
    s = re.sub(
        r"\\([A-Za-z]+)",
        lambda m: _UNICODE_SYMBOLS.get(m.group(1), m.group(1)),
        s,
    )
    # Clean spacing commands & braces around subscripts/superscripts
    s = re.sub(r"\\[,;:!\s]", " ", s)
    s = re.sub(r"_\{([^}]+)\}", r"_(\1)", s)
    s = re.sub(r"\^\{([^}]+)\}", r"^(\1)", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def latex_math_to_readable(markdown_text: str) -> str:
    """Convert normalized LaTeX math blocks into readable Unicode formulas for .docx / .pdf export."""
    normalized = normalize_latex_markdown(markdown_text)
    parts = _CODE_SPAN_RE.split(normalized)

    def _render_span(match: re.Match[str]) -> str:
        raw = match.group(0)
        if raw.startswith("$$") and raw.endswith("$$"):
            return _math_expr_to_plain_unicode(raw[2:-2])
        return _math_expr_to_plain_unicode(raw[1:-1])

    for idx in range(0, len(parts), 2):
        parts[idx] = _MATH_BLOCK_RE.sub(_render_span, parts[idx])
    return "".join(parts)


__all__ = [
    "latex_math_to_readable",
    "normalize_latex_markdown",
]
