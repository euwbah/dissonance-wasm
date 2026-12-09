#!/usr/bin/env python3
"""Convert the GFM-flavoured Markdown used by article.typ into real Typst.

The input document is mostly GitHub Flavored Markdown, except that every
mathematical expression is already written in Typst syntax ($...$ / $$...$$).
This script is deliberately deterministic and line/regex based; it does not
evaluate or normalise the maths at all.

Usage:
    python md2typ.py article.typ
    python md2typ.py article.typ -o article_converted.typ
    python md2typ.py article.typ --target pdf   # iframe/remote-image fallback

The default target is HTML (Typst's experimental HTML export).  In that mode
remote images become <img> tags via html.img and <iframe> elements become real
<iframe> tags via html.iframe (the typed HTML API in Typst 0.15.1).  Use
--target pdf for a PDF-safe fallback where those elements become ordinary links.

Supported conversions
---------------------
* ATX headings (# .. ######) -> Typst headings (= .. ======), with a
  GitHub-style label generated for each heading.
* Images -> #figure(image(...)) for local files.  Remote images (e.g.
  shields.io badges) -> html.img(...) for HTML export, or a link for PDF export.
* Links -> #link(...)[...].  Anchor links (#some-slug) are linked to the labels
  generated for headings.
* Inline <iframe> elements -> html.iframe(...) for HTML export, or a styled
  link block for PDF export.
* Ordered / unordered / nested Markdown lists -> Typst lists.
* GFM tables -> #table(...).
* Blockquotes and GitHub alert blocks ([!NOTE], [!IMPORTANT], ...) -> Typst
  quote / coloured blocks.
* Fenced code blocks, inline code, inline maths and display maths are copied
  through verbatim (code fences are already valid Typst raw blocks).
* Bold / italic / inline-code / HTML entities / horizontal rules.
* A leading Typst preamble (e.g. #import / #show ...) is preserved verbatim.
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
FENCE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")
LIST_RE = re.compile(r"^([ \t]*)([-*+]|\d+[.)])[ \t]+(.*)$")
TABLE_SEP_RE = re.compile(
    r"^[ \t]*\|?[ \t]*:?-{1,}:?[ \t]*(\|[ \t]*:?-{1,}:?[ \t]*)+\|?[ \t]*$"
)
HR_RE = re.compile(r"^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$")
IFRAME_RE = re.compile(r"<iframe\b[^>]*>.*?</iframe\s*>", re.IGNORECASE | re.DOTALL)
AUTOLINK_RE = re.compile(r"<((?:https?|mailto):[^>\s]+)>", re.IGNORECASE)
TYPST_DIRECTIVE_RE = re.compile(r"^#(?:import|show|set|let|include|use)\b")
URL_TITLE_RE = re.compile(r"^(\S+)[ \t]+[\"'](.*)[\"']$")

ENTITY_MAP = {
    "&mdash;": "---",
    "&ndash;": "--",
    "&hellip;": "...",
    "&nbsp;": "~",
    "&amp;": "&",
    "&lt;": "<",
    "&gt;": ">",
    "&quot;": '"',
    "&apos;": "'",
}

CALLOUTS = {
    "NOTE": ("Note", 'rgb("#eaf2ff")'),
    "TIP": ("Tip", 'rgb("#e8f7ee")'),
    "IMPORTANT": ("Important", 'rgb("#f3e8ff")'),
    "WARNING": ("Warning", 'rgb("#fff4e5")'),
    "CAUTION": ("Caution", 'rgb("#ffeaea")'),
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def typst_string(value: str) -> str:
    """Escape a string so it can be embedded in a Typst "string"."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def escape_text_char(ch: str) -> str:
    """Escape a single character that has special meaning in Typst markup."""
    if ch in "\\#$[]*_<>@~":
        return "\\" + ch
    return ch


def is_remote(url: str) -> bool:
    return bool(re.match(r"^(?:https?:)?//", url, re.IGNORECASE))


def strip_inline_markup(text: str) -> str:
    """Return the plain text of a heading, for GitHub-style slug generation."""
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\$([^$]*)\$", r"\1", text)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"_(.*?)_", r"\1", text)
    return html.unescape(text)


def github_slug(text: str) -> str:
    """Approximate GitHub's heading id algorithm."""
    slug = strip_inline_markup(text).strip().lower()
    slug = re.sub(r"[^\w\s-]", "", slug, flags=re.UNICODE)
    slug = re.sub(r"\s", "-", slug)
    slug = slug.strip("-")
    return slug or "section"


def split_table_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    # Handle escaped pipes conservatively.
    parts = re.split(r"(?<!\\)\|", line)
    return [p.strip().replace("\\|", "|") for p in parts]


def parse_link_at(text: str, start: int) -> tuple[str, str, int] | None:
    """Parse [text](url) starting at text[start] == '['.

    Returns (link_text, url, index_after_closing_paren) or None.
    """
    if start >= len(text) or text[start] != "[":
        return None

    depth = 0
    i = start
    while i < len(text):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                break
        i += 1
    if i >= len(text) or i + 1 >= len(text) or text[i + 1] != "(":
        return None

    link_text = text[start + 1 : i]
    j = i + 2
    depth = 1
    in_angle = False
    while j < len(text):
        ch = text[j]
        if ch == "<" and depth == 1 and not in_angle:
            in_angle = True
        elif ch == ">" and in_angle:
            in_angle = False
        elif ch == "(" and not in_angle:
            depth += 1
        elif ch == ")" and not in_angle:
            depth -= 1
            if depth == 0:
                break
        j += 1
    if j >= len(text):
        return None

    url = text[i + 2 : j].strip()
    if url.startswith("<") and url.endswith(">"):
        url = url[1:-1]
    else:
        m = URL_TITLE_RE.match(url)
        if m:
            url = m.group(1)
    return link_text, url, j + 1


# ---------------------------------------------------------------------------
# Inline converter
# ---------------------------------------------------------------------------


def parse_iframe_attrs(tag: str) -> list[tuple[str, str]]:
    """Return (name, value) pairs from the opening <iframe ...> tag."""
    opening = re.match(r"<iframe\b[^>]*>", tag, re.IGNORECASE | re.DOTALL)
    if not opening:
        return []
    inner = opening.group(0)[len("<iframe") : -1]

    attrs: list[tuple[str, str]] = []
    for m in re.finditer(
        r"""([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?""",
        inner,
    ):
        name = m.group(1)
        value = m.group(2)
        if value is None:
            value = m.group(3)
        if value is None:
            value = m.group(4)
        if value is None:
            value = ""  # boolean attribute
        attrs.append((name, value))
    return attrs


class InlineConverter:
    def __init__(
        self, heading_labels: dict[str, str], target: str = "html"
    ) -> None:
        self.heading_labels = heading_labels
        self.target = target

    # -- images ---------------------------------------------------------
    def image_expr(self, alt: str, url: str, *, inside_link: bool = False) -> str:
        alt_typst = self.convert(alt).strip()
        if is_remote(url):
            if self.target == "html":
                # HTML export can keep remotely hosted images as <img> tags.
                attrs = [f'src: "{typst_string(url)}"']
                if alt:
                    attrs.append(f'alt: "{typst_string(alt)}"')
                img = f'html.img({", ".join(attrs)})'
                if inside_link:
                    return f"#{img}"
                if alt_typst:
                    return f"#figure({img}, caption: [{alt_typst}])"
                return f"#{img}"
            # PDF export cannot fetch remote images, so turn it into a link.
            label = alt_typst or self.convert(url)
            return f'#link("{typst_string(url)}")[{label}]'

        if inside_link:
            return f'#image("{typst_string(url)}", width: 100%)'

        caption = f", caption: [{alt_typst}]" if alt_typst else ""
        return f'#figure(image("{typst_string(url)}", width: 100%){caption})'

    # -- iframe ---------------------------------------------------------
    def iframe_expr(self, tag: str) -> str:
        attrs = parse_iframe_attrs(tag)

        if self.target == "html":
            # Typst 0.15.1 has typed HTML functions, e.g. html.iframe(...).
            by_name = {name.lower(): value for name, value in attrs}
            args: list[str] = []

            for param in (
                "src",
                "allow",
                "title",
                "referrerpolicy",
                "loading",
                "name",
                "sandbox",
                "srcdoc",
            ):
                if param in by_name:
                    args.append(f'{param}: "{typst_string(by_name[param])}"')

            for param in ("width", "height"):
                value = by_name.get(param)
                if value is not None:
                    if re.fullmatch(r"\d+", value):
                        args.append(f"{param}: {value}")
                    else:
                        args.append(f'{param}: "{typst_string(value)}"')

            if "allowfullscreen" in by_name:
                args.append("allowfullscreen: true")

            # frameborder is obsolete in HTML5 and has no typed parameter;
            # preserve its visual intent instead.
            if by_name.get("frameborder", "").strip() == "0":
                args.append('style: "border: 0"')

            return f'#html.iframe({", ".join(args)})'

        # PDF fallback: Typst has no iframe layout, so show a link.
        by_name = {name.lower(): value for name, value in attrs}
        src = by_name.get("src", "")
        title = by_name.get("title", "").strip()

        # Turn YouTube embed URLs back into normal watch URLs.
        yt = re.match(
            r"https?://(?:www\.)?(?:youtube\.com|youtube-nocookie\.com)/embed/([^?]+)",
            src,
            re.IGNORECASE,
        )
        if yt:
            src = "https://www.youtube.com/watch?v=" + yt.group(1)

        label = title or "Embedded media"
        return (
            "#block(fill: luma(242), inset: 10pt, radius: 4pt, width: 100%)["
            f'#link("{typst_string(src)}")[*▶ {self.convert(label)}*]'
            "]"
        )

    # -- main inline scanner -------------------------------------------
    def convert(self, text: str) -> str:
        out: list[str] = []
        i = 0
        n = len(text)

        while i < n:
            ch = text[i]

            # Inline code -------------------------------------------------
            if ch == "`":
                run_len = 1
                while i + run_len < n and text[i + run_len] == "`":
                    run_len += 1
                marker = "`" * run_len
                end = text.find(marker, i + run_len)
                if end != -1:
                    # Inline code is already valid Typst raw markup.
                    out.append(text[i : end + run_len])
                    i = end + run_len
                    continue
                out.append("\\`")
                i += 1
                continue

            # Maths -------------------------------------------------------
            if ch == "$":
                if text.startswith("$$", i):
                    end = text.find("$$", i + 2)
                    if end != -1:
                        body = text[i + 2 : end].strip()
                        out.append(f"$ {body} $")
                        i = end + 2
                        continue
                # Find the next unescaped single dollar.
                j = i + 1
                while j < n:
                    if text[j] == "$" and text[j - 1] != "\\":
                        break
                    j += 1
                if j < n:
                    out.append(text[i : j + 1])
                    i = j + 1
                    continue
                out.append("\\$")
                i += 1
                continue

            # Images ------------------------------------------------------
            if ch == "!" and i + 1 < n and text[i + 1] == "[":
                parsed = parse_link_at(text, i + 1)
                if parsed:
                    alt, url, after = parsed
                    out.append(self.image_expr(alt, url))
                    i = after
                    continue

            # Links -------------------------------------------------------
            if ch == "[":
                parsed = parse_link_at(text, i)
                if parsed:
                    link_text, url, after = parsed
                    # A link whose whole text is an image is a badge/button.
                    if link_text.startswith("!["):
                        inner = parse_link_at(link_text, 1)
                        if inner and inner[2] == len(link_text):
                            alt, img_url, _ = inner
                            if is_remote(img_url) and self.target != "html":
                                label = self.convert(alt).strip() or "Badge"
                                out.append(
                                    f'#link("{typst_string(url)}")[{label}]'
                                )
                            else:
                                out.append(
                                    f'#link("{typst_string(url)}")['
                                    + self.image_expr(alt, img_url, inside_link=True)
                                    + "]"
                                )
                            i = after
                            continue

                    if url.startswith("#"):
                        slug = url[1:]
                        if slug in self.heading_labels:
                            out.append(
                                f"#link(<{typst_string(self.heading_labels[slug])}>)"
                                f"[{self.convert(link_text)}]"
                            )
                        else:
                            # Keep the destination even if we could not find a
                            # matching heading; it is still better than losing
                            # the link entirely.
                            out.append(
                                f'#link("{typst_string(url)}")'
                                f"[{self.convert(link_text)}]"
                            )
                    else:
                        out.append(
                            f'#link("{typst_string(url)}")'
                            f"[{self.convert(link_text)}]"
                        )
                    i = after
                    continue

            # Autolinks / iframes / stray HTML ---------------------------
            if ch == "<":
                remaining = text[i:]
                iframe = IFRAME_RE.match(remaining)
                if iframe:
                    out.append(self.iframe_expr(iframe.group(0)))
                    i += iframe.end()
                    continue

                auto = AUTOLINK_RE.match(remaining)
                if auto:
                    url = auto.group(1)
                    out.append(
                        f'#link("{typst_string(url)}")[{self.convert(url)}]'
                    )
                    i += auto.end()
                    continue

                tag = re.match(r"</?[A-Za-z][^>]*>", remaining)
                if tag:
                    # Unknown inline HTML has no direct Typst equivalent.
                    i += tag.end()
                    continue

                out.append("\\<")
                i += 1
                continue

            # Strong emphasis --------------------------------------------
            if text.startswith("**", i) or text.startswith("__", i):
                marker = text[i : i + 2]
                end = text.find(marker, i + 2)
                if end != -1:
                    inner = self.convert(text[i + 2 : end])
                    out.append(f"*{inner}*")
                    i = end + 2
                    continue

            # Italic emphasis --------------------------------------------
            if ch == "*":
                if text.startswith("**", i):
                    out.append("\\*")
                    i += 2
                    continue
                end = text.find("*", i + 1)
                if end != -1:
                    inner = self.convert(text[i + 1 : end])
                    out.append(f"_{inner}_")
                    i = end + 1
                    continue
                out.append("\\*")
                i += 1
                continue

            if ch == "_":
                # Markdown does not treat intraword underscores as emphasis
                # (e.g. dyad_lookup.rs), so neither do we.
                prev_is_word = i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_")
                next_is_word = i + 1 < n and (text[i + 1].isalnum() or text[i + 1] == "_")
                if not prev_is_word and not next_is_word:
                    out.append("\\_")
                    i += 1
                    continue
                if not prev_is_word:
                    end = i + 1
                    while end < n:
                        if text[end] == "_":
                            after = text[end + 1] if end + 1 < n else ""
                            if not after or not (after.isalnum() or after == "_"):
                                break
                        end += 1
                    if end < n:
                        inner = self.convert(text[i + 1 : end])
                        out.append(f"_{inner}_")
                        i = end + 1
                        continue
                out.append("\\_")
                i += 1
                continue

            # HTML entities ----------------------------------------------
            if ch == "&":
                entity = re.match(r"&(?:[A-Za-z][A-Za-z0-9]+|#[0-9]+|#x[0-9A-Fa-f]+);", text[i:])
                if entity:
                    raw = entity.group(0)
                    replacement = ENTITY_MAP.get(raw)
                    if replacement is None:
                        replacement = html.unescape(raw)
                    # Escape the replacement because it is inserted as text.
                    out.append("".join(escape_text_char(c) for c in replacement))
                    i += entity.end()
                    continue

            # Markdown backslash escapes ---------------------------------
            if ch == "\\" and i + 1 < n:
                out.append(escape_text_char(text[i + 1]))
                i += 2
                continue

            # Plain text --------------------------------------------------
            out.append(escape_text_char(ch))
            i += 1

        return "".join(out)


# ---------------------------------------------------------------------------
# Block converter
# ---------------------------------------------------------------------------


class MarkdownToTypst:
    def __init__(self, text: str, target: str = "html") -> None:
        self.lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        self.out: list[str] = []
        self.heading_labels: dict[str, str] = {}
        self.heading_label_by_raw: dict[str, str] = {}
        self.list_stack: list[int] = []
        self.target = target
        self.inline = InlineConverter(self.heading_labels, target=target)
        self._collect_headings()

    # -- heading collection ---------------------------------------------
    def _collect_headings(self) -> None:
        used: dict[str, int] = {}
        in_fence = False
        fence_marker = ""
        in_math = False

        for line in self.lines:
            stripped = line.strip()

            if in_fence:
                if stripped.startswith(fence_marker):
                    in_fence = False
                continue
            fm = FENCE_RE.match(line)
            if fm:
                in_fence = True
                fence_marker = fm.group(2)
                continue

            if stripped == "$$":
                in_math = not in_math
                continue
            if in_math:
                continue

            hm = HEADING_RE.match(line)
            if not hm:
                continue
            raw = hm.group(2).strip()
            slug = github_slug(raw)
            count = used.get(slug, 0)
            used[slug] = count + 1
            label = slug if count == 0 else f"{slug}-{count}"
            self.heading_labels[slug] = label
            self.heading_label_by_raw[raw] = label
            # Also allow an existing `-1`-style anchor to resolve.
            if count:
                self.heading_labels[f"{slug}-{count}"] = label

    # -- preamble --------------------------------------------------------
    def split_preamble(self) -> list[str]:
        """Return a leading Typst header that should not be Markdown-converted."""
        if not self.lines or not TYPST_DIRECTIVE_RE.match(self.lines[0]):
            return []
        i = 0
        end = 0
        while i < len(self.lines):
            line = self.lines[i]
            if line.strip() == "":
                j = i + 1
                while j < len(self.lines) and self.lines[j].strip() == "":
                    j += 1
                if j < len(self.lines):
                    nxt = self.lines[j]
                    if TYPST_DIRECTIVE_RE.match(nxt) or nxt[:1] in (" ", "\t", ")", ","):
                        end = i
                        i += 1
                        continue
                end = i
                break
            if (
                TYPST_DIRECTIVE_RE.match(line)
                or line[:1] in (" ", "\t", ")", ",")
                or line.strip() in (")",)
            ):
                end = i
                i += 1
                continue
            break
        return self.lines[: end + 1]

    # -- block helpers ---------------------------------------------------
    def _line_indent(self, line: str) -> int:
        expanded = line.expandtabs(4)
        return len(expanded) - len(expanded.lstrip(" "))

    def _maybe_end_list(self, indent: int) -> None:
        if self.list_stack and indent <= self.list_stack[0]:
            self.list_stack.clear()

    def _list_prefix(self, indent: int) -> str:
        if not self.list_stack:
            return ""
        while len(self.list_stack) > 1 and indent < self.list_stack[-1]:
            self.list_stack.pop()
        level = len(self.list_stack) - 1
        return "  " * (level + 1)

    # -- code / math blocks ---------------------------------------------
    def _read_fence(self, i: int) -> tuple[list[str], int]:
        m = FENCE_RE.match(self.lines[i])
        assert m
        marker = m.group(2)
        collected = [self.lines[i]]
        j = i + 1
        while j < len(self.lines):
            collected.append(self.lines[j])
            if self.lines[j].strip().startswith(marker):
                j += 1
                break
            j += 1
        return collected, j

    def _read_math(self, i: int) -> tuple[list[str], int]:
        collected: list[str] = []
        j = i + 1
        while j < len(self.lines) and self.lines[j].strip() != "$$":
            collected.append(self.lines[j])
            j += 1
        return collected, (j + 1 if j < len(self.lines) else j)

    # -- block elements --------------------------------------------------
    def _convert_table(self, i: int) -> tuple[list[str], int]:
        header = split_table_row(self.lines[i])
        sep = split_table_row(self.lines[i + 1])
        ncols = len(header)

        aligns: list[str] = []
        for cell in sep[:ncols]:
            cell = cell.strip()
            if cell.startswith(":") and cell.endswith(":"):
                aligns.append("center")
            elif cell.endswith(":"):
                aligns.append("right")
            else:
                aligns.append("left")
        while len(aligns) < ncols:
            aligns.append("left")

        rows: list[list[str]] = []
        j = i + 2
        while j < len(self.lines):
            line = self.lines[j]
            if not line.strip() or "|" not in line:
                break
            rows.append(split_table_row(line))
            j += 1

        def cells_to_typst(cells: list[str], *, header: bool = False) -> str:
            padded = cells + [""] * (ncols - len(cells))
            rendered = []
            for cell in padded[:ncols]:
                value = self.inline.convert(cell)
                rendered.append(f"[*{value}*]" if header and value else f"[{value}]")
            return ", ".join(rendered)

        indent = self._line_indent(self.lines[i])
        prefix = self._list_prefix(indent)

        block = [prefix + "#table("]
        block.append(prefix + f"  columns: {ncols},")
        block.append(prefix + "  stroke: 0.5pt,")
        block.append(prefix + f"  align: ({', '.join(aligns)}),")
        block.append(
            prefix
            + "  table.header("
            + cells_to_typst(header, header=True)
            + "),"
        )
        for row in rows:
            block.append(prefix + "  " + cells_to_typst(row) + ",")
        block.append(prefix + ")")
        return block, j

    def _convert_quote(self, i: int) -> tuple[list[str], int]:
        raw_lines: list[str] = []
        j = i
        while j < len(self.lines):
            m = re.match(r"^[ \t]*>[ \t]?(.*)$", self.lines[j])
            if not m:
                break
            raw_lines.append(m.group(1))
            j += 1

        # Detect GitHub alert syntax on the first non-empty line.
        callout_type = None
        callout_label = None
        callout_color = None
        first_content = 0
        while first_content < len(raw_lines) and not raw_lines[first_content].strip():
            first_content += 1
        if first_content < len(raw_lines):
            alert = re.match(
                r"^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\][ \t]*(.*)$",
                raw_lines[first_content],
                re.IGNORECASE,
            )
            if alert:
                kind = alert.group(1).upper()
                callout_label, callout_color = CALLOUTS[kind]
                callout_type = kind
                rest = alert.group(2)
                raw_lines[first_content] = rest
                if not rest.strip():
                    raw_lines[first_content] = ""

        content: list[str] = []
        for line in raw_lines:
            if not line.strip():
                content.append("")
            else:
                content.append(self.inline.convert(line.strip()))

        # Trim leading/trailing blank content lines.
        while content and not content[0]:
            content.pop(0)
        while content and not content[-1]:
            content.pop()

        indent = self._line_indent(self.lines[i])
        prefix = self._list_prefix(indent)

        if callout_type is None:
            block = [prefix + "#quote(block: true)["]
            block.extend(prefix + "  " + line if line else "" for line in content)
            block.append(prefix + "]")
        else:
            block = [
                prefix + "#block(",
                prefix + f'  fill: {callout_color},',
                prefix + "  inset: 10pt,",
                prefix + "  radius: 4pt,",
                prefix + "  width: 100%,",
                prefix + ")[",
            ]
            if content:
                first = f"*{callout_label}:*"
                if content[0]:
                    first += " " + content[0]
                block.append(prefix + "  " + first)
                for line in content[1:]:
                    block.append(prefix + "  " + line if line else "")
            else:
                block.append(prefix + f"  *{callout_label}:*")
            block.append(prefix + "]")
        return block, j

    # -- main conversion ------------------------------------------------
    def convert(self) -> str:
        preamble = self.split_preamble()
        start = len(preamble)

        self.out.extend(preamble)

        i = start
        n = len(self.lines)
        while i < n:
            line = self.lines[i]
            stripped = line.strip()

            # Blank line --------------------------------------------------
            if not stripped:
                self.out.append("")
                i += 1
                continue

            indent = self._line_indent(line)

            # Fenced code -------------------------------------------------
            if FENCE_RE.match(line):
                self._maybe_end_list(indent)
                block, i = self._read_fence(i)
                prefix = self._list_prefix(indent)
                self.out.extend(prefix + b for b in block)
                continue

            # Display maths ----------------------------------------------
            if stripped == "$$":
                self._maybe_end_list(indent)
                content, i = self._read_math(i)
                prefix = self._list_prefix(indent)
                self.out.append(prefix + "$")
                for math_line in content:
                    self.out.append(prefix + "  " + math_line.strip())
                self.out.append(prefix + "$")
                continue

            # Horizontal rule --------------------------------------------
            if HR_RE.match(line):
                self._maybe_end_list(indent)
                prefix = self._list_prefix(indent)
                self.out.append(prefix + "#horizontalrule")
                i += 1
                continue

            # Tables ------------------------------------------------------
            if (
                "|" in line
                and i + 1 < n
                and TABLE_SEP_RE.match(self.lines[i + 1])
            ):
                self._maybe_end_list(indent)
                block, i = self._convert_table(i)
                self.out.extend(block)
                continue

            # Blockquote / alert ------------------------------------------
            if re.match(r"^[ \t]*>", line):
                self._maybe_end_list(indent)
                block, i = self._convert_quote(i)
                self.out.extend(block)
                continue

            # Headings ----------------------------------------------------
            hm = HEADING_RE.match(line)
            if hm:
                self._maybe_end_list(indent)
                level = len(hm.group(1))
                raw = hm.group(2).strip()
                label = self.heading_label_by_raw.get(raw) or github_slug(raw)
                converted = self.inline.convert(raw)
                self.out.append("=" * level + " " + converted + f" <{label}>")
                i += 1
                continue

            # Lists -------------------------------------------------------
            lm = LIST_RE.match(line)
            if lm:
                original_indent = len(lm.group(1).expandtabs(4))
                if not self.list_stack or original_indent > self.list_stack[-1]:
                    self.list_stack.append(original_indent)
                else:
                    while self.list_stack and original_indent < self.list_stack[-1]:
                        self.list_stack.pop()
                    if not self.list_stack or original_indent > self.list_stack[-1]:
                        self.list_stack.append(original_indent)
                level = len(self.list_stack) - 1
                marker = "-" if lm.group(2) in "-*+" else "+"
                content = self.inline.convert(lm.group(3).strip())
                self.out.append("  " * level + marker + " " + content)
                i += 1
                continue

            # Ordinary paragraph / list continuation ---------------------
            self._maybe_end_list(indent)
            prefix = self._list_prefix(indent)
            self.out.append(prefix + self.inline.convert(stripped))
            i += 1

        # Remove a possible final empty line caused by split("\n").
        result = "\n".join(self.out)
        if not result.endswith("\n"):
            result += "\n"
        return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert the GFM+Typst-math paper into a real Typst document."
    )
    parser.add_argument("input", type=Path, help="input Markdown/Typst-math file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output .typ file (default: <input>_converted.typ)",
    )
    parser.add_argument(
        "--target",
        choices=("html", "pdf"),
        default="html",
        help=(
            "output target: html (default) keeps remote images and iframes via "
            "html.elem; pdf turns them into links because PDF cannot embed them"
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="report leftover Markdown constructs outside code/math blocks",
    )
    args = parser.parse_args(argv)

    src = args.input
    if not src.exists():
        parser.error(f"input file not found: {src}")

    text = src.read_text(encoding="utf-8", errors="surrogateescape")
    converter = MarkdownToTypst(text, target=args.target)
    result = converter.convert()

    out = args.output
    if out is None:
        out = src.with_name(src.stem + "_converted.typ")
    out.write_text(result, encoding="utf-8", errors="surrogateescape", newline="\n")

    print(f"wrote {out} ({len(result)} chars)")

    if args.check:
        problems = check_leftovers(result)
        if problems:
            print("\nPossible leftovers (review manually):", file=sys.stderr)
            for kind, lineno, line in problems:
                print(f"  {kind}: line {lineno}: {line}", file=sys.stderr)
        else:
            print("check: no obvious leftover Markdown constructs")

    return 0


def check_leftovers(text: str) -> list[tuple[str, int, str]]:
    """Cheap sanity check on the generated document."""
    problems: list[tuple[str, int, str]] = []
    in_fence = False
    fence_marker = ""
    in_math = False

    for lineno, line in enumerate(text.split("\n"), 1):
        stripped = line.strip()
        if in_fence:
            if stripped.startswith(fence_marker):
                in_fence = False
            continue
        fm = FENCE_RE.match(line)
        if fm:
            in_fence = True
            fence_marker = fm.group(2)
            continue
        if stripped == "$":
            in_math = not in_math
            continue
        if in_math:
            continue

        # Remove inline code and inline maths before checking.
        scrubbed = re.sub(r"`[^`]*`", "", line)
        scrubbed = re.sub(r"\$[^$]*\$", "", scrubbed)

        if re.match(r"^#{1,6}[ \t]+\S", scrubbed):
            problems.append(("markdown heading", lineno, line))
        elif re.search(r"!\[[^\]]*\]\([^)]*\)", scrubbed):
            problems.append(("markdown image", lineno, line))
        elif re.search(r"(?<!!)\[[^\]]+\]\([^)]*\)", scrubbed):
            problems.append(("markdown link", lineno, line))
        elif "<iframe" in scrubbed.lower():
            problems.append(("iframe", lineno, line))
        # "-" and "+" are the normal Typst list markers, so only a leading
        # "*" or a Markdown-style "1." can be a leftover here.
        elif re.match(r"^[ \t]*(\*|\d+[.)])[ \t]+\S", scrubbed):
            problems.append(("markdown list marker", lineno, line))
    return problems


if __name__ == "__main__":
    raise SystemExit(main())
