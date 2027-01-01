#!/usr/bin/env python3
r"""Builds docs/index.html from paper/main.tex (adapted from github.com/davidheineman/blog).

Pandoc parses the LaTeX into its JSON AST; this script renders that AST into the
page's HTML (sidenotes, interactive figures, appendix numbering) and fills
tools/template.html. Macros defined in paper/blog.sty reach us as raw LaTeX.
Figures: \webfigure{chart:NAME}{title}{caption} mounts docs/figures.js's #fig-NAME;
table:NAME mounts #tbl-NAME and block:NAME mounts #NAME.

Usage: python3 tools/tex2html.py [--out docs/index.html]
"""

import argparse
import html
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
SITE = ROOT / "docs"

IGNORED_COMMANDS = {
    "maketitle", "bibliography", "bibliographystyle", "printbibliography", "addbibresource",
    "newpage", "clearpage",
}
BLOCK_COMMANDS = {"webfigure", "webdiagram", "leadfigure", "webcitation", "webtable", "appendix",
                  *IGNORED_COMMANDS}
CITE_COMMANDS = {"cite", "citep", "citet", "citenote"}
MACRO_DEFINITION = re.compile(r"\s*\\(?:re)?newcommand\b")
SPLIT = "\\blogsplit"
# Citations sit before punctuation in the LaTeX, but sidenote markers read better after it.
SIDENOTE_BEFORE_PUNCT = re.compile(
    r'((?:<sup>(?:<a href="#sidenote-\d+">\d+</a>(?:, )?)+</sup>)+)((?:[.,;:!?)\]]|&rdquo;)+)')

ENTITIES = {
    "\u2019": "&rsquo;", "\u2018": "&lsquo;", "\u201c": "&ldquo;", "\u201d": "&rdquo;",
    "\u2013": "&ndash;", "\u2014": "&mdash;", "\u2026": "&hellip;", "\u221e": "&infin;",
    "\u00a0": "&nbsp;",
}


def esc(text):
    text = html.escape(text, quote=False)
    for char, entity in ENTITIES.items():
        text = text.replace(char, entity)
    return text


def esc_math(text):
    return text.replace("<", "&lt;").replace(">", "&gt;")


def attr(text):
    return html.escape(text, quote=True)


def warn(msg):
    print(f"tex2html: warning: {msg}", file=sys.stderr)


def pandoc(args, stdin=None):
    result = subprocess.run(["pandoc", *args], input=stdin, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"tex2html: pandoc failed:\n{result.stderr}")
    return result.stdout


def parse_command(raw):
    """Splits '\\name[opt]{a}{b}' into (name, opt, [a, b], rest)."""
    m = re.match(r"\s*\\([A-Za-z]+)\*?", raw)
    if not m:
        return None, None, [], raw
    name, pos = m.group(1), m.end()

    def group(pos, open_, close):
        depth, start = 0, pos
        while pos < len(raw):
            ch = raw[pos]
            if ch == "\\":
                pos += 2
                continue
            if ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
                if depth == 0 and ch == close:
                    return raw[start + 1:pos], pos + 1
            pos += 1
        raise ValueError(f"unbalanced {open_}{close} in {raw!r}")

    opt = None
    if raw[pos:pos + 1] == "[":
        opt, pos = group(pos, "[", "]")
    args = []
    while raw[pos:pos + 1] == "{":
        arg, pos = group(pos, "{", "}")
        args.append(arg)
    return name, opt, args, raw[pos:]


def intertext_parts(tex):
    match = re.fullmatch(r"\s*\\begin\{aligned\}(.*)\\end\{aligned\}\s*", tex, re.S)
    if not match:
        return []
    parts, rest = [], match[1]
    while command := re.search(r"\\intertext\s*(?=\{)", rest):
        # Pandoc leaves AMS intertext inside aligned, which KaTeX cannot render.
        _, _, args, tail = parse_command(r"\intertext" + rest[command.end():])
        rows = re.sub(r"\\\\\s*$", "", rest[:command.start()]).strip()
        if rows:
            parts.append(("math", rows))
        parts.append(("text", args[0]))
        rest = tail
    if parts and rest.strip():
        parts.append(("math", rest.strip()))
    return parts


def parse_options(opt):
    """'class=is-full, rowstyle={a; b}' -> {'class': 'is-full', 'rowstyle': 'a; b'}"""
    options, depth, current = {}, 0, ""
    for ch in (opt or "") + ",":
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "," and depth == 0:
            if "=" in current:
                key, value = current.split("=", 1)
                value = value.strip()
                if value.startswith("{") and value.endswith("}"):
                    value = value[1:-1]
                options[key.strip()] = value
            elif current.strip():
                warn(f"ignoring option without a value: {current.strip()!r}")
            current = ""
        else:
            current += ch
    return options


def figure_id(spec):
    """'chart:pairs-scatter, chart:pairs-curves' -> 'fig-pairs-scatter'; must match \\blog@setfigid in blog.sty."""
    first = spec.split(",")[0].strip()
    return "fig-" + first.split(":", 1)[-1]


def walk(node, fn):
    if isinstance(node, dict):
        fn(node)
        for value in node.values():
            walk(value, fn)
    elif isinstance(node, list):
        for value in node:
            walk(value, fn)


def is_space(inline):
    return inline["t"] in ("Space", "SoftBreak")


def strip_spaces(inlines):
    while inlines and is_space(inlines[0]):
        inlines = inlines[1:]
    while inlines and is_space(inlines[-1]):
        inlines = inlines[:-1]
    return inlines


def indent(text, prefix):
    out, in_pre = [], False
    for line in text.split("\n"):
        if "<pre" in line:
            in_pre = True
        out.append(line if in_pre or not line else prefix + line)
        if "</pre>" in line:
            in_pre = False
    return "\n".join(out)


def claude_hidden(sty_path):
    """True when blog.sty's active \\claude definition is the empty one that hides the comments."""
    if not sty_path.exists():
        return False
    hidden = False
    for line in sty_path.read_text().splitlines():
        line = re.sub(r"(?<!\\)%.*", "", line)
        m = re.match(r"\s*\\(?:re)?newcommand\{\\claude\}\[1\]\{(.*)\}\s*$", line)
        if m:
            hidden = not m.group(1).strip()
    return hidden


class Renderer:
    def __init__(self, source, bib, citation_snippet, show_claude=True):
        self.bib = bib
        self.citation_snippet = citation_snippet
        self.show_claude = show_claude
        self.known_labels = set(re.findall(r"\\label\{([^}]*)\}", source))
        self.cache = {}
        self.labels = {}
        self.pending_labels = []
        self.note_count = 0
        self.notes = []
        self.figure_count = 0
        self.table_count = 0
        self.section_count = 0
        self.appendix = False
        self.appendix_figure_count = 0
        self.appendix_table_count = 0
        self.lead_mode = False
        self.lead_figure = ""
        self.title = ""

    # --- snippet conversion (batched so pandoc runs a handful of times) ---

    def prefetch(self, doc):
        pending = self.raw_args(doc)
        while pending:
            todo = sorted(s for s in pending if s not in self.cache)
            if not todo:
                break
            ast = json.loads(pandoc(["-f", "latex+raw_tex-latex_macros", "-t", "json"],
                                    f"\n\n{SPLIT}\n\n".join(todo)))
            chunks, current = [], []
            for block in ast["blocks"]:
                if self.is_split(block):
                    chunks.append(current)
                    current = []
                else:
                    current.append(block)
            chunks.append(current)
            if len(chunks) != len(todo):
                sys.exit("tex2html: snippet batching went out of sync")
            pending = set()
            for snippet, blocks in zip(todo, chunks):
                self.cache[snippet] = blocks
                pending |= self.raw_args(blocks)

    @staticmethod
    def is_split(block):
        if block["t"] == "RawBlock":
            return block["c"][1].strip() == SPLIT
        if block["t"] in ("Para", "Plain"):
            content = strip_spaces(block["c"])
            return len(content) == 1 and content[0]["t"] == "RawInline" and content[0]["c"][1].strip() == SPLIT
        return False

    def raw_args(self, node):
        found = set()

        def visit(n):
            if n.get("t") == "Math" and n["c"][0]["t"] == "DisplayMath":
                found.update(value for kind, value in intertext_parts(n["c"][1]) if kind == "text")
            if n.get("t") not in ("RawInline", "RawBlock"):
                return
            raw = n["c"][1]
            env = re.match(r"\s*\\begin\{tldr\}(.*)\\end\{tldr\}\s*$", raw, re.S)
            if env:
                found.add("\\begin{itemize}" + env.group(1) + "\\end{itemize}")
                return
            rest = raw
            while rest.strip():
                name, opt, args, rest = parse_command(rest)
                if name is None:
                    break
                if name in ("david", "claude", "citenote"):
                    found.add(args[-1])
                elif name == "hovernote":
                    found.update(args)
                elif name in ("webfigure", "leadfigure", "webtable"):
                    found.update(args[1:])

        walk(node, visit)
        return found

    def snippet_blocks(self, tex):
        return self.cache[tex]

    def snippet_inlines(self, tex):
        blocks = self.flatten(self.cache[tex])
        if not blocks:
            return ""
        if len(blocks) > 1 or blocks[0]["t"] not in ("Para", "Plain"):
            warn(f"expected inline text, got block content: {tex!r}")
        return "".join(self.inlines(b["c"]) for b in blocks if b["t"] in ("Para", "Plain"))

    # --- inlines ---

    def inlines(self, xs):
        out = []
        for i, x in enumerate(xs):
            if is_space(x) and i + 1 < len(xs) and (self.is_marker_cite(xs[i + 1]) or self.is_hidden(xs[i + 1])):
                continue
            out.append(self.inline(x))
        return SIDENOTE_BEFORE_PUNCT.sub(r"\2\1", "".join(out))

    def is_hidden(self, x):
        return (not self.show_claude and x["t"] == "RawInline"
                and parse_command(x["c"][1])[0] == "claude")

    def is_marker_cite(self, x):
        """Citations that render as a superscript marker, so the space before them is dropped."""
        if self.lead_mode:
            return False
        if x["t"] == "Cite":
            return x["c"][0][0]["citationMode"]["t"] != "AuthorInText"
        if x["t"] == "RawInline":
            return parse_command(x["c"][1])[0] in CITE_COMMANDS - {"citet"}
        return False

    def inline(self, x):
        t, c = x["t"], x.get("c")
        if t == "Str":
            return esc(c)
        if t in ("Space", "SoftBreak"):
            return " "
        if t == "LineBreak":
            return "<br>"
        simple = {"Emph": "em", "Strong": "strong", "Underline": "u", "Strikeout": "s",
                  "Superscript": "sup", "Subscript": "sub"}
        if t in simple:
            return f"<{simple[t]}>{self.inlines(c)}</{simple[t]}>"
        if t == "SmallCaps":
            return f'<span style="font-variant: small-caps">{self.inlines(c)}</span>'
        if t == "Quoted":
            if c[0]["t"] == "SingleQuote":
                return f"&lsquo;{self.inlines(c[1])}&rsquo;"
            return f"&ldquo;{self.inlines(c[1])}&rdquo;"
        if t == "Code":
            return f"<code>{esc(c[1])}</code>"
        if t == "Math":
            if c[0]["t"] == "DisplayMath":
                return f"$${esc_math(c[1])}$$"
            return f"\\({esc_math(c[1])}\\)"
        if t == "Link":
            return f'<a href="{attr(c[2][0])}">{self.inlines(c[1])}</a>'
        if t == "Span":
            return self.inlines(c[1])
        if t == "Cite":
            in_text = c[0][0]["citationMode"]["t"] == "AuthorInText"
            return self.cite([citation["citationId"] for citation in c[0]], in_text)
        if t == "Note":
            return self.footnote(c)
        if t == "RawInline":
            return self.raw_inline(c[1])
        warn(f"unsupported inline element {t}")
        return ""

    def raw_inline(self, raw):
        if MACRO_DEFINITION.match(raw):
            return ""  # macro definitions (e.g. \david in main.tex) are for the PDF; the renderer knows the macros
        out, rest = "", raw
        while rest.strip():
            name, opt, args, rest = parse_command(rest)
            if name is None:
                warn(f"unparsed LaTeX: {rest!r}")
                break
            if name == "david":
                out += f'<span class="david">[{self.snippet_inlines(args[0])}]</span>'
            elif name == "claude":
                if self.show_claude:
                    out += f'<span class="cnote">[{self.snippet_inlines(args[0])} &ndash;Claude]</span>'
            elif name == "hovernote":
                out += (f'<span class="hovernote" tabindex="0">{self.snippet_inlines(args[0])}'
                        f'<span class="hovernote-tip" role="tooltip">{self.snippet_inlines(args[1])}</span></span>')
            elif name == "label":
                self.pending_labels.append(args[0])
            elif name in ("ref", "autoref", "cref", "Cref"):
                out += f"\x00REF:{args[0]}\x00"
            elif name == "citenote":
                out += self.citenote(args[0], args[1])
            elif name in ("cite", "citep", "citet"):
                out += self.cite([k.strip() for k in args[0].split(",")], name == "citet")
            elif (name in ("small", "scriptsize", "noindent")
                  or (name == "setlength" and args[:1] == [r"\tabcolsep"])
                  or (name == "renewcommand" and args[:1] == [r"\arraystretch"])):
                pass  # PDF-only layout; the website uses CSS.
            elif name in BLOCK_COMMANDS:
                warn(f"\\{name} should be in its own paragraph")
            else:
                warn(f"unknown command \\{name} dropped")
        return out

    # --- sidenotes ---

    def sup(self, numbers):
        links = ", ".join(f'<a href="#sidenote-{n}">{n}</a>' for n in numbers)
        return f"<sup>{links}</sup>"

    def author_year(self, key):
        entry = self.bib.get(key, {})
        year = entry.get("issued", {}).get("date-parts", [[""]])[0][0]
        if entry.get("shortauthor"):
            return esc(entry["shortauthor"]), year
        names = []
        for author in entry.get("author", []):
            if "literal" in author:
                names.append(author["literal"])
            else:
                particle = author.get("non-dropping-particle") or author.get("dropping-particle")
                names.append(f"{particle} {author['family']}" if particle else author["family"])
        if not names:
            authors = esc(key)
        elif len(names) > 2 or "others" in names:
            authors = f"{esc(names[0])} et al."
        else:
            authors = " and ".join(esc(name) for name in names)
        year = entry.get("issued", {}).get("date-parts", [[""]])[0][0]
        return authors, year

    def cite_label(self, key, in_text):
        shorthand = self.bib.get(key, {}).get("shorthand")
        if shorthand:
            return esc(shorthand)
        authors, year = self.author_year(key)
        return f"{authors} ({year})" if in_text else f"{authors}, {year}"

    def reference(self, key):
        entry = self.bib.get(key)
        if entry is None:
            warn(f"missing bibliography entry {key!r}")
            return esc(key)
        shorthand = entry.get("shorthand")
        title = esc(shorthand or entry.get("title", key))
        link = f'<a href="{attr(entry["URL"])}">{title}</a>' if entry.get("URL") else title
        if shorthand:
            return link
        authors, year = self.author_year(key)
        return f"{link} ({authors}, {year})"

    def add_note(self, blocks, prefix=""):
        self.note_count += 1
        n = self.note_count
        slot = len(self.notes)
        self.notes.append(None)
        pieces = self.note_pieces(blocks)
        if prefix:
            if pieces and pieces[0][0] == "p":
                pieces[0] = ("p", f"{prefix}. {pieces[0][1]}")
            else:
                pieces.insert(0, ("p", prefix))
        if not pieces or pieces[0][0] != "p":
            pieces.insert(0, ("p", ""))
        body = pieces[0][1]
        pieces[0] = ("p", f'<span class="sn-num">{n}</span>{pieces[0][1]}')
        if len(pieces) == 1:
            self.notes[slot] = f'<p id="sidenote-{n}">{pieces[0][1]}</p>'
        else:
            inner = "\n".join(f"<p>{body}</p>" if kind == "p" else body for kind, body in pieces)
            self.notes[slot] = f'<div id="sidenote-{n}">\n{indent(inner, "  ")}\n</div>'
        return n

    def note_pieces(self, blocks):
        pieces = []
        for block in self.flatten(blocks):
            if block["t"] == "Cmd":
                html_ = self.command_block(block["c"], in_note=True)
                if html_:
                    pieces.append(("html", html_))
            elif block["t"] in ("Para", "Plain"):
                pieces.append(("p", self.inlines(block["c"])))
            else:
                pieces.append(("html", self.block(block)))
        return pieces

    def footnote(self, blocks):
        if self.lead_mode:
            warn("footnotes in the lead figure are not supported")
            return ""
        return self.sup([self.add_note(blocks)])

    def cite(self, keys, in_text=False):
        if self.lead_mode:
            out = []
            for key in keys:
                label = self.cite_label(key, in_text)
                url = self.bib.get(key, {}).get("URL", "#")
                out.append(f'<a href="{attr(url)}">{label}</a>' if in_text
                           else f'<sup><a href="{attr(url)}">{label}</a></sup>')
            return ", ".join(out)
        numbers = [self.add_note([], prefix=self.reference(key)) for key in keys]
        if in_text:
            names = "; ".join(self.cite_label(key, in_text=True) for key in keys)
            return names + self.sup(numbers)
        return self.sup(numbers)

    def citenote(self, key, text):
        return self.sup([self.add_note(self.snippet_blocks(text), prefix=self.reference(key))])

    # --- blocks ---

    def flatten(self, blocks):
        """Pulls block-level commands (figures, \\appendix, ...) out of paragraphs."""
        out = []
        for block in blocks:
            if block["t"] == "RawBlock":
                raw = block["c"][1]
                if parse_command(raw)[0] in BLOCK_COMMANDS or raw.lstrip().startswith("\\begin"):
                    out.append({"t": "Cmd", "c": raw})
                else:
                    out.append({"t": "Para", "c": [{"t": "RawInline", "c": ["latex", raw]}]})
                continue
            if block["t"] not in ("Para", "Plain"):
                out.append(block)
                continue
            segment = []
            for inline in block["c"]:
                is_cmd = inline["t"] == "RawInline" and parse_command(inline["c"][1])[0] in BLOCK_COMMANDS
                is_display = inline["t"] == "Math" and inline["c"][0]["t"] == "DisplayMath"
                if is_cmd or is_display:
                    if strip_spaces(segment):
                        out.append({"t": block["t"], "c": strip_spaces(segment)})
                    segment = []
                    if is_cmd:
                        out.append({"t": "Cmd", "c": inline["c"][1]})
                    else:
                        out.append({"t": "DisplayMath", "c": inline["c"][1]})
                else:
                    segment.append(inline)
            if strip_spaces(segment):
                out.append({"t": block["t"], "c": strip_spaces(segment)})
        return out

    def top_level(self, blocks):
        items = self.flatten(blocks)
        out, i = [], 0
        while i < len(items):
            group = [items[i]]
            if items[i]["t"] == "Para":
                while i + 1 < len(items) and items[i + 1]["t"] in ("BulletList", "OrderedList"):
                    i += 1
                    group.append(items[i])
            i += 1
            self.notes = []
            rendered = [r for r in (self.block(b) for b in group) if r]
            if not rendered:
                continue
            body = ("\n" if self.notes else "\n\n").join(rendered)
            if self.notes:
                aside = '<aside class="sidenote">\n' + indent("\n".join(self.notes), "  ") + "\n</aside>"
                body = '<div class="paragraph-with-sidenote">\n' + indent(aside + "\n" + body, "  ") + "\n</div>"
            out.append(body)
        return "\n\n".join(out)

    def block(self, b):
        t, c = b["t"], b.get("c")
        if t in ("Para", "Plain"):
            body = self.inlines(c)
            return f"<p>{body}</p>" if body.strip() else ""
        if t == "DisplayMath":
            parts = intertext_parts(c)
            if parts:
                return "\n\n".join(
                    r"$$\begin{aligned}" + esc_math(value) + r"\end{aligned}$$" if kind == "math"
                    else self.top_level(self.snippet_blocks(value))
                    for kind, value in parts
                )
            return f"$${esc_math(c)}$$"
        if t == "Cmd":
            return self.command_block(c)
        if t == "Header":
            return self.header(*c)
        if t == "BulletList":
            return self.list_("ul", c)
        if t == "OrderedList":
            return self.list_("ol", c[1])
        if t == "BlockQuote":
            return "<blockquote>\n" + indent(self.top_level(c), "  ") + "\n</blockquote>"
        if t == "Div":
            return self.top_level(c[1])
        if t == "Table":
            return self.table(c)
        if t == "CodeBlock":
            return f"<pre><code>{esc(c[1])}</code></pre>"
        if t == "HorizontalRule":
            return "<hr>"
        warn(f"unsupported block element {t}")
        return ""

    def table(self, content, table_id="", title=""):
        _, (_, caption), columns, (_, headings), bodies, (_, footers) = content

        def render_rows(rows, header=False):
            tag = "th" if header else "td"
            rendered = []
            for _, cells in rows:
                col = 0
                row = []
                for _, align, rowspan, colspan, blocks in cells:
                    if align["t"] == "AlignDefault":
                        align = columns[col][0]
                    col += colspan
                    attrs = ' scope="col"' if header else ""
                    if align["t"] in ("AlignRight", "AlignCenter"):
                        attrs += f' class="{align["t"][5:].lower()}"'
                    if rowspan > 1:
                        attrs += f' rowspan="{rowspan}"'
                    if colspan > 1:
                        attrs += f' colspan="{colspan}"'
                    body = "".join(self.inlines(b["c"]) if b["t"] == "Plain" else self.block(b) for b in blocks)
                    row.append(f"<{tag}{attrs}>{body}</{tag}>")
                rendered.append("<tr>" + "".join(row) + "</tr>")
            return "\n".join(rendered)

        parts = []
        wrapper_attrs = ""
        if table_id:
            caption_id = f"{table_id}-caption"
            parts.append(f'<caption id="{caption_id}" class="figure-label">{title}</caption>')
            wrapper_attrs = f' id="{table_id}" role="region" aria-labelledby="{caption_id}" tabindex="0"'
        elif caption:
            parts.append("<caption>" + "".join(self.block(b) for b in caption) + "</caption>")
        if headings:
            parts.append(f"<thead>\n{render_rows(headings, header=True)}\n</thead>")
        for _, _, subhead, rows in bodies:
            parts.append(f"<tbody>\n{render_rows(subhead, header=True)}\n{render_rows(rows)}\n</tbody>")
        if footers:
            parts.append(f"<tfoot>\n{render_rows(footers)}\n</tfoot>")
        table = '<table class="blog-table">\n' + indent("\n".join(parts), "  ") + "\n</table>"
        return f'<div class="blog-table-wrap"{wrapper_attrs}>\n' + indent(table, "  ") + "\n</div>"

    def webtable(self, key, title, body):
        blocks = self.snippet_blocks(body)
        if len(blocks) != 1 or blocks[0]["t"] != "Table":
            raise ValueError(f"\\webtable{{{key}}} must contain one tabular environment")
        if self.appendix:
            self.appendix_table_count += 1
            number = f"{chr(ord('A') + self.section_count - 1)}{self.appendix_table_count}"
        else:
            self.table_count += 1
            number = str(self.table_count)
        table_id = f"table-{key}"
        self.labels[f"table:{key}"] = (number, table_id)
        return self.table(blocks[0]["c"], attr(table_id), f"Table {number}: {self.snippet_inlines(title)}")

    def list_(self, tag, items):
        lis = []
        for item in items:
            item = self.flatten(item)
            if len(item) == 1 and item[0]["t"] in ("Plain", "Para"):
                lis.append(f"<li>{self.inlines(item[0]['c'])}</li>")
            else:
                lis.append("<li>" + "\n".join(self.block(b) for b in item) + "</li>")
        return f"<{tag}>\n" + indent("\n".join(lis), "  ") + f"\n</{tag}>"

    def header(self, level, attrs, content):
        ident, classes = attrs[0], attrs[1]
        text = self.inlines(content)
        id_attr = f' id="{attr(ident)}"' if ident in self.known_labels else ""
        if self.appendix and level == 1:
            self.section_count += 1
            self.appendix_figure_count = 0
            self.appendix_table_count = 0
            letter = chr(ord("A") + self.section_count - 1)
            if ident:
                self.labels[ident] = (letter, ident)
            return f"<h3{id_attr}>{letter}: {text}</h3>"
        if level == 1 and "unnumbered" not in classes:
            self.section_count += 1
            if ident:
                self.labels[ident] = (str(self.section_count), ident)
        tag = f"h{min(level + 1 + self.appendix, 6)}"
        return f"<{tag}{id_attr}>{text}</{tag}>"

    def command_block(self, raw, in_note=False):
        if MACRO_DEFINITION.match(raw):
            return ""
        env = re.match(r"\s*\\begin\{tldr\}(.*)\\end\{tldr\}\s*$", raw, re.S)
        if env:
            items = self.snippet_blocks("\\begin{itemize}" + env.group(1) + "\\end{itemize}")
            body = '<p class="callout-title">TL;DR</p>\n' + "\n".join(self.block(b) for b in items)
            return '<blockquote id="introduction" data-toc="Introduction">\n' + indent(body, "  ") + "\n</blockquote>"

        out, rest = [], raw
        while rest.strip():
            name, opt, args, rest = parse_command(rest)
            if name is None:
                warn(f"unparsed LaTeX block: {rest.strip()!r}")
                break
            if name in IGNORED_COMMANDS:
                continue
            if name == "appendix":
                self.appendix = True
                self.section_count = 0
                out.append('<h2 id="appendix">Appendix</h2>')
            elif name == "webcitation":
                out.append(self.citation_snippet.replace("{{title}}", self.title))
            elif name == "webtable":
                out.append(self.webtable(*args))
            elif name == "webdiagram":
                classes = " ".join(["blog-inline-img", "diagram", *(opt or "").split()])
                fig_id = figure_id(f"diagram:{args[0]}")
                out.append(f'<div id="{fig_id}" class="{classes}" data-diagram="{attr(args[0])}"></div>')
            elif name == "webfigure":
                out.append(self.figure(opt, *args, in_note=in_note))
            elif name == "leadfigure":
                self.lead_mode = True
                self.lead_figure = self.figure(None, args[0], args[1], args[2] if len(args) > 2 else "", lead=True)
                self.lead_mode = False
            else:
                warn(f"unknown block command \\{name} dropped")
        return "\n".join(out)

    def figure(self, opt, spec, title, caption, in_note=False, lead=False):
        options = parse_options(opt)
        prefix = {"chart": "fig-", "table": "tbl-", "block": ""}
        elements = []
        for item in (s.strip() for s in spec.split(",")):
            kind, _, name = item.partition(":")
            if kind in prefix:
                elements.append(f'<div id="{attr(prefix[kind] + name)}"></div>')
            else:
                warn(f"unknown figure content {item!r}")
        if len(elements) > 1:
            elements = ['<div class="lead-split">\n' + indent("\n".join(elements), "  ") + "\n</div>"]
        if in_note or not (title.strip() or caption.strip()):
            return "\n".join(elements)
        fig_id = figure_id(spec)
        parts = []
        if title.strip() and options.get("nonumber") == "true":
            parts.append(f'<p class="figure-label">{self.snippet_inlines(title).strip()}</p>')
        elif title.strip():
            if self.appendix:
                self.appendix_figure_count += 1
                number = f"{chr(ord('A') + self.section_count - 1)}{self.appendix_figure_count}"
            else:
                self.figure_count += 1
                number = str(self.figure_count)
            self.pending_labels = []
            label_html = self.snippet_inlines(title).strip()
            for label in self.pending_labels:
                self.labels[label] = (number, fig_id)
            self.pending_labels = []
            parts.append(f'<p class="figure-label">Figure {number}. {label_html}</p>')
        if caption.strip():
            parts.append(f"<figcaption>{self.snippet_inlines(caption).strip()}</figcaption>")
        parts[:0] = elements
        classes = ["lead-figure"] if lead else ["figure"]
        classes += options.get("class", "").split()
        return f'<figure id="{fig_id}-figure" class="{" ".join(dict.fromkeys(classes))}">\n' + indent("\n".join(parts), "  ") + "\n</figure>"

    def resolve_refs(self, text):
        def sub(m):
            prefix, label = m.group(1) or "", m.group(2)
            if label not in self.labels:
                warn(f"undefined reference {label!r}")
                return f"{prefix}??"
            number, target = self.labels[label]
            return f'<a class="ref" href="#{attr(target)}">{prefix}{number}</a>'
        prefix = r"(\b(?:Figures?|Fig\.|Tables?|Sections?|Sec\.|Appendix|Appendices|Equations?|Eq\.)(?:&nbsp;| ))?"
        return re.sub(prefix + r"\x00REF:([^\x00]*)\x00", sub, text, flags=re.I)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tex", default=PAPER / "main.tex", type=Path)
    parser.add_argument("--template", default=ROOT / "tools" / "template.html", type=Path)
    parser.add_argument("--out", default=SITE / "index.html", type=Path)
    args = parser.parse_args()

    source = args.tex.read_text()
    doc = json.loads(pandoc(["-f", "latex+raw_tex-latex_macros", "-t", "json"], source))
    bib_path = args.tex.parent / "refs.bib"
    bib = {e["id"]: e for e in json.loads(pandoc([str(bib_path), "-t", "csljson"]))} if bib_path.exists() else {}
    if bib_path.exists():
        # pandoc's CSL JSON drops biblatex's shorthand and shortauthor fields
        for key, body in re.findall(r"@\w+\{([^,\s]+),(.*?)\n\}", bib_path.read_text(), re.S):
            for field in ("shorthand", "shortauthor"):
                value = re.search(rf"^\s*{field}\s*=\s*\{{(.*)\}},?\s*$", body, re.M)
                if value and key in bib:
                    bib[key][field] = re.sub(r"\\(.)", r"\1", value.group(1)).replace("{", "").replace("}", "")
    citation = args.template.parent / "citation.html"
    renderer = Renderer(source, bib, citation.read_text().rstrip() if citation.exists() else "",
                        show_claude=not claude_hidden(args.tex.parent / "blog.sty"))
    renderer.prefetch(doc)
    meta = doc["meta"]
    renderer.prefetch(meta)

    def meta_html(key):
        value = meta.get(key)
        if not value:
            return ""
        if value["t"] == "MetaInlines":
            return renderer.inlines(value["c"])
        return "".join(renderer.inlines(b["c"]) for b in value["c"] if b["t"] in ("Para", "Plain"))

    renderer.title = meta_html("title")
    subtitle = meta_html("subtitle")
    body = renderer.resolve_refs(renderer.top_level(doc["blocks"]))
    lead = renderer.resolve_refs(renderer.lead_figure)

    def plain(text):
        # a Claude note in the title shows as its text in the tab
        text = re.sub(r'<span class="cnote">\[(.*?) &ndash;Claude\]</span>', r"\1", text)
        return re.sub(r"<[^>]+>", "", text)

    page = args.template.read_text()
    page = page.replace("{{title_text}}", plain(renderer.title))
    page = page.replace("{{subtitle_text}}", plain(subtitle))
    page = page.replace("{{title}}", renderer.title)
    page = page.replace("{{subtitle}}", subtitle)
    page = re.sub(r"^( *){{lead_figure}}", lambda m: indent(lead, m.group(1)), page, flags=re.M)
    page = re.sub(r"^( *){{body}}", lambda m: indent(body, m.group(1)), page, flags=re.M)
    args.out.write_text(page)
    print(f"tex2html: wrote {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}")


if __name__ == "__main__":
    main()
