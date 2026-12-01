"""Rendered Liquipedia HTML -> sectioned plain text for the chunker.

Why not TextExtracts / raw wikitext? Patch pages render each hero/item as a bold
header block (``<div style="font-size:12pt"><b><a>Pudge</a></b></div>``) followed by
its change list. TextExtracts drops that header, so changes lose the hero they
belong to; raw wikitext holds only unexpanded templates. Here every such header
becomes a ``=== Name ===`` heading, so the chunker gives each hero its own section.
"""

import re
from html.parser import HTMLParser

_HEADING_MARKS = {"h1": "==", "h2": "==", "h3": "===", "h4": "===", "h5": "====", "h6": "===="}
_BLOCK_TAGS = {"p", "div", "li", "ul", "ol", "tr", "table", "dd", "dt", "dl", "br"}
_VOID_TAGS = {"br", "img", "hr", "input", "meta", "link", "source", "wbr", "col", "area"}
_SKIP_CLASSES = ("mw-editsection", "toc", "navbox", "reference", "mw-empty-elt", "noprint")
_ENTRY_HEADER_STYLE = re.compile(r"font-size:\s*12pt", re.IGNORECASE)


class _Converter(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.stack: list[tuple[str, str | None]] = []  # (tag, role) role: skip|heading:<marks>
        self.skip_depth = 0
        self.capture: list[str] | None = None  # text of the heading being read

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _VOID_TAGS:
            if tag == "br" and not self.skip_depth:
                self._write("\n")
            return
        a = {k: (v or "") for k, v in attrs}
        role: str | None = None
        classes = a.get("class", "")
        if self.skip_depth or tag in ("script", "style", "sup") or a.get("id") == "toc" or any(
            c in classes.split() for c in _SKIP_CLASSES
        ):
            role = "skip"
            self.skip_depth += 1
        elif tag in _HEADING_MARKS:
            role = f"heading:{_HEADING_MARKS[tag]}"
        elif tag == "div" and _ENTRY_HEADER_STYLE.search(a.get("style", "")):
            role = "heading:==="  # hero / item name block on patch pages
        if role and role.startswith("heading"):
            self.capture = []
        elif tag in _BLOCK_TAGS and not self.skip_depth:
            self._write("\n")
        if tag == "td" or tag == "th":
            self._write(" | ")
        self.stack.append((tag, role))

    def handle_endtag(self, tag: str) -> None:
        # Pop to the matching open tag (tolerates sloppy HTML).
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                for _t, role in reversed(self.stack[i:]):
                    self._close(role)
                del self.stack[i:]
                break
        if tag in _BLOCK_TAGS and not self.skip_depth:
            self._write("\n")

    def _close(self, role: str | None) -> None:
        if role == "skip":
            self.skip_depth -= 1
        elif role and role.startswith("heading") and self.capture is not None:
            title = " ".join("".join(self.capture).split())
            self.capture = None
            if title:
                marks = role.split(":", 1)[1]
                self.out.append(f"\n{marks} {title} {marks}\n")

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        if self.capture is not None:
            self.capture.append(data)
        else:
            self._write(data)

    def _write(self, s: str) -> None:
        self.out.append(s)


def html_to_text(html: str) -> str:
    conv = _Converter()
    conv.feed(html)
    conv.close()
    lines = []
    for line in "".join(conv.out).splitlines():
        line = " ".join(line.split()).strip(" |")
        if line:
            lines.append(line)
    return "\n".join(lines)
