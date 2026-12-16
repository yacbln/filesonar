from __future__ import annotations

import codecs

_SKIP_DESTINATIONS = frozenset(
    {
        "bkmkend",
        "bkmkstart",
        "colorschememapping",
        "colortbl",
        "datafield",
        "datastore",
        "fldinst",
        "fonttbl",
        "footer",
        "footerf",
        "footerl",
        "footerr",
        "footnote",
        "generator",
        "header",
        "headerf",
        "headerl",
        "headerr",
        "info",
        "latentstyles",
        "listoverridetable",
        "listtable",
        "mmathPr",
        "object",
        "pict",
        "revtbl",
        "rsidtbl",
        "rxe",
        "stylesheet",
        "tc",
        "themedata",
        "xe",
        "xmlnstbl",
    }
)

_SPECIAL_WORDS = {
    "bullet": "\u2022",
    "cell": "\t",
    "emdash": "\u2014",
    "emspace": " ",
    "endash": "\u2013",
    "enspace": " ",
    "ldblquote": "\u201c",
    "line": "\n",
    "lquote": "\u2018",
    "par": "\n",
    "rdblquote": "\u201d",
    "row": "\n",
    "rquote": "\u2019",
    "tab": "\t",
}

_MAX_DEPTH = 512


def parse_rtf(name: str, data: bytes) -> str:
    raw = data.lstrip(b"\xef\xbb\xbf \t\r\n")
    if not raw.startswith(b"{\\rtf"):
        raise ValueError(f"{name}: not a valid RTF file")

    text = raw.decode("latin-1")
    n = len(text)
    i = 0
    encoding = "cp1252"
    stack: list[tuple[bool, int]] = []
    skip = False
    uc = 1
    out: list[str] = []
    hex_buf = bytearray()

    def flush_hex() -> None:
        if hex_buf:
            if not skip:
                out.append(hex_buf.decode(encoding, errors="replace"))
            hex_buf.clear()

    while i < n:
        ch = text[i]
        if ch == "{":
            flush_hex()
            if len(stack) >= _MAX_DEPTH:
                raise ValueError(f"{name}: RTF nesting too deep")
            stack.append((skip, uc))
            i += 1
            continue
        if ch == "}":
            flush_hex()
            if not stack:
                raise ValueError(f"{name}: unbalanced RTF braces")
            skip, uc = stack.pop()
            i += 1
            continue
        if ch in "\r\n":
            i += 1
            continue
        if ch == "\\":
            i += 1
            if i >= n:
                break
            nxt = text[i]
            if nxt == "'":
                if i + 2 < n:
                    try:
                        hex_buf.append(int(text[i + 1 : i + 3], 16))
                    except ValueError:
                        pass
                    i += 3
                else:
                    i = n
                continue
            flush_hex()
            if nxt in "\\{}":
                if not skip:
                    out.append(nxt)
                i += 1
                continue
            if nxt == "~":
                if not skip:
                    out.append(" ")
                i += 1
                continue
            if nxt == "_":
                if not skip:
                    out.append("-")
                i += 1
                continue
            if nxt == "-":
                i += 1
                continue
            if nxt in "\r\n":
                if not skip:
                    out.append("\n")
                i += 1
                continue
            if nxt == "*":
                skip = True
                i += 1
                continue
            if not nxt.isalpha():
                i += 1
                continue

            start = i
            while i < n and text[i].isalpha():
                i += 1
            word = text[start:i]

            param: int | None = None
            if i < n and (text[i] == "-" or text[i].isdigit()):
                p_start = i
                if text[i] == "-":
                    i += 1
                while i < n and text[i].isdigit():
                    i += 1
                if i > p_start + (1 if text[p_start] == "-" else 0):
                    param = int(text[p_start:i])
            if i < n and text[i] == " ":
                i += 1

            if word in _SKIP_DESTINATIONS:
                skip = True
            elif word == "ansicpg" and param is not None:
                cand = f"cp{param}"
                try:
                    codecs.lookup(cand)
                    encoding = cand
                except LookupError:
                    pass
            elif word == "uc" and param is not None and param >= 0:
                uc = param
            elif word == "bin" and param is not None and param > 0:
                i = min(n, i + param)
            elif word == "u" and param is not None:
                cp = param + 65536 if param < 0 else param
                if not skip and 0 <= cp <= 0x10FFFF and not (0xD800 <= cp <= 0xDFFF):
                    out.append(chr(cp))
                for _ in range(uc):
                    if i >= n or text[i] in "{}":
                        break
                    if text[i] == "\\" and i + 3 < n and text[i + 1] == "'":
                        i += 4
                    else:
                        i += 1
            elif not skip and word in _SPECIAL_WORDS:
                out.append(_SPECIAL_WORDS[word])
            continue

        flush_hex()
        if not skip:
            out.append(ch)
        i += 1

    flush_hex()
    if stack:
        raise ValueError(f"{name}: unbalanced RTF braces")
    return "".join(out)
