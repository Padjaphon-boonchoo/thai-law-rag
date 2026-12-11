"""Download Thai Acts from Thai Wikisource and split them into sections (มาตรา).

A section is the natural unit of a Thai statute: it is what lawyers cite and what
answers should point to, so it is also the unit of retrieval.

Usage: uv run law-fetch [--refresh]
"""

import argparse
import html
import json
import re
from dataclasses import asdict, dataclass

import requests

from thai_law_rag.config import LAWS, RAW_DIR, SECTIONS_PATH, Law
from thai_law_rag.text import normalize, to_arabic

API_URL = "https://th.wikisource.org/w/api.php"
USER_AGENT = "thai-law-rag/0.1 (portfolio project; https://github.com/Padjaphon-boonchoo/thai-law-rag)"

SECTION_RE = re.compile(r"^มาตรา\s*([๐-๙\d]+(?:/[๐-๙\d]+)?(?:\s*(?:ทวิ|ตรี|จัตวา))?)\s*(.*)$")
CHAPTER_RE = re.compile(r"^(หมวด\s*[๐-๙\d]+|บทเฉพาะกาล|บททั่วไป)\s*(.*)$")
PART_RE = re.compile(r"^ส่วนที่\s*[๐-๙\d]+\s*(.*)$")


@dataclass
class Section:
    id: str  # "pdpa-2562#24"
    law: str  # law slug
    number: str  # "24", "26/1"
    chapter: str  # "หมวด 2 การคุ้มครองข้อมูลส่วนบุคคล", or "" before the first chapter
    text: str  # "มาตรา 24 ห้ามมิให้..."


def fetch_html(title: str) -> str:
    resp = requests.get(
        API_URL,
        params={"action": "parse", "page": title, "prop": "text", "format": "json", "formatversion": "2"},
        headers={"User-Agent": USER_AGENT},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise RuntimeError(f"{title}: {data['error'].get('info')}")
    return data["parse"]["text"]


def html_to_lines(page_html: str) -> list[str]:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", page_html, flags=re.S)
    text = re.sub(r"<sup[^>]*class=\"reference\"[^>]*>.*?</sup>", "", text, flags=re.S)
    text = re.sub(r"<br\s*/?>|</p>|</div>|</dd>|</li>|</h\d>|</tr>", "\n", text)
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    return [line for line in (normalize(x) for x in text.split("\n")) if line]


def _body(lines: list[str]) -> list[str]:
    """Drop the Wikisource header and footer, keep the text of the Act itself."""
    # Some pages open with a table of contents that repeats the headings ("พระราชบัญญัติ",
    # "หมวด", "หมายเหตุ"), so start at the last title line before the first section.
    first_section = next((i for i, line in enumerate(lines) if SECTION_RE.match(line)), len(lines))
    titles = [i for i, line in enumerate(lines[:first_section]) if line in ("ตราราชโองการ", "พระราชบัญญัติ")]
    start = titles[-1] if titles else 0
    if start > 0 and lines[start - 1] == "ตราราชโองการ":
        start -= 1
    end = next((i for i, line in enumerate(lines) if line.startswith("บรรณานุกรม")), len(lines))
    return lines[start:end]


def _tidy(line: str) -> str:
    # The page markup separates "(1)" and the item text with a tag, lost when stripping HTML.
    return re.sub(r"^\(([\dก-ฮ]+)\)(?=\S)", r"(\1) ", line)


def parse_sections(law: Law, lines: list[str]) -> list[Section]:
    sections: list[Section] = []
    preamble: list[str] = []
    chapter, part = "", ""
    current: Section | None = None
    pending_header: str | None = None  # "หมวด 1" waits for its title on the next line
    notes: list[str] | None = None  # the "หมายเหตุ" (reasons for the Act) at the end

    for raw in _body(lines):
        line = _tidy(raw)
        if notes is not None:
            notes.append(line)
            continue
        if line.startswith("หมายเหตุ"):
            notes = [line.removeprefix("หมายเหตุ").lstrip(":- ")]
            current = None
            continue
        if line.startswith("ผู้รับสนอง"):
            current = None
            continue
        if pending_header is not None:
            heading = f"{pending_header} {line}"
            if pending_header.startswith("ส่วนที่"):
                part = heading
            else:
                chapter, part = heading, ""
            pending_header = None
            continue
        if m := CHAPTER_RE.match(line):
            if m.group(1) in ("บทเฉพาะกาล", "บททั่วไป"):
                chapter, part = m.group(1), ""
            elif m.group(2):
                chapter, part = f"{m.group(1)} {m.group(2)}", ""
            else:
                pending_header = m.group(1)
            current = None
            continue
        if m := PART_RE.match(line):
            if m.group(1):
                part = line
            else:
                pending_header = line
            current = None
            continue
        if (m := SECTION_RE.match(line)) and _is_new_section(law, m, sections):
            number = re.sub(r"\s+", " ", to_arabic(m.group(1)))
            heading = " / ".join(x for x in (chapter, part) if x)
            current = Section(
                id=f"{law.slug}#{number}",
                law=law.slug,
                number=number,
                chapter=heading,
                text=f"มาตรา {number} {m.group(2)}".strip(),
            )
            sections.append(current)
            continue
        if current is not None:
            current.text += "\n" + line
        elif not sections:
            preamble.append(line)

    if preamble:
        sections.insert(0, Section(f"{law.slug}#preamble", law.slug, "คำปรารภ", "", "\n".join(preamble)))
    if notes:
        sections.append(Section(f"{law.slug}#reasons", law.slug, "เหตุผล", "", "\n".join(notes)))
    return _dedupe(sections)


def _is_new_section(law: Law, m: re.Match, sections: list[Section]) -> bool:
    """In an amending Act, the new text of the amended sections is quoted inside its own sections
    ("ให้ใช้ความต่อไปนี้แทน มาตรา 14 ..."). Those quotes do not always start the line with a quote
    mark, so only the next number in sequence starts a new section of the amending Act itself."""
    if law.amends is None:
        return True
    number = to_arabic(m.group(1))
    last = sections[-1].number if sections else "0"
    return number.isdigit() and last.isdigit() and int(number) == int(last) + 1


def _dedupe(sections: list[Section]) -> list[Section]:
    """Give a repeated id a suffix instead of silently overwriting (rare, e.g. a mis-proofread page)."""
    seen: dict[str, int] = {}
    for s in sections:
        if s.id in seen:
            seen[s.id] += 1
            s.id = f"{s.id}~{seen[s.id]}"
        else:
            seen[s.id] = 0
    return sections


def load_sections() -> list[Section]:
    with SECTIONS_PATH.open(encoding="utf-8") as f:
        return [Section(**json.loads(line)) for line in f]


def build(refresh: bool = False) -> list[Section]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    all_sections: list[Section] = []
    for law in LAWS:
        raw_path = RAW_DIR / f"{law.slug}.html"
        if refresh or not raw_path.exists():
            raw_path.write_text(fetch_html(law.title), encoding="utf-8")
        sections = parse_sections(law, html_to_lines(raw_path.read_text(encoding="utf-8")))
        numbered = sum(s.number[0].isdigit() for s in sections)
        print(f"{law.slug:24s} {numbered:4d} sections")
        all_sections.extend(sections)
    with SECTIONS_PATH.open("w", encoding="utf-8") as f:
        for s in all_sections:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
    print(f"wrote {len(all_sections)} chunks to {SECTIONS_PATH.relative_to(SECTIONS_PATH.parents[1])}")
    return all_sections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="download the pages again")
    build(parser.parse_args().refresh)


if __name__ == "__main__":
    main()
