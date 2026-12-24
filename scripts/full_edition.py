"""Chapter order and numbers of the full edition (website and Leanpub).

full_edition.json lists the chapters that exist only there: their file in the private
repository, the public chapter they follow, and their titles. The Markdown in this
repository keeps the numbers of the free PDF. For the full edition the builds shift
the numbers of the public chapters that come after an added one, in headings and in
references such as "Chapter 13", "Chapters 3 and 13" or "глава 13". File names and
URLs do not change. Added chapters are written with their full-edition number;
passages in the private inserts/ use the public numbers, like the text around them.

Two marks help the text point at the added chapters:
    <!-- full-edition: TEXT -->   in public Markdown: TEXT appears in the full edition only.
                                  For signposts; new material belongs in the private inserts.
    {ch:offline-irl}              in such a TEXT or in an insert: the number of an added chapter.

The list is public because CI has to reproduce the website's numbers without access
to the private repository.
"""
import json
import re
from pathlib import Path

N_PUBLIC = 13
ADDED = json.loads(Path(__file__).with_name("full_edition.json").read_text(encoding="utf-8"))["chapters"]


def order():
    """File names of the numbered chapters in book order."""
    files = [f"chapter{i}.md" for i in range(1, N_PUBLIC + 1)]
    for entry in reversed(ADDED):
        files.insert(files.index(entry["after"]) + 1, entry["file"])
    return files


NUMBER = {name: i for i, name in enumerate(order(), start=1)}
_REF = re.compile(r"\b((?:Chapters?|Ch\.|Глав[а-я]*|Гл\.)\s+)(\d+(?:(?:\s*[–,]\s*|,?\s+(?:and|or|to|и|или)\s+)\d+)*)(?![\d.]*\d)", re.I)


_NOTE = re.compile(r"( ?)<!-- full-edition: (.*?) -->", re.S)
_TOKEN = re.compile(r"\{ch:([\w-]+)\}")


def public_text(text):
    """A public chapter as the free PDF prints it: without the full-edition notes."""
    return _NOTE.sub("", text)


def full_text(text):
    """A public chapter, with its inserts, as the full edition prints it."""
    text = renumber(_NOTE.sub(r"\1\2", text))
    return _TOKEN.sub(lambda m: str(NUMBER[m.group(1) + ".md"]), text)


def renumber(text):
    """Shift chapter numbers in the text of a public chapter."""
    shift = lambda m: str(NUMBER.get(f"chapter{m.group(0)}.md", m.group(0)))
    def ref(m):
        for a, b in re.findall(r"(\d+)\s*–\s*(\d+)", m.group(2)):   # an added chapter would slip into the range
            if int(b) - int(a) < 50 and len({int(re.sub(r"\d+", shift, n)) - int(n) for n in (a, b)}) > 1:
                raise SystemExit(f"write the range out, an added chapter falls inside it: {m.group(0)!r}")
        return m.group(1) + re.sub(r"\d+", shift, m.group(2))
    return _REF.sub(ref, text)


def neighbour(name, lang, step):
    """The added chapter right before (step=-1) or after (+1) a public page, as a nav entry, or None."""
    files = order() + ["appendix.md"]
    if name not in files or not 0 <= files.index(name) + step < len(files):
        return None
    entry = next((e for e in ADDED if e["file"] == files[files.index(name) + step]), None)
    return entry and {"url": f"/{lang}/{Path(entry['file']).stem}/", "title": entry[lang]}


def check_heading(name, text):
    """An added chapter must carry the number of its place in the book."""
    m = re.search(r"^# (?:Chapter|Глава) (\d+): ", text, flags=re.M)
    if not m or int(m.group(1)) != NUMBER[name]:
        raise SystemExit(f"{name}: the heading must say chapter {NUMBER[name]}")
