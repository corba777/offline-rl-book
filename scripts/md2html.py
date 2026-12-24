#!/usr/bin/env python3
"""
Convert chapter .md files to .html in the same style as existing en/chapter1.html.
Reads YAML front matter from each .md, converts body with markdown, wraps in template.
Requires: pip install markdown pyyaml Pygments (Pygments is needed for highlighted code blocks)
Usage: python scripts/md2html.py [--extras DIR | --no-extras]

The website carries the full text: the inserts and extra chapters of the private extras
repository (see build_pdf.py) go into the HTML. Their Markdown stays out of this repository,
so the free PDF, which CI builds from the Markdown, keeps the original edition plus errata.
Without the extras (CI, a plain clone) the pages that need them are left as they are.
"""
import argparse
import re
import os
import shutil
from pathlib import Path

import yaml
import markdown

import full_edition

# Base path for links (as in existing HTML)
BASE = "/offline-rl-book"

INSERT = re.compile(r"^<!-- book-insert: ([\w-]+) -->[ \t]*$", flags=re.M)
FIGURE = re.compile(r"\]\(\.\./figures/([^)\s]+)\)")

# Extras are not under CC BY 4.0 (see LICENSE-text): the page says which passages they are.
ADDED = ("ADDEDPASSAGESTART", "ADDEDPASSAGEEND")
LICENSE_URL = "https://github.com/corba777/offline-rl-book/blob/main/LICENSE-text"
NOTE = {"en": "Added passage · © Artem Zvyagintsev, all rights reserved",
        "ru": "Дополнение · © Artem Zvyagintsev, все права защищены"}
FOOT = {"en": dict(public="Text: CC BY 4.0", added="Text: CC BY 4.0, except the passages marked as added: all rights reserved, free to read online",
                   chapter="This chapter: all rights reserved, free to read online"),
        "ru": dict(public="Текст: CC BY 4.0", added="Текст: CC BY 4.0, кроме отмеченных дополнений: все права защищены, онлайн читать бесплатно",
                   chapter="Эта глава: все права защищены, онлайн читать бесплатно")}

# Same style as en/chapter1.html (minified)
HEAD = '''<!DOCTYPE html>
<html lang="__LANG__">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>__TITLE__</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,opsz,wght@0,8..60,300;0,8..60,400;0,8..60,600;1,8..60,400&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <script>MathJax={tex:{inlineMath:[['$','$']],displayMath:[['$$','$$']],processEscapes:false},options:{skipHtmlTags:['script','noscript','style','textarea','pre']}}</script>
  <script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js" async></script>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github.min.css">
  <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/languages/python.min.js"></script>
  <script>document.addEventListener('DOMContentLoaded',()=>hljs.highlightAll())</script>
  <style>
    :root{--text:#1a1a2e;--text-light:#555570;--bg:#fafaf8;--bg-code:#f4f4f0;--accent:#2563eb;--border:#e2e2dc;--serif:'Source Serif 4',Georgia,serif;--sans:'Inter',system-ui,sans-serif;--mono:'JetBrains Mono',monospace;--max-width:720px}
    *,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
    html{font-size:18px;scroll-behavior:smooth}
    body{font-family:var(--serif);background:var(--bg);color:var(--text);line-height:1.75;padding:0 1rem}
    .site-header{border-bottom:1px solid var(--border);padding:1.2rem 0;margin-bottom:3rem}
    .site-header-inner{max-width:var(--max-width);margin:0 auto;display:flex;justify-content:space-between;align-items:center}
    .site-title{font-family:var(--sans);font-weight:600;font-size:0.95rem;color:var(--text);text-decoration:none}
    .lang-switch{font-family:var(--sans);font-size:0.82rem;color:var(--text-light);text-decoration:none;border:1px solid var(--border);padding:0.25rem 0.65rem;border-radius:4px}
    .lang-switch:hover{border-color:var(--accent);color:var(--accent)}
    main{max-width:var(--max-width);margin:0 auto 6rem}
    main img{display:block;max-width:100%;height:auto;margin:1.5rem auto}
    h1{font-size:2rem;font-weight:600;line-height:1.25;letter-spacing:-0.02em;margin-bottom:1rem}
    h2{font-family:var(--sans);font-size:1.15rem;font-weight:600;margin:3rem 0 0.75rem;padding-bottom:0.4rem;border-bottom:1px solid var(--border)}
    h3{font-family:var(--sans);font-size:1rem;font-weight:600;margin:2rem 0 0.5rem}
    p{margin-bottom:1.2rem}
    strong{font-weight:600}
    em{font-style:italic}
    a{color:var(--accent);text-underline-offset:2px}
    blockquote{border-left:3px solid var(--accent);margin:2rem 0;padding:0.75rem 0 0.75rem 1.5rem;color:var(--text-light);font-style:italic}
    blockquote p{margin:0}
    code{font-family:var(--mono);font-size:0.84em;background:var(--bg-code);padding:0.15em 0.35em;border-radius:3px;border:1px solid var(--border)}
    pre{background:var(--bg-code)!important;border:1px solid var(--border);border-radius:6px;padding:1.25rem 1.5rem;overflow-x:auto;margin:1.5rem 0 2rem;font-size:0.82rem;line-height:1.6}
    pre code{background:none;border:none;padding:0;font-size:inherit}
    table{width:100%;border-collapse:collapse;font-family:var(--sans);font-size:0.88rem;margin:1.5rem 0 2rem}
    th{background:var(--bg-code);font-weight:600;text-align:left;padding:0.6rem 1rem;border-bottom:2px solid var(--border)}
    td{padding:0.55rem 1rem;border-bottom:1px solid var(--border)}
    hr{border:none;border-top:1px solid var(--border);margin:2rem 0}
    .chapter-nav{display:flex;justify-content:space-between;margin-top:4rem;padding-top:2rem;border-top:1px solid var(--border);font-family:var(--sans);font-size:0.85rem}
    .chapter-nav a{color:var(--text-light);text-decoration:none;display:flex;flex-direction:column;gap:0.2rem;max-width:45%}
    .chapter-nav a:hover{color:var(--accent)}
    .nav-label{font-size:0.75rem;text-transform:uppercase;letter-spacing:0.05em}
    .nav-title{font-weight:500}
    .next{text-align:right;margin-left:auto}
    .site-footer{border-top:1px solid var(--border);padding:2rem 0;text-align:center;font-family:var(--sans);font-size:0.8rem;color:var(--text-light)}
    .site-footer a{color:var(--accent)}
    .added{border-left:2px solid var(--border);padding-left:1.25rem;margin:1.5rem 0}
    .added-note{font-family:var(--sans);font-size:0.72rem;color:var(--text-light);margin:0}
    @media(max-width:600px){html{font-size:16px}h1{font-size:1.6rem}pre{font-size:0.78rem;padding:1rem}}
  </style>
</head>
<body>
<header class="site-header">
  <div class="site-header-inner">
    <a class="site-title" href="__BASE__/">Offline RL</a>
    <a class="lang-switch" href="__LANG_SWITCH_URL__">__LANG_SWITCH_LABEL__</a>
  </div>
</header>
<main>
'''

TAIL = '''</main>
<nav class="chapter-nav">
__NAV__
</nav>
<footer class="site-footer">
  <div style="max-width:720px;margin:0 auto">
    Offline RL: From Theory to Industrial Practice<br>
    Created and maintained by Artem Zvyagintsev ·
    <a href="https://github.com/corba777/offline-rl-book">GitHub</a><br>
    <span style="font-size:0.75rem;margin-top:0.5rem;display:block">© 2026 Artem Zvyagintsev. Educational notes on offline deep reinforcement learning. <a href="__LICENSE_URL__">__LICENSE__</a>.</span>
  </div>
</footer>
</body>
</html>
'''


def url_to_html(u):
    """Turn /en/chapter1/ into /offline-rl-book/en/chapter1.html"""
    if not u:
        return None
    path = u.strip("/")
    return f"{BASE}/{path}.html" if path else f"{BASE}/"


def parse_front_matter(text):
    """Return (fm_dict, body). Front matter is between first --- and second ---."""
    if not text.strip().startswith("---"):
        return {}, text
    parts = text.split("\n", 1)
    rest = parts[1] if len(parts) > 1 else ""
    match = re.match(r"---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    if not match:
        return {}, text
    fm_str, body = match.group(1), text[match.end() :]
    try:
        fm = yaml.safe_load(fm_str) or {}
    except Exception:
        fm = {}
    return fm, body


def protect_math(body):
    """Replace display and inline $...$ math with placeholders."""
    blocks = []

    def repl_math_fence(m):
        content = m.group(1).strip()
        blocks.append(("display", f"$${content}$$"))
        return f"\n@@MATH{len(blocks)-1}@@\n"

    new_body = re.sub(r"```math\s*\n([\s\S]*?)```", repl_math_fence, body)

    def repl_display(m):
        blocks.append(("display", m.group(0)))
        return f"\n@@MATH{len(blocks)-1}@@\n"

    new_body = re.sub(r"\$\$[\s\S]*?\$\$", repl_display, new_body)

    def repl_inline(m):
        blocks.append(("inline", m.group(0)))
        return f"@@MATH{len(blocks)-1}@@"

    new_body = re.sub(r"(?<!\$)\$(?!\$)([^\$\n]+?)\$(?!\$)", repl_inline, new_body)
    return new_body, blocks


def restore_math(html, blocks):
    """Replace @@MATHi@@ with preserved math (display or inline)."""
    for i, (kind, math) in enumerate(blocks):
        if kind == "display":
            replacement = f'<div class="math-display">{math}</div>'
        else:
            replacement = math
        html = html.replace(f"@@MATH{i}@@", replacement)
    return html


def md_to_html(body):
    """Convert markdown to HTML; preserve display math."""
    body, math_blocks = protect_math(body)
    md = markdown.Markdown(extensions=["extra", "codehilite"])
    html = md.convert(body)
    html = restore_math(html, math_blocks)
    # Ensure code blocks have language for highlight.js (optional)
    return html


def build_nav(prev_chapter, next_chapter):
    """Build chapter nav HTML."""
    prev_a = ""
    next_a = ""
    if prev_chapter and prev_chapter.get("url") and prev_chapter.get("title"):
        u = url_to_html(prev_chapter["url"])
        prev_a = f'<a href="{u}" class="prev"><span class="nav-label">← Previous</span><span class="nav-title">{prev_chapter["title"]}</span></a>'
    if next_chapter and next_chapter.get("url") and next_chapter.get("title"):
        u = url_to_html(next_chapter["url"])
        next_a = f'<a href="{u}" class="next"><span class="nav-label">Next →</span><span class="nav-title">{next_chapter["title"]}</span></a>'
    if not prev_a and not next_a:
        return "<span></span>\n    <span></span>"
    if not prev_a:
        prev_a = "<span></span>"
    return f"{prev_a}\n    {next_a}"


def insert_extras(text, folder, extras):
    """Replace each book-insert marker with the extras' text, framed so that it can carry its own license.
    Reference entries (list items) continue the public list and stay unframed."""
    def sub(m):
        new = (extras / folder / "inserts" / f"{m.group(1)}.md").read_text(encoding="utf-8").strip()
        return new if new.startswith("- ") else f"{ADDED[0]}\n\n{new}\n\n{ADDED[1]}"
    return INSERT.sub(sub, text)


def frame_added(html, lang):
    n = html.count(f"<p>{ADDED[0]}</p>")
    html = html.replace(f"<p>{ADDED[0]}</p>", '<div class="added">')
    html = html.replace(f"<p>{ADDED[1]}</p>", f'<p class="added-note">{NOTE[lang]}</p></div>')
    if ADDED[0] in html or ADDED[1] in html or html.count('<div class="added">') != html.count('class="added-note"'):
        raise SystemExit("an insert was not framed; check the marker lines")
    return html, n


def copy_figures(text, root, extras):
    """Figures of the extras are published next to the public ones."""
    for rel in FIGURE.findall(text):
        dst = root / "figures" / rel
        if (extras / "figures" / rel).exists() and not (dst.exists() and dst.read_bytes() == (extras / "figures" / rel).read_bytes()):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(extras / "figures" / rel, dst)


def convert_file(md_path, out_path, extras=None, extra_chapter=False):
    """Convert one .md file to .html."""
    text = md_path.read_text(encoding="utf-8")
    if INSERT.search(text):
        if extras is None:
            print(f"  {md_path.name}: has book inserts, extras not found; HTML left as is")
            return
        text = insert_extras(text, out_path.parent.name, extras)
    if extras is not None:
        copy_figures(text, out_path.parent.parent, extras)
    if extra_chapter:
        full_edition.check_heading(md_path.name, text)
    else:
        text = full_edition.full_text(text)
    fm, body = parse_front_matter(text)
    title = fm.get("title", "Chapter")
    lang = fm.get("lang", "en")
    if lang == "ru":
        lang_switch_url = url_to_html(fm.get("en_url", "/en/chapter1/"))
        lang_switch_label = "English"
    else:
        lang_switch_url = url_to_html(fm.get("ru_url", "/ru/chapter1/"))
        lang_switch_label = "Русский"
    content, n_added = frame_added(md_to_html(body), lang)
    license_note = FOOT[lang]["chapter" if extra_chapter else "added" if n_added else "public"]
    prev_chapter, next_chapter = fm.get("prev_chapter"), fm.get("next_chapter")
    if not extra_chapter:
        prev_chapter = full_edition.neighbour(md_path.name, lang, -1) or prev_chapter
        next_chapter = full_edition.neighbour(md_path.name, lang, 1) or next_chapter
    nav = build_nav(prev_chapter, next_chapter)
    html = (
        HEAD.replace("__LANG__", lang)
        .replace("__TITLE__", title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        .replace("__BASE__", BASE)
        .replace("__LANG_SWITCH_URL__", (lang_switch_url or f"{BASE}/ru/"))
        .replace("__LANG_SWITCH_LABEL__", lang_switch_label)
        + content
        + TAIL.replace("__NAV__", nav).replace("__LICENSE_URL__", LICENSE_URL).replace("__LICENSE__", license_note)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"  {md_path} -> {out_path}")


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Build the chapter HTML.")
    ap.add_argument("--extras", help="the private extras repository (default: $OFFLINE_RL_BOOK_EXTRAS or ../offline-rl-book-private)")
    ap.add_argument("--no-extras", action="store_true", help="act as if the extras were absent")
    args = ap.parse_args()
    extras = Path(args.extras or os.environ.get("OFFLINE_RL_BOOK_EXTRAS") or root.parent / "offline-rl-book-private")
    if args.extras and not (extras / "book.json").exists():
        ap.error(f"{extras}/book.json not found")
    extras = extras if not args.no_extras and (extras / "book.json").exists() else None
    for folder in ["en", "ru"]:
        md_dir = root / folder
        if not md_dir.is_dir():
            continue
        print(f"{folder}/")
        for name in sorted(md_dir.glob("chapter*.md")) + sorted(md_dir.glob("appendix*.md")):
            md_path = name
            out_path = md_dir / md_path.name.replace(".md", ".html")
            convert_file(md_path, out_path, extras)
        for entry in full_edition.ADDED if extras else []:
            src = extras / folder / entry["file"]
            convert_file(src, md_dir / src.name.replace(".md", ".html"), extras, extra_chapter=True)
    print("Done.")


if __name__ == "__main__":
    main()
