"""Write index.html: every chart large, grouped by theme, with its headline, subtitle and note from out/captions.json.

Run from the repository root after the fig_*.py scripts: .venv/bin/python figures/build_gallery.py
The page uses relative paths and no external resources, so it opens straight from disk."""
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
captions = json.loads((HERE / "out/captions.json").read_text(encoding="utf-8"))
order = json.loads((HERE / "gallery_order.json").read_text(encoding="utf-8"))  # theme -> chart names


def anchor(text):
    return text.lower().replace(" ", "-")


sections = []
for theme, names in order.items():
    cards = []
    for name in names:
        c = captions[name]
        # the map pictures' vector files are megabytes of small squares and are not kept in git
        svg_link = "" if name.startswith("map_") else f'<a href="out/{name}.svg">SVG</a>'
        note = f'<p class="note">{html.escape(c["note"])}</p>' if c.get("note") else ""
        cards.append(f"""
    <figure id="{name}">
      <a href="out/{name}.png"><img src="out/{name}.png" alt="{html.escape(c['headline'])}" loading="lazy"></a>
      <figcaption>
        <div class="name">{name}</div>
        <h3>{html.escape(c['headline'])}</h3>
        <p class="subtitle">{html.escape(c['subtitle'] or '')}</p>
        {note}
        <p class="files"><a href="out/{name}.png">PNG</a> {svg_link}</p>
      </figcaption>
    </figure>""")
    sections.append(f"""
  <section id="{anchor(theme)}">
    <h2>{html.escape(theme)}</h2>{''.join(cards)}
  </section>""")

nav = " ".join(f'<a href="#{anchor(theme)}">{html.escape(theme)}</a>' for theme in order)
count = sum(len(names) for names in order.values())

page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>sat2puu charts</title>
<style>
  :root {{ --bg: #f3f4f5; --card: #ffffff; --ink: #1d2226; --ink-2: #5c636a; --line: #e2e5e8; --accent: #25318a; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--ink);
         font: 16px/1.5 "Helvetica Neue", Helvetica, Arial, sans-serif; }}
  header {{ position: sticky; top: 0; z-index: 1; background: rgba(243, 244, 245, 0.94);
           backdrop-filter: blur(6px); border-bottom: 1px solid var(--line); }}
  .bar {{ max-width: 1180px; margin: 0 auto; padding: 14px 28px; display: flex; gap: 28px; align-items: baseline; flex-wrap: wrap; }}
  .bar h1 {{ font-size: 18px; font-weight: 500; margin: 0; }}
  .bar span {{ color: var(--ink-2); font-size: 14px; }}
  nav a {{ color: var(--ink-2); text-decoration: none; margin-right: 18px; font-size: 14px; }}
  nav a:hover {{ color: var(--accent); }}
  main {{ max-width: 1180px; margin: 0 auto; padding: 8px 28px 80px; }}
  h2 {{ font-size: 24px; font-weight: 500; margin: 56px 0 20px; scroll-margin-top: 70px; }}
  figure {{ margin: 0 0 28px; background: var(--card); border-radius: 10px; padding: 28px 32px 22px;
           box-shadow: 0 1px 2px rgba(29, 34, 38, 0.06); scroll-margin-top: 70px; }}
  figure img {{ display: block; max-width: 100%; max-height: 640px; height: auto; margin: 0 auto; }}
  figcaption {{ max-width: 860px; margin: 22px auto 0; border-top: 1px solid var(--line); padding-top: 14px; }}
  .name {{ font: 13px/1.4 ui-monospace, Menlo, monospace; color: var(--ink-2); }}
  h3 {{ font-size: 19px; font-weight: 500; margin: 4px 0 4px; }}
  .subtitle {{ margin: 0 0 8px; color: var(--ink); }}
  .note {{ margin: 0 0 8px; color: var(--ink-2); font-size: 14px; }}
  .files {{ margin: 0; font-size: 14px; }}
  .files a {{ color: var(--accent); margin-right: 14px; text-decoration: none; }}
  .files a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<header>
  <div class="bar">
    <h1>sat2puu charts</h1>
    <span>{count} charts, test set of 46,828 stands</span>
    <nav>{nav}</nav>
  </div>
</header>
<main>{''.join(sections)}
</main>
</body>
</html>
"""
(HERE / "index.html").write_text(page, encoding="utf-8")
print(f"wrote {HERE / 'index.html'}")
