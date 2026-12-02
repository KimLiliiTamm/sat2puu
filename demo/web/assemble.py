"""Assemble the static site in dist/: the page of demo/static, the browser layer of demo/web and the
pinned libraries. The data under dist/data/ comes from build_site.py and is left as it is.

    .venv/bin/python -m demo.web.assemble

The page's index.html is the local demo's with two changes: Leaflet and Leaflet-Geoman come from
vendor/ instead of unpkg (the same files: the build checks them against the page's integrity
hashes), and proj4 and boot.js load before the page's own scripts (geotiff.js is loaded by
pipeline.js when the first run needs it). Besides the page, the site gets _headers, 404.html,
robots.txt and licenses.txt, written here.
"""

import base64
import hashlib
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "demo/web"
STATIC = ROOT / "demo/static"
DIST = ROOT / "dist"

PAGE_FILES = ["app.js", "style.css", "viewer.js", "viewer.css"]
WEB_FILES = ["boot.js", "static_api.js", "pipeline.js", "model.js"]

# the page's CDN folders; the same files sit in vendor/ (see vendor/README.md)
CDN = {
    "https://unpkg.com/leaflet@1.9.4/dist/": "vendor/",
    "https://unpkg.com/@geoman-io/leaflet-geoman-free@2.17.0/dist/": "vendor/",
}

# classic scripts the site loads after the libraries and before viewer.js and app.js
SITE_SCRIPTS = ["vendor/proj4.js", "boot.js"]
SITE_URL = "https://sat2puu.osvald.nigola.net/"
DESCRIPTION = ("A neural network that estimates the tree-species composition of Estonian forest stands from "
               "Sentinel-2 satellite images, tested on stands it never saw. Runs in your browser.")


def site_index(html):
    """The page's index.html for the site: libraries from vendor/, then the site's scripts."""
    for cdn, local in CDN.items():
        html = html.replace(cdn, local)
    scripts = "".join(f'<script src="{src}"></script>\n' for src in SITE_SCRIPTS)
    first_page_script = '<script src="viewer.js"></script>'
    assert html.count(first_page_script) == 1, "index.html no longer loads viewer.js as expected"
    html = html.replace(first_page_script, scripts + first_page_script)
    assert "https://" not in re.sub(r"<a [^>]*>", "", html), "index.html still refers to an outside file"
    head = (f'<meta name="description" content="{DESCRIPTION}">\n<link rel="canonical" href="{SITE_URL}">\n'
            f'<meta property="og:type" content="website">\n<meta property="og:title" content="Tree species from Sentinel-2">\n'
            f'<meta property="og:description" content="{DESCRIPTION}">\n<meta property="og:url" content="{SITE_URL}">\n')
    assert html.count("</title>\n") == 1
    html = html.replace("</title>\n", "</title>\n" + head)
    return html


def check_integrity(html):
    """Every integrity hash in index.html matches the copied file it names."""
    checked = 0
    for tag in re.findall(r"<(?:link|script)\b[^>]*>", html, re.S):
        found = re.search(r'(?:href|src)="([^"]+)"', tag)
        integrity = re.search(r'integrity="sha384-([^"]+)"', tag)
        if not integrity:
            continue
        digest = base64.b64encode(hashlib.sha384((DIST / found.group(1)).read_bytes()).digest()).decode()
        assert digest == integrity.group(1), f"{found.group(1)} is not the file the page's integrity hash names"
        checked += 1
    return checked


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copyfile(source, target)


# the page's lines about the two sets that come from a partner's data: the site does not name them
HIDDEN_LINES = [r'^\s*protected: \[.*\n', r'^\s*benchmark: false,\n', r'^\s*blocks: false,\n',
                r'^\s*single\("benchmark".*\n', r'^\s*single\("blocks".*\n']
HIDDEN_WORDS = [('"calibration", "benchmark", "blocks", "young"', '"calibration", "young"'),
                (' benchmark: "benchmark", blocks: "comparison squares",', "")]


def hide_comparison_sets(text):
    """The site's copy of app.js without the switches, badge and words of the benchmark and blocks sets."""
    for pattern in HIDDEN_LINES:
        text, n = re.subn(pattern, "", text, flags=re.M)
        assert n == 1, f"app.js no longer has a line for {pattern}"
    for old, new in HIDDEN_WORDS:
        assert text.count(old) == 1, f"app.js no longer has {old}"
        text = text.replace(old, new)
    return text


# the response headers of Cloudflare Pages: a policy that lets the page talk to the five services it
# uses and nothing else. no-cache: a browser keeps every file but asks whether it changed before using
# it, so a visitor never runs old and new files mixed after a deployment (the file names carry no hash).
# private: without it the nigola.net zone rewrites the header of .js, .css and .bin files to four hours
HEADERS = """/*
  Content-Security-Policy: default-src 'self'; script-src 'self' 'nonce-c2F0MnB1dS1zaXRl' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob: https://tile.openstreetmap.org https://tiles.maps.eox.at https://tiles.maaamet.ee; connect-src 'self' https://gsavalik.envir.ee https://earth-search.aws.element84.com https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com https://e84-earth-search-sentinel-data.s3.amazonaws.com https://e84-earth-search-sentinel-data.s3.dualstack.us-west-2.amazonaws.com https://s3.us-west-2.amazonaws.com https://s3-us-west-2.amazonaws.com; worker-src 'none'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'
  Strict-Transport-Security: max-age=31536000
  Permissions-Policy: camera=(), microphone=(), geolocation=()
  Cache-Control: private, no-cache
"""

NOT_FOUND = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Not found</title></head>
<body style="font-family: sans-serif; margin: 3em"><p>There is nothing at this address. <a href="/">Back to the map</a></p></body></html>
"""

ROBOTS = "User-agent: *\nAllow: /\nDisallow: /data/\n"


def write_extras():
    """_headers, 404.html (so that unknown paths are 404 and not the page), robots.txt and licenses.txt."""
    (DIST / "_headers").write_text(HEADERS, encoding="utf-8")
    (DIST / "404.html").write_text(NOT_FOUND, encoding="utf-8")
    (DIST / "robots.txt").write_text(ROBOTS, encoding="utf-8")
    texts = [(path.stem, path.read_text(encoding="utf-8").strip()) for path in sorted((DIST / "vendor/licenses").glob("*.txt"))]
    (DIST / "licenses.txt").write_text(
        "Licences of the code the site ships (vendor/): the libraries and the code bundled inside them.\n\n"
        + "\n\n".join(f"{'=' * 70}\n{name}\n{'=' * 70}\n\n{text}" for name, text in texts) + "\n", encoding="utf-8")


FORBIDDEN = ["/users/", "/gpfs/", "osvald", "einroos", "kimlilii", "miamelan", "liis"]
# words of the partner's sets (not in the libraries, which use some of them in other senses)
FORBIDDEN_IN_SITE = ["benchmark", "protected", "comparison square"]


def privacy_scan():
    """No local path, name, repository or e-mail address in any text file of dist/ (the libraries in
    vendor/ included, apart from repositories and e-mail addresses: the libraries name their own)."""
    scanned = 0
    for path in sorted(DIST.rglob("*")):
        if not path.is_file() or path.suffix not in {".js", ".css", ".html", ".json", ".md", ".txt"} and path.name != "_headers":
            continue
        text = path.read_text(encoding="utf-8", errors="replace").lower().replace(SITE_URL, "")  # the site's own address names its owner
        found = [word for word in FORBIDDEN if word in text]
        if path.relative_to(DIST).parts[0] != "vendor" and path.name != "licenses.txt":  # the libraries name their own repositories and authors
            found += [word for word in ["github.com/", *FORBIDDEN_IN_SITE] if word in text]
            found += re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
        assert not found, f"{path.relative_to(DIST)} contains {found}"
        scanned += 1
    return scanned


def main():
    missing = [str(WEB / name) for name in [*WEB_FILES, "vendor"] if not (WEB / name).exists()]
    assert not missing, f"missing: {missing}"
    DIST.mkdir(exist_ok=True)
    if (DIST / "vendor").exists():
        shutil.rmtree(DIST / "vendor")  # only what this script writes; dist/data stays

    for name in PAGE_FILES:
        copy(STATIC / name, DIST / name)
    for name in ["app.js", "style.css"]:  # the page calls the baseline "liis" (a person's name): the site says "thesis"
        text = (DIST / name).read_text(encoding="utf-8")
        text = re.sub(r"\bliis\b", "thesis", text)
        (DIST / name).write_text(hide_comparison_sets(text) if name == "app.js" else text, encoding="utf-8")
    for name in WEB_FILES:
        copy(WEB / name, DIST / name)
    copy(WEB / "vendor", DIST / "vendor")
    # the first deployment held data/roles.bin, which showed where the comparison squares are. Cloudflare Pages
    # keeps a removed file reachable at its old address for up to a week in the data centres that served it,
    # so a small file of the same name takes its place. delete these two lines after 2026-12-12
    (DIST / "data/roles.bin").write_bytes(b"removed\n")
    write_extras()
    html = site_index((STATIC / "index.html").read_text(encoding="utf-8"))
    (DIST / "index.html").write_text(html, encoding="utf-8")
    checked = check_integrity(html)

    for src in re.findall(r'(?:href|src)="([^"#:]+)"', html):  # every file index.html names is there
        assert (DIST / src).is_file(), f"index.html names {src}, which is not in dist/"
    files = [path for path in DIST.rglob("*") if path.is_file()]
    largest = max(files, key=lambda path: path.stat().st_size)
    assert len(files) < 20_000 and largest.stat().st_size < 25 * 1024 * 1024, (len(files), largest)
    scanned = privacy_scan()
    print(f"privacy scan: {scanned} text files of dist/ (js, css, html, json) hold no local path, name or repository")
    print(f"dist/: page, {len(WEB_FILES)} site scripts and vendor/ copied, _headers, 404.html, robots.txt, licenses.txt written; index.html rewritten "
          f"({checked} integrity hashes match the copied libraries); {len(files):,} files in all, largest "
          f"{largest.relative_to(DIST)} {largest.stat().st_size / 1024 / 1024:.1f} MiB"
          + ("" if (DIST / "data/meta.json").is_file() else "; dist/data/ is missing: run .venv/bin/python -m demo.web.build_site"))


if __name__ == "__main__":
    main()
