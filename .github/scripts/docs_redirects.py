"""Turn the Sphinx build into redirects to the docs on simulusion.co.

The docs moved from GitHub Pages to https://www.simulusion.co/docs, but old
links (papers, posts, the PyPI page of earlier releases) still point at
paramthakkar123.github.io/simulusion. For every page Sphinx builds, this writes
a page at the same path that sends the reader to the same page on the site,
which maps old Sphinx names (trainer_guide, environments/atari, ...) to its own
slugs. Nothing else is published, so GitHub Pages stops serving a stale copy.

    python .github/scripts/docs_redirects.py docs/build/html docs/build/redirects
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

SITE = "https://www.simulusion.co/docs"

# Section ids the old gallery used, by the id the site gives that section.
GALLERY_ANCHORS = {
    "gallery-dreamer": "dreamer",
    "gallery-dreamer-v3": "dreamerv3",
    "gallery-planet": "planet",
    "gallery-diamond": "diamond",
    "gallery-iris": "iris",
    "gallery-genie": "genie",
    "gallery-dit": "dit",
}

# Pages Sphinx generates that the site has no copy of, by where to send them.
# Highlighted source (_modules/...) and the indexes go to the API reference.
OVERRIDES = {
    "genindex": "api-reference",
    "py-modindex": "api-reference",
    "search": "",
    "probing": "evaluation-and-benchmarks",
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Simulusion docs have moved</title>
<meta name="robots" content="noindex">
<link rel="canonical" href="{url}">
<meta http-equiv="refresh" content="0; url={url}">
<script>
var a = {anchors}, h = location.hash.slice(1);
location.replace({target} + (h ? "#" + (a[h] || h) : ""));
</script>
</head>
<body>
<p>The Simulusion docs have moved to <a href="{url}">{url}</a>.</p>
</body>
</html>
"""


def target(rel: Path) -> str:
    """The site URL for a built page's path, such as environments/atari.html."""
    parts = list(rel.with_suffix("").parts)
    if parts[0] == "_modules":
        parts = ["api-reference"]
    elif len(parts) == 1 and parts[0] in OVERRIDES:
        parts = [OVERRIDES[parts[0]]] if OVERRIDES[parts[0]] else []
    elif parts[-1] == "index":
        parts.pop()
    return "/".join([SITE, *parts]) if parts else SITE


def write_redirects(build: Path, out: Path) -> int:
    pages = sorted(p.relative_to(build) for p in build.rglob("*.html"))
    pages = [p for p in pages if p.parts[0] not in {"_static", "_sources", "_images"}]
    for rel in pages:
        url = target(rel)
        anchors = GALLERY_ANCHORS if rel.as_posix() == "gallery.html" else {}
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            PAGE.format(
                url=html.escape(url, quote=True),
                target=json.dumps(url),
                anchors=json.dumps(anchors),
            ),
            encoding="utf-8",
        )
    (out / ".nojekyll").touch()
    return len(pages)


if __name__ == "__main__":
    build_dir, out_dir = (Path(a) for a in sys.argv[1:3])
    print(f"wrote {write_redirects(build_dir, out_dir)} redirects to {out_dir}")
