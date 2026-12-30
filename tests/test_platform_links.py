"""Every "train this in the platform" link names a model the platform trains."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(
    r"https://platform\.simulusion\.co/training/new/\?family=([\w-]+)"
    r"(&utm_source=library&utm_medium=(?:readme|notebook|example))?"
)
# The families of the platform's new-training form (its web/lib/training.ts).
PLATFORM_FAMILIES = {"dreamer-wm", "iris-wm", "diamond-wm", "genie", "vae"}


def _linked() -> dict[str, set[str]]:
    files = [ROOT / "README.md"]
    files += sorted((ROOT / "examples").glob("*.py"))
    files += sorted((ROOT / "notebooks").glob("*.ipynb"))
    found: dict[str, set[str]] = {}
    for path in files:
        links = LINK.findall(path.read_text(encoding="utf-8"))
        # Every link says it came from the library, and from where in it.
        assert all(tag for _, tag in links), path.name
        families = {family for family, _ in links}
        if families:
            found[path.relative_to(ROOT).as_posix()] = families
    return found


def test_links_name_families_the_platform_trains():
    linked = _linked()
    assert "README.md" in linked and "notebooks/dreamer.ipynb" in linked
    for name, families in linked.items():
        assert families <= PLATFORM_FAMILIES, f"{name}: {families - PLATFORM_FAMILIES}"


def test_linked_families_are_run_configs():
    runs = ROOT / "simulusion" / "configs" / "runs"
    for family in PLATFORM_FAMILIES:
        assert (runs / f"{family}.yaml").is_file(), family
