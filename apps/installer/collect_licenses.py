"""Copy the licence files of every installed package into <prefix>/THIRD_PARTY_LICENSES.

Run by post_install.sh while the extracted conda packages are still in <prefix>/pkgs (the installer removes them
afterwards). Writes one folder per package with its licence files, and README.txt / packages.csv listing name,
version, licence, home page and source address, so that redistributing the installer keeps every copyright and
licence notice and says where the source of the (L)GPL components can be obtained.

Usage: python collect_licenses.py <prefix> [<pkgs dir> <output dir>]   (the last two for testing)
"""

import csv
import json
import shutil
import sys
from pathlib import Path

prefix = Path(sys.argv[1])
pkgs = Path(sys.argv[2]) if len(sys.argv) > 2 else prefix / "pkgs"
out = Path(sys.argv[3]) if len(sys.argv) > 3 else prefix / "THIRD_PARTY_LICENSES"
if out.exists():
    shutil.rmtree(out)
out.mkdir()


def source_url(info: Path) -> str:
    """Source address from the 'source' section of the package recipe (url, or git repository and revision)."""
    try:
        import yaml
    except ImportError:  # pyyaml is part of the installation; keep going without it
        return ""
    for name in ("rendered_recipe.yaml", "meta.yaml", "recipe.yaml"):
        p = info / "recipe" / name
        if not p.exists():
            continue
        try:
            y = yaml.safe_load(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:  # templated recipes may not parse
            continue
        if not isinstance(y, dict):
            continue
        src = y.get("source")
        if src is None and isinstance(y.get("recipe"), dict):
            src = y["recipe"].get("source")
        for s in (src if isinstance(src, list) else [src]):
            if not isinstance(s, dict):
                continue
            url = s.get("url")
            url = url[0] if isinstance(url, list) and url else url
            if isinstance(url, str) and "{" not in url:
                return url
            git = s.get("git") or s.get("git_url")
            if isinstance(git, str):
                rev = s.get("rev") or s.get("tag") or s.get("git_rev") or ""
                return f"{git} ({rev})" if rev and "{" not in str(rev) else git
    return ""


rows = []
for meta in sorted((prefix / "conda-meta").glob("*.json")):
    rec = json.loads(meta.read_text(encoding="utf-8"))
    name, version = rec["name"], rec["version"]
    dist = rec.get("fn", "").removesuffix(".conda").removesuffix(".tar.bz2") or f"{name}-{version}-{rec.get('build', '')}"
    info = pkgs / dist / "info"
    about = {}
    if (info / "about.json").exists():
        about = json.loads((info / "about.json").read_text(encoding="utf-8"))
    files = []
    if (info / "licenses").exists():
        dest = out / f"{name}-{version}"
        shutil.copytree(info / "licenses", dest)
        files = sorted(str(p.relative_to(out)) for p in dest.rglob("*") if p.is_file())
    rows.append({
        "package": name, "version": version, "license": rec.get("license") or about.get("license", ""),
        "home": about.get("home", ""), "source": source_url(info) if info.exists() else "",
        "conda_package": rec.get("url", ""), "license_files": "; ".join(files),
    })

with open(out / "packages.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

missing = [r["package"] for r in rows if not r["license_files"]]
copyleft = [r for r in rows if "GPL" in r["license"].upper()]
lines = [
    "hierscope stand-alone installation: third-party components",
    "",
    "hierscope is free software under the GNU General Public License version 3 or later (see LICENSE in the",
    "installation folder). This installation also contains the open-source components listed in packages.csv,",
    "each under its own licence; the licence files are in the folder of each package. They were installed from",
    "conda-forge (https://conda-forge.org); the conda package of each component (column conda_package) contains",
    "its build recipe, and its source is available at the address in column source or from its home page.",
    "",
    f"Components: {len(rows)}. Under (L)GPL licences, with the address of their source:",
]
lines += [f"  {r['package']} {r['version']} ({r['license']}): {r['source'] or r['home']}" for r in copyleft]
lines += ["", "Main components: Python (PSF licence), napari (BSD-3-Clause), Qt and PySide6 (LGPL-3.0),",
          "NumPy, SciPy, scikit-image, pandas and tifffile (BSD-3-Clause).",
          "The Qt and other LGPL libraries are separate shared libraries in lib/ and can be replaced by the user."]
if missing:
    lines += ["", "Packages without licence files in their conda package (see packages.csv for their licence): "
              + ", ".join(missing)]
(out / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"THIRD_PARTY_LICENSES: {len(rows)} packages, {len(rows) - len(missing)} with licence files")
