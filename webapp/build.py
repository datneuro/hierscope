"""Bundle index.src.html, fpr.js and app.js into the single-file web app hierscope_fpr.html (also used by the macOS app)
and refresh the copy inside the napari plugin."""
from pathlib import Path

here = Path(__file__).parent
html = (here / "index.src.html").read_text(encoding="utf-8")
for marker, name in (("/*FPR_JS*/", "fpr.js"), ("/*APP_JS*/", "app.js")):
    assert marker in html, marker
    html = html.replace(marker, (here / name).read_text(encoding="utf-8").replace("</script", "<\\/script"))
for out in (here / "hierscope_fpr.html",
            here.parent / "apps" / "napari" / "src" / "napari_hierscope" / "resources" / "hierscope_fpr.html"):
    out.write_text(html, encoding="utf-8")
    print("wrote", out, len(html), "characters")
