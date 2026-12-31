import http.server
import threading
from functools import partial
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"
# paper/blog.sty looks for figures/fig-NAME.png, NAME being the first entry of the \webfigure spec
SHOTS = {"fig-quest": ".lead-split", "fig-examples": "#tbl-examples", "fig-viewer": "#fig-viewer",
         "fig-extrap": "#fig-extrap", "fig-dpo": "#fig-dpo", "fig-dpo-samples": "#dpo-samples",
         "fig-anagram": "#fig-anagram", "fig-methods": "#fig-methods"}

class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


handler = partial(Quiet, directory=str(ROOT / "docs"))
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
OUT.mkdir(parents=True, exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=2)
    page.goto(f"http://127.0.0.1:{server.server_port}/index.html", wait_until="networkidle")
    page.wait_for_timeout(1500)
    for name, selector in SHOTS.items():
        page.locator(selector).first.screenshot(path=OUT / f"{name}.png")
        print("wrote", (OUT / f"{name}.png").relative_to(ROOT))
    browser.close()
server.shutdown()
