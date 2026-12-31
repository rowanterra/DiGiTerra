"""Record the Penguins example of the Documentation tab (Playwright, 1280x800 webm).

Usage: python scripts/record_penguins_gif.py OUT_DIR [BASE_URL]
BASE_URL defaults to http://127.0.0.1:5000, where the app must be running.
DIGITERRA_CHROMIUM names the Chromium executable.
The script prints FROM and TO, the seconds of the wait during the run that the GIF leaves out.
The GIF in static/docs/penguins_example.gif is the webm without that wait, at 1.5 times real speed, 800x500:
  ffmpeg -i in.webm -vf "fps=25,select='not(between(t,FROM,TO))',setpts=N/25/TB/1.5,fps=20/3,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" penguins_example.gif
"""

import os
import sys
import time

from playwright.sync_api import sync_playwright

CH = os.environ.get("DIGITERRA_CHROMIUM")
OUT = sys.argv[1]
BASE = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:5000"
POINTER = """(()=>{if(document.getElementById('_cur'))return;const d=document.createElement('div');d.id='_cur';
d.style.cssText='position:fixed;z-index:99999;width:18px;height:18px;border-radius:50%;background:rgba(200,60,40,.55);border:2px solid #fff;pointer-events:none;left:-50px;top:-50px;transform:translate(-50%,-50%)';
document.body.appendChild(d);document.addEventListener('mousemove',e=>{d.style.left=e.clientX+'px';d.style.top=e.clientY+'px'},true);
document.addEventListener('mousedown',()=>{d.style.background='rgba(200,60,40,.9)'},true);document.addEventListener('mouseup',()=>{d.style.background='rgba(200,60,40,.55)'},true)})()"""

with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=CH) if CH else pw.chromium.launch()
    ctx = b.new_context(
        viewport={"width": 1280, "height": 800}, record_video_dir=OUT, record_video_size={"width": 1280, "height": 800}
    )
    ctx.add_init_script("window.addEventListener('DOMContentLoaded',()=>{" + POINTER + "})")
    p = ctx.new_page()
    started = time.time()
    p.goto(BASE + "/")
    p.wait_for_timeout(1500)

    def move(loc):
        loc.scroll_into_view_if_needed()
        bb = loc.bounding_box()
        p.mouse.move(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2, steps=14)
        p.wait_for_timeout(400)

    def go(sel, wait=900):
        loc = p.locator(sel).first
        move(loc)
        loc.click()
        p.wait_for_timeout(wait)

    def smooth(y, wait=1600):
        p.evaluate(f"window.scrollTo({{top:{y},behavior:'smooth'}})")
        p.wait_for_timeout(wait)

    go("#tryExampleMenu", 900)
    go("#tryExampleButton", 3000)
    go("#narrativeRail button:has-text('Data Exploration')", 1200)
    go("button[type=submit]:has-text('Evaluate')", 500)
    p.wait_for_selector("#sampleMapImage", state="visible", timeout=60000)
    p.wait_for_timeout(2500)
    move(p.locator("#sampleMapColor"))
    p.select_option("#sampleMapColor", "species")
    p.wait_for_timeout(3500)
    smooth(0, 1400)
    go("#narrativeNext", 3000)  # Model Preprocessing
    go("#narrativeNext", 2500)  # Modeling
    go("#processButton", 500)
    run_started = time.time() - started
    p.wait_for_function(
        "()=>{const e=document.getElementById('ClassifierResultDiv');return e&&!e.classList.contains('hidden')&&e.innerText.length>50}",
        timeout=600000,
    )
    run_ended = time.time() - started
    p.wait_for_timeout(2000)
    smooth(450, 3000)
    smooth(900, 3000)
    smooth(0, 1500)
    go("#narrativeNext", 2000)  # Inference on New Data
    go("#usePenguinRowsButton", 5000)
    smooth(450, 3200)
    smooth(0, 1800)
    print(p.video.path())
    print(f"FROM {run_started + 4:.1f} TO {max(run_started + 4, run_ended - 2):.1f}")
    ctx.close()
    b.close()
