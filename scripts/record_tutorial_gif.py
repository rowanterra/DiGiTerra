"""Record the mine drainage tutorial video of DiGiTerra (Playwright, 1280x800 webm).

Usage: python scripts/record_tutorial_gif.py DATA_DIR OUT_DIR
DATA_DIR contains AMD_REE_regression_2026-09-27.csv and
AMD_REE_backvalidation_inflow_2026-09-27.csv (not in the repository). The app must
be running on 127.0.0.1:5000. DIGITERRA_CHROMIUM names the Chromium executable.
Convert the webm with ffmpeg, for example
  ffmpeg -i in.webm -vf "setpts=PTS/1.4,fps=6,scale=800:-1,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse" out.gif
"""

import os
import sys

from playwright.sync_api import sync_playwright

CH = os.environ.get("DIGITERRA_CHROMIUM")
D = os.path.join(sys.argv[1], "")
OUT = sys.argv[2]
CURSOR = """(()=>{if(document.getElementById('_cur'))return;const d=document.createElement('div');d.id='_cur';
d.style.cssText='position:fixed;z-index:99999;width:18px;height:18px;border-radius:50%;background:rgba(200,60,40,.55);border:2px solid #fff;pointer-events:none;left:-50px;top:-50px;transform:translate(-50%,-50%)';
document.body.appendChild(d);document.addEventListener('mousemove',e=>{d.style.left=e.clientX+'px';d.style.top=e.clientY+'px'},true);
document.addEventListener('mousedown',()=>{d.style.background='rgba(200,60,40,.9)'},true);document.addEventListener('mouseup',()=>{d.style.background='rgba(200,60,40,.55)'},true)})()"""
CARD = """(html)=>{const d=document.createElement('div');d.id='_card';d.style.cssText='position:fixed;inset:0;z-index:99998;background:rgba(18,46,36,.96);color:#f6f3ee;display:flex;align-items:center;justify-content:center;font-family:Arial,sans-serif;text-align:center;padding:60px;opacity:0;transition:opacity .6s';d.innerHTML='<div style="max-width:900px">'+html+'</div>';document.body.appendChild(d);requestAnimationFrame(()=>d.style.opacity=1)}"""
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path=CH) if CH else pw.chromium.launch()
    ctx = b.new_context(
        viewport={"width": 1280, "height": 800}, record_video_dir=OUT, record_video_size={"width": 1280, "height": 800}
    )
    ctx.add_init_script("window.addEventListener('DOMContentLoaded',()=>{" + CURSOR + "})")
    p = ctx.new_page()
    p.goto("http://127.0.0.1:5000/")
    p.wait_for_timeout(300)
    p.evaluate(
        CARD,
        '<div style="font-size:40px;font-weight:700;margin-bottom:18px">Rare earth elements in mine drainage</div><div style="font-size:22px;line-height:1.5">A DiGiTerra regression run on 838 water samples from published studies of coal mine drainage. The model predicts the log10 sum of the lanthanides from pH, Fe, Mn, SO<sub>4</sub> and Al.</div>',
    )
    p.wait_for_timeout(4500)
    p.evaluate("()=>{const c=document.getElementById('_card');c.style.opacity=0;setTimeout(()=>c.remove(),700)}")
    p.wait_for_timeout(900)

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

    def smooth_to(sel, wait=1600):
        p.evaluate(
            f"(()=>{{const e=document.querySelector({sel!r});const y=e.getBoundingClientRect().top+scrollY-110;window.scrollTo({{top:y,behavior:'smooth'}})}})()"
        )
        p.wait_for_timeout(wait)

    go("#startModelingButton", 1500)
    move(p.locator("#file"))
    p.set_input_files("#file", D + "AMD_REE_regression_2026-09-27.csv")
    p.wait_for_timeout(1200)
    go("#uploadButton button[type=submit]", 3000)
    go("#narrativeRail button:has-text('Data Exploration')", 1200)
    go("button[type=submit]:has-text('Evaluate')", 4500)
    smooth(400, 2600)
    smooth(0, 1400)
    go("#narrativeNext", 3000)  # preprocessing
    go("#narrativeNext", 2500)  # modeling
    go("#processButton", 500)
    p.wait_for_function(
        "()=>{const e=document.getElementById('NumericResultDiv')||document.getElementById('ClassifierResultDiv');return e&&!e.classList.contains('hidden')&&e.innerText.length>50}",
        timeout=600000,
    )
    p.wait_for_timeout(2000)
    smooth(450, 3000)
    smooth(900, 3000)
    smooth(0, 1500)
    go("#narrativeNext", 2000)  # inference
    move(p.locator("#predictFile"))
    p.set_input_files("#predictFile", D + "AMD_REE_backvalidation_inflow_2026-09-27.csv")
    p.wait_for_timeout(1200)
    go("#uploadPredictDFButton button[type=submit]", 5000)
    smooth(450, 3200)
    smooth_to("#inferenceCheck", 5000)
    smooth(0, 1800)
    p.evaluate(
        CARD,
        '<div style="font-size:26px;font-weight:700;margin-bottom:16px">Data sources</div><div style="font-size:19px;line-height:1.6">Water chemistry from Cravotta (2008), Cravotta and Brady (2015), Hedin et al. (2019), McDevitt et al. (2024), Middleton et al. (2024), Schaffer et al. (2024), Terra et al. (2026, under review), and Vass et al. (2019a, 2019b).<br><br>The 36 inflow samples on the Inference page were held out from training.</div>',
    )
    p.wait_for_timeout(6000)
    print(p.video.path())
    ctx.close()
    b.close()
