'''Export the one-page research poster and the GitHub teaser with Playwright.'''
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'docs' / 'assets'
CSS = '''
html,body {margin:0; padding:0; background:white; print-color-adjust:exact}
body {width:1230px}
#sheet {width:1230px; padding:0 60px 32px; border-top:10px solid #0c7068}
.heading {padding:34px 0 30px}
h1 {font-size:40px}
.authors {margin:18px auto 5px}
#feature .grip:after,#feature .wipe input {display:none}
#feature .grip {box-shadow:none; opacity:.82}
.numbers {display:grid;grid-template-columns:repeat(3,1fr);text-align:center;background:#102f3b;color:#f2fffc;padding:24px 0}
.numbers>div+div {border-left:1px solid #44616b}
.numbers strong {font-size:31px;line-height:1.25;letter-spacing:-.04em}
.numbers b {display:block;font-size:16px;font-weight:500;margin-bottom:7px}
.numbers span {color:#88e0cf}
.numbers small {display:block;font-size:13.5px;color:#cae0e3;margin-top:5px}
.duo {display:grid;grid-template-columns:1fr 1fr;gap:42px;padding:28px 0 27px;border-bottom:1px solid #bacdd1}
h3 {font-size:26px;margin:7px 0 13px}
.duo p,.closing p {font-size:16px;color:#2b4853;line-height:1.46}
.sketch {background:#f4f8f8;margin-top:12px}
.sketch svg {height:194px;font-size:18px}
.method-grid {display:block}
.method-grid>div {padding-left:46px;margin-top:16px;position:relative}
.method-grid b {position:absolute;left:0;font-size:20px;top:0}
.method-grid h4 {margin-bottom:2px;font-size:17.5px}
.method-grid p {font-size:15.5px}
#bars {margin:6px 0 14px}
.row {grid-template-columns:63px 1fr 72px 77px 61px;gap:11px;font-size:15px;min-height:36px}
.row.key {font-size:13px}
.row.avg {margin-top:7px;padding-top:7px}
.point {width:11px;height:11px}
.goods {display:grid;grid-template-columns:1fr 1fr;gap:9px;margin:16px 0 11px}
.goods div {border-top:2px solid var(--accent)}
.goods img {width:100%;margin-top:3px}
.goods strong {font-size:15px;display:block;margin:6px 0 0;color:var(--accent)}
.goods span {font-size:14px}
.duo .short {font-size:15px}
.closing {display:grid;grid-template-columns:1fr 660px;gap:30px;align-items:center;padding:28px 0}
.closing img {width:100%}
.bottom {display:flex;align-items:center;justify-content:space-between;border-top:2px solid #173944;padding-top:18px;font-size:15px}
.bottom img {width:28px;height:28px}
@page {margin:0}
'''
LAYOUT = '''
<article id="sheet">
<div id="topline"></div>
<div id="feature">
<div id="comparison"></div>
<div class="numbers">
<div><b>6D pose recall</b><strong>73.66% <span>→ 85.51%</span></strong><small>5 BOP datasets · ±15% scale · GT masks</small></div>
<div><b>Target completion</b><strong>23.77% <span>→ 70.04%</span></strong><small>20 simulated tasks · 5,120 targets per method</small></div>
<div><b>Successful assemblies</b><strong>11/30 <span>→ 28/30</span></strong><small>Unitree G1 · 3 workpiece sizes</small></div>
</div>
</div>
<div class="duo">
<div><div class="eyebrow">01 &nbsp; / &nbsp; Geometry</div>
<h3>One visible face, two possible depths</h3>
<p>If a 120 mm model matches the front face of a 100 mm object, its center lies 10 mm too far away. The hidden back face is off by 20 mm.</p><div id="diagram"></div></div>
<div><div class="eyebrow">02 &nbsp; / &nbsp; Method</div>
<h3>Calibrate from a single RGB-D view</h3><div id="process"></div></div>
</div>
<div class="duo">
<div><div class="eyebrow">03 &nbsp; / &nbsp; Nominal CAD</div>
<h3>Pose average recall (%)</h3>
<div id="chart-here"></div>
<p class="short">We average over both input scales, 0.85× and 1.15×, using ground-truth visible masks. Both methods use WAPR-12.</p></div>
<div><div class="eyebrow">04 &nbsp; / &nbsp; Generated references</div>
<h3>Depth anchors the scale of RGB meshes</h3>
<p>On TUD-L, calibration raises mean pose recall from 50.51% to 58.48% across four RGB reconstruction settings.</p>
<div class="goods">
<div class="before"><img src="assets/scene-0-before.png"><img src="assets/scene-3-before.png"><strong>WAPR</strong><span>IoU 0.221 · 15.85 mm</span></div>
<div class="after"><img src="assets/scene-0-after.png"><img src="assets/scene-3-after.png"><strong>WAPR + Ours</strong><span>IoU 0.806 · 2.39 mm</span></div>
</div>
<p class="short">Two of four supermarket views. Mean silhouette IoU and median absolute depth residual cover all 62 targets.</p></div>
</div>
<div class="closing">
<div><div class="eyebrow">05 &nbsp; / &nbsp; Physical manipulation</div>
<h3>One CAD model for three sizes</h3><p>The Unitree G1 places each workpiece over a pin. Calibration improves assembly success from 1 to 10 trials at 80% scale and from 0 to 9 at 120%. At nominal size, successes fall from 10 to 9. Each condition has ten trials.</p></div>
<img src="assets/assembly-strip.png"></div>
<div class="bottom"><div class="wordmark"><img src="assets/mark.svg">Calibrate<span>Then</span>Refine</div><span>Correspondence &nbsp; · &nbsp; Yongfang Zhang &nbsp; · &nbsp; <a href="mailto:xautzyf2023@163.com">xautzyf2023@163.com</a></span></div>
</article>
'''

def export():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={'width': 1230, 'height': 2160}, device_scale_factor=2)
        page.goto((ROOT / 'docs' / 'index.html').as_uri())
        page.wait_for_selector('.row.avg')
        page.evaluate('''markup => {
            const sheet = document.createElement('div');
            sheet.innerHTML = markup;
            for (const [target,src] of Object.entries({'#topline':'.heading','#comparison':'.hero','#diagram':'.sketch','#process':'.method-grid','#chart-here':'#bars'})) {
                sheet.querySelector(target).appendChild(document.querySelector(src));
            }
            document.body.replaceChildren(sheet);
            document.querySelector('.middle span').textContent = 'T-LESS · Scene 02 · Frame 209';
        }''',LAYOUT)
        page.add_style_tag(content=CSS)
        page.evaluate("Promise.all([...document.images].map(i=>i.decode()))")
        page.locator('#feature').screenshot(path=ASSETS / 'teaser.png')
        page.locator('#sheet').screenshot(path=ASSETS / 'poster.png')
        page.emulate_media(media='screen')
        height=round(page.locator('#sheet').bounding_box()['height'])+2
        page.pdf(path=ASSETS / 'poster.pdf',print_background=True,width='1230px',height=f'{height}px')
        browser.close()

if __name__ == '__main__':
    export()
