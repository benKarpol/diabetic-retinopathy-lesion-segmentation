from playwright.sync_api import sync_playwright
from pathlib import Path
R=Path(__file__).resolve().parents[2]; O=R/"reproduction/clean_protocol/results_clean/figures"
IMG=str(R/"data/1. Original Images/b. Testing Set/IDRiD_55.jpg")
with sync_playwright() as p:
    b=p.chromium.launch(channel="chrome",headless=True)
    c=b.new_context(viewport={"width":1600,"height":1000},device_scale_factor=2); pg=c.new_page(); pg.set_default_timeout(900000)
    pg.goto("http://127.0.0.1:5050/"); pg.wait_for_load_state("networkidle")
    pg.fill("#username","demo_admin"); pg.screenshot(path=str(O/"ui_01_overview_login.png"))
    pg.check("#isAdmin"); pg.click("#loginBtn"); pg.wait_for_timeout(1500)
    pg.screenshot(path=str(O/"ui_02_training_validation.png"),full_page=True)
    pg.click('button.tab[data-tab="test"]'); pg.wait_for_timeout(500)
    pg.fill("#examDate","2026-01-15"); pg.set_input_files("#newDataFile",IMG); pg.wait_for_timeout(800)
    pg.screenshot(path=str(O/"ui_03_inference_input.png"),full_page=True)
    pg.click("#runTestBtn"); pg.wait_for_selector("#resultCard",state="visible"); pg.wait_for_timeout(4000)
    pg.screenshot(path=str(O/"ui_04_results.png"),full_page=True)
    pg.select_option("#visualModeSelect","mask")
    pg.uncheck("#showAllLayers"); 
    for v in ("optic_disc","microaneurysms","haemorrhages"):
        pg.check(f'.layer-toggle[value="{v}"]')
    for v in ("hard_exudates","soft_exudates"):
        pg.uncheck(f'.layer-toggle[value="{v}"]')
    pg.wait_for_timeout(2500); pg.screenshot(path=str(O/"ui_05_results_layers.png"),full_page=True)
    b.close()
