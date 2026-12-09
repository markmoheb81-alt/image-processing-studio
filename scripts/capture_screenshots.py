"""Drives the running Streamlit app with Playwright and saves screenshots."""
import sys
from playwright.sync_api import sync_playwright

URL = "http://localhost:8599"
OUT = "/downloads/ips/screenshots"


def setup(p):
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
    pg = b.new_page(viewport={"width": 1700, "height": 2300})
    return b, pg


def fresh(pg, sample=None):
    pg.goto(URL)
    pg.wait_for_selector("text=Processed", timeout=30000)
    if sample:
        pg.locator('[data-testid="stSelectbox"]').first.click()
        pg.get_by_role("option", name=sample).click()
        pg.wait_for_timeout(800)


def check(pg, label):
    pg.locator(f'label:has-text("{label}")').first.click()
    pg.wait_for_timeout(500)


def radio(pg, label):
    pg.locator(f'label:has-text("{label}")').first.click()
    pg.wait_for_timeout(500)


def select(pg, widget_label, option):
    box = pg.locator('[data-testid="stSelectbox"]', has_text=widget_label).first
    box.click()
    pg.get_by_role("option", name=option, exact=True).click()
    pg.wait_for_timeout(500)


def slider(pg, label, target, idx=0):
    """Focus a slider thumb, jump to its min with Home, then step to target with arrows."""
    box = pg.locator('[data-testid="stSlider"]', has_text=label).first
    th = box.locator('input[type="range"]').nth(idx)
    th.focus()
    cur = float(th.input_value())
    mn = float(th.get_attribute("min"))
    mx = float(th.get_attribute("max"))
    step = float(th.get_attribute("step") or 1)
    n = int(round(abs(target - cur) / step))
    key = "ArrowRight" if target > cur else "ArrowLeft"
    for _ in range(n):
        pg.keyboard.press(key)
    pg.wait_for_timeout(1500)
    return float(th.input_value())


def shot(pg, name):
    pg.wait_for_timeout(900)
    pg.screenshot(path=f"{OUT}/{name}.png")
    print("saved", name)


def main():
    import os
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as p:
        b, pg = setup(p)

        fresh(pg, "astronaut.jpg"); shot(pg, "00_original_side_by_side")

        fresh(pg, "astronaut.jpg")
        check(pg, "Crop"); print(slider(pg, "Crop X range", 20, 0)); print(slider(pg, "Crop X range", 85, 1)); print(slider(pg, "Crop Y range", 5, 0)); print(slider(pg, "Crop Y range", 70, 1))
        shot(pg, "01_geometric_crop")

        fresh(pg, "astronaut.jpg")
        check(pg, "Resize"); print(slider(pg, "Scale", 50)); select(pg, "Interpolation", "Nearest")
        shot(pg, "02_geometric_resize")

        fresh(pg, "astronaut.jpg")
        check(pg, "Rotate"); print(slider(pg, "Rotation angle", 30))
        shot(pg, "03_geometric_rotate")

        fresh(pg, "coffee.jpg"); radio(pg, "Grayscale"); shot(pg, "04_color_grayscale")
        fresh(pg, "coffee.jpg"); radio(pg, "HSV"); shot(pg, "05_color_hsv")

        fresh(pg, "coins.jpg"); radio(pg, "Grayscale"); radio(pg, "Threshold")
        print(slider(pg, "Threshold value", 110))
        shot(pg, "06_threshold_binary")
        select(pg, "Thresholding mode", "Otsu"); shot(pg, "07_threshold_otsu")
        select(pg, "Thresholding mode", "Adaptive Gaussian"); shot(pg, "08_threshold_adaptive")

        fresh(pg, "chelsea.jpg"); check(pg, "Blur"); select(pg, "Blur type", "Gaussian"); print(slider(pg, "Blur kernel size", 15))
        shot(pg, "09_filter_gaussian_blur")
        fresh(pg, "chelsea.jpg"); check(pg, "Sharpen"); print(slider(pg, "Sharpen amount", 2.0)); shot(pg, "10_filter_sharpen")

        fresh(pg, "astronaut.jpg"); radio(pg, "Canny")
        print(slider(pg, "Canny low", 50)); print(slider(pg, "Canny high", 150)); shot(pg, "11_edges_canny")
        print(slider(pg, "Canny low", 150)); print(slider(pg, "Canny high", 220)); shot(pg, "12_edges_canny_high_thresholds")
        fresh(pg, "astronaut.jpg"); radio(pg, "Sobel"); shot(pg, "13_edges_sobel")

        # morphology on an Otsu mask of the coins
        fresh(pg, "coins.jpg"); radio(pg, "Threshold"); select(pg, "Thresholding mode", "Otsu")
        check(pg, "Morphology"); select(pg, "Operation", "Erosion"); print(slider(pg, "Morphology kernel", 7))
        shot(pg, "14_morph_erosion")
        select(pg, "Operation", "Dilation"); shot(pg, "15_morph_dilation")
        select(pg, "Operation", "Closing"); shot(pg, "16_morph_closing")

        # combined pipeline
        fresh(pg, "coins.jpg"); check(pg, "Rotate"); slider(pg, "Rotation angle", -15)
        check(pg, "Blur"); slider(pg, "Blur kernel size", 5); radio(pg, "Canny"); slider(pg, "Canny low", 40); slider(pg, "Canny high", 120)
        check(pg, "Morphology"); select(pg, "Operation", "Dilation"); shot(pg, "17_combined_pipeline")
        b.close()


main()
