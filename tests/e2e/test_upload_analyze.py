from playwright.sync_api import sync_playwright
import time
import os

SAMPLE = os.path.join('data','raw','real','real_0.wav')

def test_upload_and_analyze():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto('http://127.0.0.1:5000/')
        # set file input
        page.set_input_files('input#fileInput', SAMPLE)
        # choose model
        page.select_option('select#modelSelect', 'cnn')
        # click analyze
        page.click('button#analyzeBtn')
        # wait for resultContent to appear
        page.wait_for_selector('#resultContent', timeout=10000)
        text = page.inner_text('#predictionText')
        assert text.strip() != '-' and len(text) > 0
        browser.close()
