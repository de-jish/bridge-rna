"""Real staging browser checks; run against an already running port 8065."""
import csv
import io
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path('.lavish/upgrade')


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={'width': 1440, 'height': 1100}, accept_downloads=True)
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto('http://localhost:8065/compare')
        page.locator('#bc-search').click()
        page.wait_for_function("document.querySelector('#bc-status').innerText.startsWith('Search within subset:')", timeout=60000)
        page.locator('#bc-selected').click()
        for index in (0, 1):
            page.locator('.dash-dropdown-content [role=option]').nth(index).click()
        page.keyboard.press('Escape')
        page.locator('#bc-compare').click()
        page.wait_for_function("document.querySelector('#bc-status').innerText.startsWith('Compared 1')")
        with page.expect_download() as download:
            page.locator('#bc-save').click()
        saved = json.loads(Path(download.value.path()).read_text())
        assert len(saved['selected_ids']) == 2 and len(saved['comparisons']) == 2
        with page.expect_download() as download:
            page.locator('#bc-csv').click()
        rows = list(csv.DictReader(io.StringIO(Path(download.value.path()).read_text())))
        assert [float(row['comparison_cosine']) for row in rows] == [row['score'] for row in saved['comparisons']]
        page.locator('#bc-comparison .js-plotly-plot').wait_for()
        with page.expect_download() as download:
            page.locator('#bc-comparison .modebar-btn[data-title*="Download"]').click()
        svg = Path(download.value.path()).read_text()
        assert '<svg' in svg
        (OUT/'comparison.svg').write_text(svg)
        page.mouse.move(10, 100)
        page.locator('.plotly-notifier .notifier-close').evaluate_all('(nodes) => nodes.forEach(n => n.click())')
        page.screenshot(path=str(OUT/'staging-desktop.png'), full_page=True)
        page.locator('#bc-queries').click()
        page.locator('.dash-dropdown-content input[type=search]').fill('M25')
        page.locator('.dash-dropdown-content label:has(input[value="OSD-397|M25"])').click()
        page.keyboard.press('Escape')
        page.locator('#bc-compare').click()
        page.wait_for_function("document.querySelector('#bc-status').innerText.includes('OSDR selection changed')")
        page.locator('#bc-search').click()
        page.wait_for_function("document.querySelector('#bc-status').innerText.startsWith('Search within subset:')")
        page.locator('#bc-selected').click()
        for index in (0, 1):
            page.locator('.dash-dropdown-content [role=option]').nth(index).click()
        page.keyboard.press('Escape')
        page.locator('#bc-compare').click()
        page.wait_for_function("document.querySelector('#bc-status').innerText.startsWith('Compared 2')")
        page.wait_for_function("document.querySelector('#bc-comparison table')?.querySelectorAll('tbody tr').length === 4")
        assert page.locator('#bc-comparison details tbody tr').count() == 2
        page.screenshot(path=str(OUT/'staging-multi-study.png'), full_page=True)
        page.locator('#bc-upload input[type=file]').set_input_files({'name':'saved.json','mimeType':'application/json','buffer':json.dumps(saved).encode()})
        page.wait_for_function("document.querySelector('#bc-status').innerText.startsWith('Exact snapshot restored')")
        saved['versions']['data'] = 'different'
        page.locator('#bc-upload input[type=file]').set_input_files({'name':'changed.json','mimeType':'application/json','buffer':json.dumps(saved).encode()})
        page.wait_for_function("document.querySelector('#bc-status').innerText.startsWith('Version mismatch')")
        page.wait_for_function("document.querySelector('#bc-compare').disabled")
        page.locator('#bc-upload input[type=file]').set_input_files({'name':'bad.json','mimeType':'application/json','buffer':b'{}'})
        page.wait_for_function("document.querySelector('#bc-status').innerText.startsWith('Cannot apply analysis:')")
        page.locator('#bc-search').click()
        page.wait_for_function("document.querySelector('#bc-status').innerText.startsWith('Search within subset:')")
        page.locator('#bc-species').click()
        page.locator('.dash-dropdown-content').get_by_text('Human', exact=True).click()
        page.locator('#bc-filter').click()
        page.wait_for_function("document.querySelector('#bc-status').innerText.startsWith('Filter current results: 0 of 5')")
        page.locator('#bc-search').click()
        page.wait_for_function("document.querySelector('#bc-status').innerText.includes('510,709 eligible')")
        page.wait_for_function("document.querySelectorAll('#bc-results tbody tr').length === 5 && document.querySelector('#bc-results').innerText.includes('Homo sapiens')")
        page.set_viewport_size({'width':393,'height':852})
        page.screenshot(path=str(OUT/'staging-narrow.png'), full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1')
        assert not errors, errors
        browser.close()
    print('Passed: selection, real scores, CSV, SVG, exact restore, mismatch, malformed input, both filtering modes, narrow layout; no page errors')


if __name__ == '__main__':
    run()
