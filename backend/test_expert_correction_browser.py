"""Real-image editor test; all synthetic expert decisions stay in tmp_path."""
import functools
import io
import json
import sys
import threading
import time
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / '.runtime'))
from playwright.sync_api import sync_playwright, expect
from app import expert_correction as e, dataset_validation as d


def test_correction_editor_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(e, 'RECORDS', tmp_path / 'corrections')
    monkeypatch.setattr(d, 'RECORDS', tmp_path / 'checklists')
    api = FastAPI(); api.include_router(e.router); api.include_router(d.router)
    api.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
    config = uvicorn.Config(api, host='127.0.0.1', port=0, log_level='error')
    sock = config.bind_socket(); port = sock.getsockname()[1]
    server = uvicorn.Server(config)
    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True); thread.start()
    static = ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(SimpleHTTPRequestHandler, directory=str(ROOT / 'frontend/dist')))
    threading.Thread(target=static.serve_forever, daemon=True).start()
    try:
        for _ in range(100):
            if server.started: break
            time.sleep(.05)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, channel='msedge')
            page = browser.new_page(viewport={'width': 1500, 'height': 1100})
            page.set_default_timeout(15000)
            errors = []; page.on('pageerror', lambda error: errors.append(str(error)))
            page.route('http://127.0.0.1:8000/**', lambda route: route.fulfill(response=route.fetch(url=route.request.url.replace(':8000', f':{port}'))))
            page.goto(f'http://127.0.0.1:{static.server_port}/?pilot=dataset-validation')
            page.get_by_label('Reviewer ID', exact=True).fill('browser-correction')
            page.get_by_role('button', name='Open my 10 cases').click()
            expect(page.get_by_text('0 / 10', exact=True)).to_be_visible()
            expect(page.locator('.dv-cases > button')).to_have_count(10)
            page.get_by_role('button', name='Resume next case').click()
            expect(page.get_by_label('Image suitability')).to_be_enabled(timeout=20000)
            page.get_by_label('Image suitability').select_option('suitable')
            page.get_by_role('button', name='Start correcting', exact=True).click()
            case = e.manifest()['entries'][0]['case_id']
            original = e.source_detail(case)['annotations']
            first_point = list(original[0]['points'][0])
            page.get_by_role('button', name='Zoom in').click()
            handle = page.locator('circle[data-vertex="0"]').first
            handle.scroll_into_view_if_needed()
            box = handle.bounding_box()
            scale = page.locator('svg[aria-label="Editable radiograph"]').evaluate('(el) => el.getScreenCTM().a')
            x, y = box['x'] + box['width']/2, box['y'] + box['height']/2
            page.mouse.move(x, y); page.mouse.down(); page.mouse.move(x + 12, y + 8, steps=4); page.mouse.up()
            expect(page.get_by_role('status')).to_have_text('Draft saved', timeout=12000)
            moved = e.records(case, 'browser-correction')[-1]['annotations'][0]['points'][0]
            assert abs(moved[0] - first_point[0] - 12/scale) < .1
            assert abs(moved[1] - first_point[1] - 8/scale) < .1
            page.get_by_role('button', name='Undo last edit').click()
            expect(page.get_by_role('status')).to_have_text('Draft saved', timeout=12000)
            assert e.records(case, 'browser-correction')[-1]['annotations'][0]['points'][0] == first_point
            page.get_by_role('button', name='Fit', exact=True).click()
            # Test an added landmark and a polyline in original-image coordinates.
            svg = page.locator('svg[aria-label="Editable radiograph"]')
            dims = e.source_detail(case)
            def click_original(x, y):
                screen = svg.evaluate('(el, p) => { const q = el.createSVGPoint(); q.x=p[0]; q.y=p[1]; const r=q.matrixTransform(el.getScreenCTM()); return [r.x,r.y]; }', [x,y])
                page.mouse.click(*screen)
            page.get_by_role('button', name='Bone crest', exact=True).click()
            click_original(dims['width']*.45, dims['height']*.45)
            expect(page.get_by_role('status')).to_have_text('Draft saved', timeout=12000)
            page.get_by_role('button', name='Bone line', exact=True).click()
            click_original(dims['width']*.3, dims['height']*.5)
            click_original(dims['width']*.5, dims['height']*.5)
            page.get_by_role('button', name='Finish bone line').click()
            expect(page.get_by_role('status')).to_have_text('Draft saved', timeout=12000)
            marks = e.records(case, 'browser-correction')[-1]['annotations']
            assert len(marks) == len(original) + 2
            # Synthetic FDI assignments are confined to isolated test records.
            for index, item in enumerate(marks):
                page.get_by_label('Annotation', exact=True).select_option(item['annotation_id'])
                if index == 1:
                    page.get_by_label('Visibility / disposition', exact=True).select_option('not_visible')
                    page.get_by_label('Annotation note', exact=True).fill('Synthetic browser test: feature obscured')
                else:
                    page.get_by_label('Tooth FDI number(s)', exact=True).fill('11')
                    page.get_by_label('Surface / scope', exact=True).select_option('whole_tooth' if item['label'] == 'apex' else 'mesial')
                page.get_by_role('button', name='Confirm annotation & next', exact=True).click()
            page.get_by_role('button', name='Review final decision').click()
            page.get_by_role('button', name='Approve corrected annotations', exact=True).click()
            expect(page.get_by_role('status')).to_have_text('Approved · saved', timeout=12000)
            record = e.records(case, 'browser-correction')[-1]
            assert record['annotations'][1]['points'] == []
            assert record['clinical']['diagnosis'] == 'not_available'
            page.screenshot(path=str(ROOT / 'artifacts/expert-correction-preview.png'), full_page=True)
            page.reload()
            page.get_by_role('button', name='Open my 10 cases').click()
            expect(page.get_by_text('1 / 10', exact=True)).to_be_visible()
            with page.expect_download() as download:
                page.get_by_role('button', name='Export approved corrections').click()
            with zipfile.ZipFile(download.value.path()) as archive:
                assert json.loads(archive.read('manifest.json'))['approved_cases'] == 1
                assert json.loads(archive.read('readiness.json'))['disease_detection']['status'] == 'BLOCKED'
            page.locator('.dv-cases > button').first.click()
            expect(page.get_by_role('status')).to_have_text('Approved · saved version loaded')
            page.locator('.ec-steps button').nth(2).click()
            page.locator('.ec-clinical summary').click()
            page.get_by_label('Anonymous patient group', exact=True).fill('fixture-patient')
            page.get_by_label('Anonymous clinician ID', exact=True).fill('fixture-clinician')
            page.get_by_label('Clinical record reference', exact=True).fill('fixture-chart')
            page.get_by_label('Examination date', exact=True).fill('2025-01-01')
            page.get_by_label('Recorded clinical diagnosis').select_option('periodontitis')
            page.get_by_label('Clinician-recorded periodontitis stage').select_option('II')
            for visit_date, cal in [('2025-01-01', '3'), ('2026-01-01', '4')]:
                page.get_by_role('button', name='Add dated measurement').click()
                page.get_by_label('Visit record reference', exact=True).fill('fixture-' + visit_date)
                page.get_by_label('Visit date', exact=True).fill(visit_date)
                page.get_by_label('Tooth FDI', exact=True).fill('11')
                page.get_by_label('Clinical attachment loss (mm)', exact=True).fill(cal)
                page.get_by_role('button', name='Add measurement to record').click()
            page.get_by_role('button', name='Approve corrected annotations').click()
            expect(page.get_by_role('status')).to_have_text('Approved · saved', timeout=12000)
            clinical = e.records(case, 'browser-correction')[-1]['clinical_evidence_status']
            assert clinical['diagnosis'] == 'UNVERIFIED'
            assert clinical['longitudinal_pairs'][0]['cal_change_mm'] == 1
            assert clinical['progression_forecast'] == 'BLOCKED'
            page.get_by_role('button', name='Save & return to batch').click()
            page.get_by_text('Researcher tools and full inventory', exact=True).click()
            page.get_by_role('button', name='Open full dataset inventory').click()
            expect(page.get_by_role('heading', name='Dataset validation', exact=True)).to_be_visible()
            assert not errors, errors
            browser.close()
    finally:
        server.should_exit = True; static.shutdown(); thread.join(timeout=10)
