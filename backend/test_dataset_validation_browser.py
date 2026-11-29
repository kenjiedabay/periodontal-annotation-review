"""Browser smoke test using real source images and isolated review records."""
import functools
import json
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / '.runtime'))
from playwright.sync_api import sync_playwright, expect
from app import dataset_validation as d


def test_guided_queue_browser(tmp_path, monkeypatch):
    monkeypatch.setattr(d, 'RECORDS', tmp_path / 'reviews')
    api = FastAPI()
    api.include_router(d.router)
    api.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
    config = uvicorn.Config(api, host='127.0.0.1', port=0, log_level='error')
    sock = config.bind_socket()
    port = sock.getsockname()[1]
    server = uvicorn.Server(config)
    worker = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
    worker.start()
    static = ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(SimpleHTTPRequestHandler, directory=str(ROOT / 'frontend/dist')))
    threading.Thread(target=static.serve_forever, daemon=True).start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(.05)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, channel='msedge')
            page = browser.new_page(viewport={'width': 1440, 'height': 1050})
            errors = []
            page.on('pageerror', lambda e: errors.append(str(e)))
            page.route('http://127.0.0.1:8000/**', lambda route: route.fulfill(response=route.fetch(url=route.request.url.replace(':8000', f':{port}'))))
            url = f'http://127.0.0.1:{static.server_port}/?pilot=dataset-inventory'
            page.goto(url)
            page.get_by_label('Reviewer ID', exact=True).fill('browser-expert')
            page.get_by_role('button', name='Open my queue').click()
            expect(page.get_by_text('0 / 927', exact=True)).to_be_visible()
            page.get_by_role('button', name='Resume next pending case').click()
            expect(page.get_by_label('1. Is the image suitable for this task?')).to_be_enabled(timeout=20000)
            page.get_by_label('1. Is the image suitable for this task?').select_option('suitable')
            page.get_by_label('2. Are annotations on the correct regions?').select_option('correct')
            page.get_by_label('3. Are the annotations accurate?').select_option('acceptable')
            page.get_by_label('4. Are required annotations complete?').select_option('complete')
            page.get_by_role('button', name='Approved', exact=True).click()
            expect(page.get_by_role('status')).to_have_text('Approved · saved')
            page.get_by_role('button', name='Hide annotations').click()
            page.get_by_role('button', name='Zoom in').click()
            shot = ROOT / 'artifacts/guided-validation-preview.png'
            page.screenshot(path=str(shot), full_page=True)
            page.reload()
            page.get_by_role('button', name='Open my queue').click()
            expect(page.get_by_text('1 / 927', exact=True)).to_be_visible()
            page.get_by_label('Dataset', exact=True).select_option('Gingivitis')
            page.get_by_role('button', name='Resume next pending case').click()
            expect(page.get_by_label('1. Is the image suitable for this task?')).to_be_enabled(timeout=20000)
            page.get_by_label('1. Is the image suitable for this task?').select_option('limited')
            page.get_by_label('Notes (optional)').fill('Blinded test note for persistence')
            expect(page.get_by_role('status')).to_have_text('Draft saved', timeout=10000)
            page.get_by_role('button', name='Uncertain', exact=True).click()
            expect(page.get_by_role('status')).to_have_text('Uncertain · saved')
            page.get_by_role('button', name='← Queue', exact=True).click()
            page.get_by_label('Show', exact=True).select_option('uncertain')
            expect(page.locator('.dv-cases > button')).to_have_count(1)
            with page.expect_download() as download:
                page.get_by_role('button', name='Export review records').click()
            exported = json.loads(Path(download.value.path()).read_text())
            assert len([x for x in exported['entries'] if x['latest'] and x['latest']['decision'] != 'draft']) == 2
            assert not errors, errors
            browser.close()
    finally:
        server.should_exit = True
        static.shutdown()
        worker.join(timeout=10)
