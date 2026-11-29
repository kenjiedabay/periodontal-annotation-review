"""Name-based quiz browser workflow using isolated synthetic records."""
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / '.runtime'))
from playwright.sync_api import sync_playwright, expect

from app import expert_validation as api, local_expert_quiz
from test_expert_validation import assessment, client  # noqa: F401


def choose(page, question, answer):
    page.locator('fieldset', has_text=question).get_by_label(answer, exact=True).check()


def test_name_queue_retry_navigation_and_completion(client, tmp_path, monkeypatch):
    monkeypatch.setattr(local_expert_quiz, 'RECORDS', tmp_path / 'quiz-records')
    perio = [row for row in local_expert_quiz.manifest()['selected'] if row['dataset_code'] == 'perio_kpt']
    first, second = perio[0]['pilot_case_id'], perio[1]['pilot_case_id']
    with TestClient(client.app, client=('127.0.0.1', 12345)) as local:
        identity = local.post('/api/expert-validation/name-session', json={'name': 'Browser Expert'}).json()['reviewer_code']
        base = f'/api/expert-validation/studies/{local_expert_quiz.STUDY_ID}/cases'
        draft = local.post(f'{base}/{first}/reviews',
                           headers={'Authorization': 'Local ' + identity},
                           json={'parent_id': None, 'decision': 'draft', 'assessment': assessment()})
        assert draft.status_code == 201, draft.text
        unavailable = {'quality': 'unusable', 'assessability': 'not_assessable',
                       'uncertainty_reasons': ['Synthetic precompleted browser fixture'], 'comments': '',
                       'teeth': [], 'cej_rule_confirmed': True, 'quiz_answers': {}}
        for row in perio[2:]:
            saved = local.post(f"{base}/{row['pilot_case_id']}/reviews", headers={'Authorization': 'Local ' + identity},
                               json={'parent_id': None, 'decision': 'submitted', 'assessment': unavailable})
            assert saved.status_code == 201, saved.text

    app = FastAPI(); app.include_router(api.router)
    app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
    config = uvicorn.Config(app, host='127.0.0.1', port=0, log_level='error')
    sock = config.bind_socket(); port = sock.getsockname()[1]; server = uvicorn.Server(config)
    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True); thread.start()
    static = ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(SimpleHTTPRequestHandler, directory=str(ROOT / 'frontend/dist')))
    web_thread = threading.Thread(target=static.serve_forever, daemon=True); web_thread.start()
    try:
        for _ in range(100):
            if server.started: break
            time.sleep(.05)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, channel='msedge')
            page = browser.new_page(viewport={'width': 1440, 'height': 1000}); page.set_default_timeout(15000)
            errors = []; page.on('pageerror', lambda error: errors.append(str(error)))
            page.route('http://127.0.0.1:8000/**', lambda route: route.fulfill(response=route.fetch(url=route.request.url.replace(':8000', f':{port}'))))
            page.goto(f'http://127.0.0.1:{static.server_port}/?pilot=expert-validation')
            expect(page.get_by_role('heading', name='Start or resume your validation')).to_be_visible()
            page.get_by_label('Expert name').fill('Browser Expert')
            page.get_by_role('button', name='Open my validation queue').click()
            expect(page.get_by_role('heading', name='My validation queue')).to_be_visible()
            expect(page.get_by_text('Perio-KPT', exact=True)).to_be_visible()
            expect(page.get_by_text('DenPAR', exact=True)).to_be_visible()
            expect(page.get_by_text('BRAR', exact=True)).to_be_visible()
            expect(page.get_by_text('15 remaining', exact=True)).to_be_visible()
            expect(page.get_by_text('Intraoral / MGI', exact=True)).to_be_visible()
            expect(page.get_by_text('20 remaining', exact=True)).to_be_visible()
            page.get_by_role('button', name='Perio-KPT', exact=False).click()
            expect(page.get_by_role('button', name='Resume next pending image')).to_be_visible()
            page.get_by_role('button', name='Resume next pending image').click()
            expect(page.get_by_text('Case 1 of 18')).to_be_visible()
            expect(page.get_by_role('heading', name='Validation checklist')).to_be_visible()
            page.set_viewport_size({'width': 390, 'height': 844})
            expect(page.get_by_role('heading', name='Review periodontal landmarks')).to_be_visible()
            expect(page.get_by_role('button', name='Submit & next')).to_be_visible()
            assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth + 1')
            page.screenshot(path=str(tmp_path / 'active-review-mobile.png'))
            page.set_viewport_size({'width': 1440, 'height': 1000})
            page.get_by_role('button', name='Place mesial CEJ', exact=True).click()
            svg = page.locator('svg[aria-label="Expert annotations"]')
            screen = svg.evaluate('(el) => {const p=new DOMPoint(11, 6).matrixTransform(el.getScreenCTM()); return [p.x,p.y];}')
            page.mouse.click(*screen)
            choose(page, 'tooth identity', 'Correct')
            choose(page, 'CEJ correctly', 'Visible but incorrectly located')
            choose(page, 'alveolar bone crest', 'Correctly identified')
            choose(page, 'root apex', 'Correctly identified')
            choose(page, 'Which surfaces', 'Both mesial and distal')
            choose(page, 'bone-loss measurement', 'Correct')
            choose(page, 'available landmarks', 'Yes')
            page.get_by_label('Optional comments').fill('Retain this answer after failure')
            page.route('**/reviews', lambda route: route.fulfill(status=503, content_type='application/json', body='{"detail":"Synthetic save failure"}'))
            page.get_by_role('button', name='Submit & next').click()
            expect(page.get_by_role('alert')).to_contain_text('Synthetic save failure')
            expect(page.get_by_text('Case 1 of 18')).to_be_visible()
            expect(page.get_by_label('Optional comments')).to_have_value('Retain this answer after failure')
            page.unroute('**/reviews')
            page.get_by_role('button', name='Submit & next').click()
            expect(page.get_by_text('Case 2 of 18')).to_be_visible()
            page.get_by_role('button', name='Previous').click()
            expect(page.get_by_text('Case 1 of 18')).to_be_visible()
            expect(page.get_by_role('button', name='Previous')).to_be_disabled()
            page.get_by_role('button', name='Queue').click()
            page.get_by_role('button', name=second, exact=False).click()
            page.get_by_label('Not assessable', exact=True).last.check()
            page.get_by_label('Reason').last.fill('Synthetic image is not assessable')
            page.get_by_label('I did not use restoration or crown margins as CEJ.').check()
            page.get_by_role('button', name='Submit & next').click()
            expect(page.get_by_text('Category complete')).to_be_visible()
            expect(page.get_by_text('Browser Expert | 18 assigned | 18 reviewed | 0 remaining', exact=True)).to_be_visible()
            page.set_viewport_size({'width': 390, 'height': 844})
            assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth + 1')
            page.screenshot(path=str(tmp_path / 'code-quiz-mobile.png'))
            assert not errors
            browser.close()
    finally:
        server.should_exit = True; thread.join(timeout=10); static.shutdown(); static.server_close(); web_thread.join(timeout=5)
