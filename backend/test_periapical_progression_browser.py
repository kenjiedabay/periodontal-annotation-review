"""Original UI + automatic experimental scenarios using synthetic workflow fixtures."""
import functools
import base64
import io
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import socket
import threading
import time

from fastapi import FastAPI
from PIL import Image, ImageDraw
import pytest
import uvicorn

from app.rbl_scenarios.api import router as numerical_router
from app.rbl_scenarios.overlays import router as overlay_router

pw = pytest.importorskip('playwright.sync_api')
ROOT = Path(__file__).resolve().parents[1]


def fixture_review(missing=False):
    teeth = []
    for identity, marks, box in [
        ('1', {'cej': [80, 60], 'crest': [90, 100], 'apex': [80, 220]}, [40, 30, 140, 280]),
        ('2', {'cej': [220, 60], 'crest': [210, 100], 'apex': [220, 220]}, [160, 60, 290, 350]),
    ]:
        teeth.append({'tooth_id': identity, 'bbox': box, 'crop_box': box,
                      'status': 'not_assessable' if missing else 'measured', 'model_version': 'fixture',
                      'reason': 'missing_apex_landmarks' if missing else None,
                      'root_length_unit': 'pixels',
                      'surfaces': [] if missing else [{'surface_id': 'surface-1', 'landmarks': marks, 'rbl_percent': 25,
                          'root_length_pixels': 160, 'confidence': .9,
                          'review_status': 'automatic_gates_passed', 'landmark_reliability': 'acceptable'}]})
    native = [{'instance_id': int(t['tooth_id']), 'bbox': t['bbox'], 'landmarks': [], 'expanded_bbox': None,
               'root_class': 'unknown', 'direct_rbl': {'mesial': {'status': 'unavailable'}, 'distal': {'status': 'unavailable'}},
               'measurements': {}, 'radiographic_periodontal_guess': {'category': None, 'status': 'not_assessable'}} for t in teeth]
    masks = []
    for x, y0, y1 in [(80, 30, 235), (220, 30, 235)]:
        mask = Image.new('RGBA', (320, 440)); ImageDraw.Draw(mask).rectangle([x - 6, y0, x + 4, y1], fill=(255,255,255,255))
        stream = io.BytesIO(); mask.save(stream, format='PNG')
        masks.append('data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode())
    return {'image_id': 'fixture-radiograph', 'task': 'unified_research_annotation_review',
            'full_image_anatomy': {'model_status': 'unavailable'},
            'connected_perio_kpt': {'image_id': 'fixture-radiograph', 'width': 320, 'height': 440,
                'model_status': 'available', 'detector_status': 'available', 'rbl_model_status': 'unavailable',
                'detector_version': 'fixture', 'landmark_model_version': 'fixture', 'rbl_model_version': 'missing-fixture',
                'instances': native, 'limitations': ['Synthetic software fixture'], 'disclaimer': 'Synthetic software fixture only',
                'overall_rbl': {'status': 'not_assessable', 'overall_rbl_percent': None, 'category': None, 'best_guess_category': None,
                                'included_surface_count': 0, 'possible_surface_count': 4}},
            'localized_rbl': {'image_id': 'fixture-radiograph', 'model_status': 'available', 'device': 'cpu',
                             'model_version': 'LocalizedUNetV2_epoch15', 'detected_tooth_count': 2, 'processed_crop_count': 2,
                             'measured_tooth_count': 0 if missing else 2, 'valid_surface_count': 0 if missing else 2,
                             'rejected_tooth_count': 2 if missing else 0, 'teeth': teeth, 'tooth_protection_mask_urls': masks,
                             'contour_review': {'status':'review_required','bone_line_model_status':'unavailable','requires_individual_review':True,
                                'limitation':'Synthetic workflow fixture only',
                                'proposals': [] if missing else [{'contour_id':'gap-1-2','source':'image_guided_proposal','review_status':'needs_review',
                                    'surface_refs':[{'tooth_id':'1','surface_id':'surface-1'},{'tooth_id':'2','surface_id':'surface-1'}],
                                    'mask_indices':[0,1],'points':[[86+i,100+5*__import__('math').sin(i/127*__import__('math').pi)] for i in range(128)],
                                    'evidence':{'supported_fraction':1,'median_directional_gradient':10,'median_contrast':20,'method':'synthetic_fixture','bone_line_hint_used':False}}]}}}


@pytest.fixture
def workspace(tmp_path):
    if not (ROOT / 'frontend/dist/index.html').is_file(): pytest.skip('Build frontend first')
    app = FastAPI(); app.include_router(numerical_router); app.include_router(overlay_router)
    sock = socket.socket(); sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level='error'))
    thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True); thread.start()
    web = ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(SimpleHTTPRequestHandler, directory=str(ROOT / 'frontend/dist')))
    threading.Thread(target=web.serve_forever, daemon=True).start()
    for _ in range(100):
        if server.started: break
        time.sleep(.05)
    image = tmp_path / 'fixture-radiograph.png'; Image.new('L', (320, 440), 130).save(image)
    with pw.sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 1100}); page.set_default_timeout(12000)
        state = {'missing': False, 'missing_masks': False, 'missing_contours': False, 'upper': False, 'requests': [], 'errors': [], 'contour_requests': []}
        page.on('pageerror', lambda e: state['errors'].append(str(e)))
        def proxy(route):
            path = route.request.url.split('8000', 1)[1]
            if path.startswith('/analysis/rbl-scenarios'):
                if path.startswith('/analysis/rbl-scenarios/contours'):
                    state['contour_requests'].append(path)
                    route.fulfill(json=fixture_review()['localized_rbl']['contour_review'], headers={'access-control-allow-origin': '*'}); return
                if route.request.method == 'POST': state['requests'].append(route.request.post_data_json)
                response = route.fetch(url=f'http://127.0.0.1:{port}{path}')
                route.fulfill(response=response, headers={**response.headers, 'access-control-allow-origin': '*'}); return
            if path.startswith('/api/image-intake/validate'): data = {'valid': True, 'modality': 'periapical'}
            elif path.endswith('/history'): data = {'records': [], 'review_state': {'image_id': 'fixture-radiograph', 'mode': 'ai_assisted', 'revealed': True}}
            elif path.startswith('/analysis/unified-model-review'):
                data = fixture_review(state['missing'])
                if state['upper']:
                    batch=data['localized_rbl']
                    for tooth in batch['teeth']:
                        for surface in tooth['surfaces']:
                            surface['landmarks']={k:[p[0],439-p[1]] for k,p in surface['landmarks'].items()}
                    for contour in batch['contour_review']['proposals']:
                        contour['points']=[[p[0],439-p[1]] for p in contour['points']]
                    for i,url in enumerate(batch['tooth_protection_mask_urls']):
                        im=Image.open(io.BytesIO(base64.b64decode(url.split(',')[1]))).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                        stream=io.BytesIO();im.save(stream,format='PNG');batch['tooth_protection_mask_urls'][i]='data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()
                if state['missing_masks']: data['localized_rbl']['tooth_protection_mask_urls'] = []
                if state['missing_contours']: data['localized_rbl'].pop('contour_review', None)
            elif path.startswith('/api/stage2c/queue'): data = {'entries': []}
            else: data = {'image_id': 'fixture-radiograph'}
            route.fulfill(json=data, headers={'access-control-allow-origin': '*'})
        page.route('http://127.0.0.1:8000/**', proxy)
        try: yield page, state, f'http://127.0.0.1:{web.server_port}/?pilot=upload-testing', image
        finally:
            browser.close(); server.should_exit = True; thread.join(timeout=5); web.shutdown(); web.server_close(); sock.close()


def upload(page, url, image):
    page.goto(url); page.locator('input[type=file]').first.set_input_files(str(image))
    page.get_by_role('heading', name='Clinical output', level=2).wait_for()


def card(page, month=60):
    return page.locator(f'[data-timeline-month="{month}"]')

def regions(page, scenario='untreated', month=60):
    scope = card(page, month) if scenario == 'untreated' else page.locator(f'[data-treated-month="{month}"]')
    return scope.locator(f'[data-scenario={scenario}] [data-level=future-region]')
def baselines(page, scenario='untreated', month=60):
    scope = card(page, month) if scenario == 'untreated' else page.locator(f'[data-treated-month="{month}"]')
    return scope.locator(f'[data-scenario={scenario}] [data-level=baseline]')
def row(page):
    return page.locator('.co-row').filter(has=page.get_by_role('heading',name='Estimated Periodontal Progression Without Treatment',exact=True))
def confirm_contour(page):
    page.get_by_label('Contour reviewer ID',exact=True).fill('software-test-not-dentist')
    page.get_by_role('button',name='Confirm bone contour',exact=True).click()
    pw.expect(baselines(page)).to_have_count(1)

def test_original_panels_show_automatic_experimental_contours_without_confirmation(workspace):
    page,state,url,image=workspace;upload(page,url,image)
    pw.expect(card(page).locator('[data-metric=simulated]')).to_have_text('28.13%')
    pw.expect(baselines(page)).to_have_count(1);pw.expect(regions(page)).to_have_count(1)
    pw.expect(row(page)).to_contain_text('experimental and unverified')
    pw.expect(regions(page)).to_have_attribute('data-verification','experimental_unverified')
    assert baselines(page).get_attribute('stroke-dasharray') is None
    pw.expect(baselines(page,'treated')).to_have_count(1);pw.expect(regions(page,'treated')).to_have_count(0)
    for title in ['Estimated Periodontal Progression Without Treatment','Estimated Periodontal Progression With Treatment']:
        assert page.get_by_role('heading',name=title,exact=True).count()==1
    assert page.get_by_role('slider',name='Treated follow-up duration in months').count()==0
    assert page.locator('.pl-progression-radiograph line,.pl-progression-radiograph [data-level=projected]').count()==0
    backgrounds=page.locator('.pl-progression-radiograph svg > image').evaluate_all('(es)=>es.map(e=>e.getAttribute("href"))')
    assert len(backgrounds)==9 and len(set(backgrounds))==1
    assert not state['errors']


def test_inline_confirmation_is_optional_and_only_changes_verification_state(workspace):
    page,state,url,image=workspace;upload(page,url,image)
    proposals=baselines(page)
    pw.expect(proposals).to_have_count(1)
    assert proposals.get_attribute('stroke') == '#2ee6a6'
    assert proposals.get_attribute('stroke-dasharray') is None
    pw.expect(regions(page)).to_have_count(1)
    before=regions(page).get_attribute('points')
    page.get_by_text('Optional contour verification',exact=True).click()
    page.get_by_label('Progression contour reviewer ID',exact=True).fill('software-test-not-expert')
    page.get_by_role('button',name='Confirm displayed contour',exact=True).click()
    pw.expect(baselines(page)).to_have_count(1)
    pw.expect(regions(page)).to_have_count(1)
    pw.expect(regions(page)).to_have_attribute('data-verification','reviewer_confirmed')
    assert regions(page).get_attribute('points')==before
    assert not state['errors']


def test_missing_legacy_proposals_are_automatically_traced_once_for_all_timelines(workspace):
    page,state,url,image=workspace;state['missing_contours']=True;upload(page,url,image)
    pw.expect(baselines(page)).to_have_count(1)
    pw.expect(regions(page)).to_have_count(1)
    assert len(state['contour_requests']) == 1
    for month in [12,24,36,60]:
        pw.expect(page.locator(f'[data-treated-month="{month}"] [data-metric=remaining]')).to_have_text('25.00%')
        pw.expect(card(page).locator('[data-metric=simulated]')).to_have_text('28.13%')
        pw.expect(regions(page, 'treated')).to_have_count(0)
    assert len(state['contour_requests']) == 1
    assert not state['errors']


def test_invalid_root_assumptions_are_explained_and_never_sent_to_progression_api(workspace):
    page,state,url,image=workspace;upload(page,url,image);confirm_contour(page)
    root=page.get_by_label('Assumed root length for simulation (mm)',exact=True)
    pw.expect(root).to_have_value('13'); assert root.get_attribute('min')=='8'; assert root.get_attribute('max')=='25'
    count=len(state['requests'])
    for invalid in ['1','7.9','25.1']:
        root.fill(invalid)
        pw.expect(page.get_by_role('alert').filter(has_text='between 8 and 25')).to_be_visible()
        pw.expect(regions(page)).to_have_count(0)
        pw.expect(baselines(page)).to_have_count(1)
    assert len(state['requests']) == count
    root.fill('13');pw.expect(regions(page)).to_have_count(1)
    assert not state['errors']

def test_four_independent_timelines_keep_baseline_and_use_existing_rates(workspace):
    page,state,url,image=workspace;upload(page,url,image)
    pw.expect(page.locator('.pl-untreated-timeline .pl-timeline-card')).to_have_count(4)
    pw.expect(regions(page)).to_have_count(1)
    calls=len(state['requests']);area=0;baseline=baselines(page).get_attribute('points')
    for month,percent,additional in [(12,'25.63','0.63'),(24,'26.25','1.25'),(36,'26.88','1.88'),(60,'28.13','3.13')]:
        tile=card(page,month)
        pw.expect(tile.get_by_role('heading',name=f'{month} Months ({month//12} {"Year" if month==12 else "Years"})',exact=True)).to_be_visible()
        pw.expect(tile.locator('[data-metric=baseline]')).to_have_text('25.00%')
        pw.expect(tile.locator('[data-metric=simulated]')).to_have_text(percent+'%')
        pw.expect(tile.locator('[data-metric=additional]')).to_have_text('+'+additional+' pp')
        assert baselines(page,month=month).get_attribute('points')==baseline
        polygon=regions(page,month=month);pw.expect(polygon).to_have_count(1)
        n=int(polygon.get_attribute('data-top-count'));assert n==128
        assert polygon.get_attribute('points').split()[:n]==baseline.split()
        current=float(polygon.get_attribute('data-area-pixels'));assert current>area;area=current
        assert len(state['requests'])==calls
    assert area>500
    # The treated cards cannot change any untreated timeline.
    geometry=page.locator('.pl-untreated-timeline .pl-timeline-card polygon').evaluate_all('(es)=>es.map(e=>e.getAttribute("points"))')
    for month in [12,24,36,60]:
        pw.expect(page.locator(f'[data-treated-month="{month}"] [data-metric=remaining]')).to_have_text('25.00%')
        pw.expect(regions(page,'treated')).to_have_count(0)
        assert page.locator('.pl-untreated-timeline .pl-timeline-card polygon').evaluate_all('(es)=>es.map(e=>e.getAttribute("points"))')==geometry
    assert len(state['requests'])==calls
    assert not state['errors']


def test_timeline_layout_is_four_columns_on_desktop_and_two_on_smaller_screens(workspace):
    page,state,url,image=workspace;upload(page,url,image)
    for width,columns in [(1440,4),(900,2),(390,2)]:
        page.set_viewport_size({'width':width,'height':1100})
        boxes=page.locator('.pl-untreated-timeline .pl-timeline-card').evaluate_all('(es)=>es.map(e=>{const r=e.getBoundingClientRect();return {x:r.x,y:r.y,w:r.width}})')
        assert len(set(round(b['y']) for b in boxes))==4//columns
        assert max(b['w'] for b in boxes)-min(b['w'] for b in boxes)<1
        frames=page.locator('.pl-untreated-timeline .pl-timeline-card .co-frame').evaluate_all('(es)=>es.map(e=>{const r=e.getBoundingClientRect();return [r.width,r.height]})')
        assert max(w for w,h in frames)-min(w for w,h in frames)<1
        assert max(h for w,h in frames)-min(h for w,h in frames)<1
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    assert not state['errors']


def test_landmark_edit_invalidates_its_contour_and_reconfirmation_is_explicit(workspace):
    page,state,url,image=workspace;upload(page,url,image);confirm_contour(page)
    pw.expect(regions(page)).to_have_count(1)
    canvas=page.locator('svg.pl-landmark-editor');canvas.scroll_into_view_if_needed()
    def screen(x,y):return canvas.evaluate('(s,p)=>{const q=new DOMPoint(...p).matrixTransform(s.getScreenCTM());return {x:q.x,y:q.y}}',[x,y])
    a,b=screen(90,100),screen(90,110)
    page.mouse.move(**a);page.mouse.down();page.mouse.move(**b);page.mouse.up()
    pw.expect(regions(page)).to_have_count(0)
    page.get_by_text('Landmark correction and manual crop fallback',exact=True).click()
    page.get_by_label('Reviewer ID',exact=True).fill('software-test')
    page.get_by_role('button',name='Confirm corrected landmarks',exact=True).click()
    pw.expect(card(page).locator('[data-metric=simulated]')).to_have_text('34.38%')
    pw.expect(regions(page)).to_have_count(1)
    pw.expect(regions(page)).to_have_attribute('data-verification','experimental_unverified')
    confirm_contour(page);pw.expect(regions(page)).to_have_count(1)
    for tooth in ['2','1']:
        page.get_by_label('Choose tooth for progression landmark review',exact=True).select_option(tooth)
        pw.expect(regions(page)).to_have_count(1)
    assert not state['errors']

def test_rejecting_contour_does_not_remove_valid_numeric_rbl(workspace):
    page,state,url,image=workspace;upload(page,url,image)
    page.get_by_label('Contour reviewer ID',exact=True).fill('software-test')
    page.get_by_role('button',name='Reject bone contour',exact=True).click()
    assert regions(page).count()==0
    pw.expect(card(page).locator('[data-metric=simulated]')).to_have_text('28.13%')
    pw.expect(page.locator('.pl-contour-review')).to_contain_text('Contour status: rejected')
    assert not state['errors']

def test_original_comparison_full_image_and_export_include_provenance(workspace,tmp_path):
    page,state,url,image=workspace;upload(page,url,image);confirm_contour(page)
    pw.expect(regions(page)).to_have_count(1)
    page.get_by_label('Show Landmarks',exact=True).check()
    assert page.locator('[data-scenario=untreated] circle').count()==24
    page.get_by_label('Show Landmarks',exact=True).uncheck()
    assert page.locator('[data-scenario=untreated] circle').count()==0
    page.get_by_text('Original radiograph for comparison',exact=True).click()
    page.locator('.pl-progression-radiograph').first.get_by_role('button',name='View full image',exact=True).click()
    dialog=page.get_by_role('dialog');pw.expect(dialog).to_be_visible()
    assert dialog.locator('polygon').count()==1
    ids=page.locator('.pl-progression-radiograph mask').evaluate_all('(es)=>es.map(e=>e.id)')
    assert len(ids)==len(set(ids))
    dialog.get_by_role('button',name='Close full image').click()
    with page.expect_download() as d:page.get_by_role('button',name='Export experimental progression JSON',exact=True).click()
    path=tmp_path/'contours.json';d.value.save_as(path)
    import json
    data=json.loads(path.read_text());v=data['radiographic_visualization']
    assert not v['image_pixels_modified'] and not v['synthetic_image_generated']
    assert v['contours'][0]['review_status']=='reviewer_confirmed'
    assert v['contours'][0]['source']=='image_guided_proposal'
    assert 'halfWidthRootFraction' not in v
    assert [t['follow_up_months'] for t in data['untreated_timeline']]==[12,24,36,60]
    assert [t['surfaces'][0]['untreated']['rbl_percent'] for t in data['untreated_timeline']]==[25.63,26.25,26.88,28.13]
    assert not state['errors']

def test_missing_masks_and_landmarks_are_not_replaced_with_invented_boundaries(workspace):
    page,state,url,image=workspace;state['missing_masks']=True;upload(page,url,image);confirm_contour(page)
    pw.expect(regions(page)).to_have_count(0)
    pw.expect(row(page)).to_contain_text('red regions are withheld')
    pw.expect(card(page).locator('[data-metric=simulated]')).to_have_text('28.13%')
    assert not state['errors']

def test_missing_apex_cannot_create_contour_from_manually_placed_measurement(workspace):
    page,state,url,image=workspace;state['missing']=True;upload(page,url,image)
    page.get_by_text(re.compile('Not assessable: missing apex landmarks')).wait_for()
    assert regions(page).count()==baselines(page).count()==0
    pw.expect(page.locator('.pl-contour-review')).to_contain_text('Complete CEJ, crest and apex landmarks')
    assert not state['errors']

def test_red_region_excludes_tooth_pixels_and_is_continuous_across_gap(workspace):
    page,state,url,image=workspace;upload(page,url,image);confirm_contour(page)
    pw.expect(regions(page)).to_have_count(1)
    check=card(page).locator('.pl-progression-radiograph svg').evaluate('''async svg=>{
      const raster=async src=>{const im=new Image();im.src=src;await im.decode();const c=document.createElement('canvas');c.width=320;c.height=440;const x=c.getContext('2d');x.drawImage(im,0,0);return {c,data:x.getImageData(0,0,320,440).data}};
      const original=await raster(svg.querySelector(':scope > image').getAttribute('href'));
      const clone=svg.cloneNode(true);clone.setAttribute('xmlns','http://www.w3.org/2000/svg');clone.setAttribute('width','320');clone.setAttribute('height','440');
      clone.querySelector(':scope > image').setAttribute('href',original.c.toDataURL());clone.querySelectorAll('[data-level=baseline]').forEach(e=>e.remove());
      const rendered=await raster('data:image/svg+xml;base64,'+btoa(new XMLSerializer().serializeToString(clone)));
      let changed=0,protectedChanged=0;const columns=new Set();
      for(let y=0;y<440;y++)for(let x=0;x<320;x++){const i=(y*320+x)*4;if(rendered.data[i]===original.data[i]&&rendered.data[i+1]===original.data[i+1])continue;changed++;columns.add(x);
        if((x>=74&&x<=84&&y>=30&&y<=235)||(x>=214&&x<=224&&y>=30&&y<=235))protectedChanged++;
      }
      return {changed,protectedChanged,columns:[...columns]};
    }''')
    assert check['changed']>400 and check['protectedChanged']==0
    assert all(x in check['columns'] for x in range(87,212))
    assert not state['errors']


def test_optional_severity_targets_render_matching_depths_without_changing_timelines(workspace):
    page,state,url,image=workspace;upload(page,url,image)
    pw.expect(regions(page)).to_have_count(1)
    timeline=page.locator('.pl-untreated-timeline')
    geometry=timeline.locator('polygon').evaluate_all('(es)=>es.map(e=>e.getAttribute("points"))')
    assert page.locator('[data-severity-target]').count()==0
    page.locator('.pl-advanced-scenario > summary').click()
    advanced=page.get_by_role('region',name='Advanced hypothetical severity demonstration')
    pw.expect(advanced).to_contain_text('not outcomes at 12, 24, 36 or 60 months')
    baseline=baselines(page).get_attribute('points');area=0
    for target in [40,60,80,95]:
        tile=advanced.locator(f'[data-severity-target="{target}"]')
        polygon=tile.locator('[data-level=future-region]');pw.expect(polygon).to_have_count(1)
        pw.expect(tile.locator('[data-metric=rendered-severity]')).to_have_text(f'{target:.2f}%')
        rendered=polygon.evaluate('(e)=>JSON.parse(e.dataset.renderedRbl)')
        assert all(abs(v-target)<1e-7 for v in rendered)
        current=float(polygon.get_attribute('data-area-pixels'));assert current>area;area=current
        assert tile.locator('[data-level=baseline]').get_attribute('points')==baseline
        assert tile.locator('circle').count()==0
        assert tile.locator('svg > image').get_attribute('href')==card(page).locator('svg > image').get_attribute('href')
    assert timeline.locator('polygon').evaluate_all('(es)=>es.map(e=>e.getAttribute("points"))')==geometry
    page.get_by_label('Show Landmarks',exact=True).check()
    assert advanced.locator('circle').count()==24
    page.get_by_label('Show Landmarks',exact=True).uncheck()
    assert advanced.locator('circle').count()==0
    page.locator('.pl-advanced-scenario > summary').click()
    pw.expect(page.locator('[data-severity-target]')).to_have_count(0)
    assert not state['errors']


def test_advanced_upper_root_polygons_extend_upwards_to_the_matching_target(workspace):
    page,state,url,image=workspace;state['upper']=True;upload(page,url,image)
    page.locator('.pl-advanced-scenario > summary').click()
    tile=page.locator('[data-severity-target="95"]')
    polygon=tile.locator('[data-level=future-region]');pw.expect(polygon).to_have_count(1)
    pw.expect(tile.locator('[data-metric=rendered-severity]')).to_have_text('95.00%')
    points=polygon.get_attribute('points').split();ys=[float(p.split(',')[1]) for p in points]
    assert min(ys)<230 and max(ys)<=340.001
    assert not state['errors']


def test_advanced_missing_anatomy_stays_withheld_instead_of_claiming_target_depth(workspace):
    page,state,url,image=workspace;state['missing']=True;upload(page,url,image)
    page.locator('.pl-advanced-scenario > summary').click()
    advanced=page.get_by_role('region',name='Advanced hypothetical severity demonstration')
    pw.expect(advanced.locator('[data-severity-target]')).to_have_count(4)
    assert advanced.locator('polygon').count()==0
    for target in [40,60,80,95]:
        pw.expect(advanced.locator(f'[data-severity-target="{target}"] [data-metric=rendered-severity]')).to_have_text('Not rendered')
    pw.expect(advanced).to_contain_text('Missing anatomy cannot be invented')
    assert not state['errors']


def test_treated_four_timelines_keep_the_baseline_and_match_untreated_image_frames(workspace):
    page,state,url,image=workspace;upload(page,url,image)
    treated=page.get_by_role('region',name='Treated radiographic progression timeline',exact=True)
    pw.expect(treated.locator('[data-treated-month]')).to_have_count(4)
    for month in [12,24,36,60]:
        tile=treated.locator(f'[data-treated-month="{month}"]')
        pw.expect(tile.locator('[data-metric=baseline]')).to_have_text('25.00%')
        pw.expect(tile.locator('[data-metric=remaining]')).to_have_text('25.00%')
        pw.expect(tile.locator('[data-metric=reduction]')).to_have_text('0.00 pp')
        assert tile.locator('polygon').count()==0
        assert tile.locator('[data-level=baseline]').get_attribute('points')==baselines(page,month=month).get_attribute('points')
    for width,columns in [(1440,4),(900,2),(390,2)]:
        page.set_viewport_size({'width':width,'height':1100})
        boxes=treated.locator('[data-treated-month]').evaluate_all('(es)=>es.map(e=>{const r=e.getBoundingClientRect();return {y:r.y,w:r.width}})')
        assert len(set(round(b['y']) for b in boxes))==4//columns
        assert max(b['w'] for b in boxes)-min(b['w'] for b in boxes)<1
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
        for month in [12,24,36,60]:
            a=treated.locator(f'[data-treated-month="{month}"] .co-frame').bounding_box()
            b=card(page,month).locator('.co-frame').bounding_box()
            assert abs(a['width']-b['width'])<1 and abs(a['height']-b['height'])<1
    assert not state['errors']


@pytest.mark.parametrize('upper',[False,True])
def test_regeneration_is_coronal_capped_and_independent_of_both_untreated_modes(workspace,upper):
    page,state,url,image=workspace;state['upper']=upper;upload(page,url,image)
    pw.expect(regions(page)).to_have_count(1)
    untreated=page.locator('.pl-untreated-timeline polygon').evaluate_all('(es)=>es.map(e=>e.getAttribute("points"))')
    page.locator('.pl-advanced-scenario > summary').click()

    severity_polygons = page.locator('[data-severity-target] polygon')
    pw.expect(severity_polygons).to_have_count(4, timeout=15000)

    severity = severity_polygons.evaluate_all(
        '(es)=>es.map(e=>e.getAttribute("points"))'
    )
    assert page.locator('[data-recovery-level]').count()==0
    page.locator('.pl-regenerative-scenario > summary').click()
    regen=page.get_by_role('region',name='Advanced hypothetical regeneration demonstration')
    pw.expect(regen).to_contain_text('not assigned to years')
    pw.expect(regen).to_contain_text('subject to dental expert review')
    area=0
    for percent in [25,50,75,100]:
        tile=regen.locator(f'[data-recovery-level="{percent}"]')
        polygon=tile.locator('[data-level=recovery-region]');pw.expect(polygon).to_have_count(1)
        assert polygon.locator('..').get_attribute('fill')=='#3b82f6'
        rbl=polygon.evaluate('(e)=>JSON.parse(e.dataset.renderedRbl)')
        expected=25-(25-200/13)*percent/100
        assert all(abs(v-expected)<1e-7 for v in rbl)
        assert all(v>=200/13-1e-7 for v in rbl)
        pw.expect(tile.locator('[data-metric=recovery-remaining]')).to_have_text(f'{expected:.2f}%')
        current=float(polygon.get_attribute('data-area-pixels'));assert current>area;area=current
        assert tile.locator('circle').count()==0
        pw.expect(tile.locator('[data-level=healthy-target]')).to_have_count(1)
    tile=regen.locator('[data-recovery-level="100"]')
    ys=tile.locator('[data-level=recovery-region]').evaluate('(e)=>e.getAttribute("points").split(" ").map(p=>Number(p.split(",")[1]))')
    if upper:assert max(ys)>350 and min(ys)>=334
    else:assert min(ys)<85 and max(ys)<=105.001
    assert page.locator('.pl-untreated-timeline polygon').evaluate_all('(es)=>es.map(e=>e.getAttribute("points"))')==untreated
    assert page.locator('[data-severity-target] polygon').evaluate_all('(es)=>es.map(e=>e.getAttribute("points"))')==severity
    tile.get_by_role('button',name='View full image',exact=True).click()
    pw.expect(page.get_by_role('dialog').locator('[data-level=recovery-region]')).to_have_count(1)
    page.get_by_role('dialog').get_by_role('button',name='Close full image',exact=True).click()
    assert not state['errors']


def test_regeneration_never_substitutes_for_missing_masks_or_landmarks(workspace):
    page,state,url,image=workspace;state['missing_masks']=True;upload(page,url,image)
    page.locator('.pl-regenerative-scenario > summary').click()
    regen=page.get_by_role('region',name='Advanced hypothetical regeneration demonstration')
    pw.expect(regen.locator('[data-recovery-level]')).to_have_count(4)
    assert regen.locator('[data-level=recovery-region]').count()==0
    pw.expect(regen).to_contain_text('No blue recovery region rendered')
    assert not state['errors']


def test_progression_does_not_replace_original_disease_severity_or_structural_outputs(workspace):
    page,state,url,image=workspace;upload(page,url,image)
    pw.expect(regions(page)).to_have_count(1)
    def field(title):
        return page.locator('.co-row').filter(has=page.get_by_role('heading',name=title,exact=True))
    pw.expect(field('Disease Status')).to_contain_text('Not assessable')
    pw.expect(field('Grading of Periodontitis')).to_contain_text(
    'the RBL/age criterion cannot be calculated'
)
    pw.expect(field('Affected Regions')).to_contain_text('Not assessable')
    original=field('Structural Analysis Results')
    pw.expect(original.get_by_label('Choose tooth for structural landmark review',exact=True)).to_have_count(1)
    assert original.locator('.pl-localized-editor').count()==0
    separate=field('Progression Landmark Review')
    pw.expect(separate.get_by_label('Choose tooth for progression landmark review',exact=True)).to_have_count(1)
    pw.expect(separate).to_contain_text('Original disease, severity and structural-analysis outputs above remain unchanged')
    assert not state['errors']
