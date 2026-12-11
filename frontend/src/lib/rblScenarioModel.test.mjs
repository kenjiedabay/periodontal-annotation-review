import assert from 'node:assert/strict';
import test from 'node:test';
import {positiveLength, projectedRbl, scenarioCandidate} from './rblScenarioModel.ts';
import {contourInputs, contourReason, getContourProposals} from './rblScenarios.ts';

test('contour refresh uses current geometry and explicit mask identities, without mutating measurements', () => {
  const teeth = [{tooth_id: 'a'}, {tooth_id: 'b'}];
  const marks = {cej: [10, 10], crest: [10, 20], apex: [10, 90]};
  const surfaces = [{tooth_id: 'a', surface_id: 'site', landmarks: marks, rbl_percent: 12.5}];
  const before = JSON.stringify(surfaces);
  const input = contourInputs(teeth, surfaces, ['left-mask', 'right-mask']);
  assert.equal(input.teeth[0].tooth_mask_index, 0);
  assert.equal(input.teeth[1].tooth_mask_index, 1);
  assert.deepEqual(input.teeth[0].surfaces[0].landmarks, marks);
  assert.equal(JSON.stringify(surfaces), before);
  assert.ok(!JSON.stringify(input).includes('rbl_percent'));
});

test('mismatched mask counts never guess a tooth-to-mask association', () => {
  const missing = contourInputs([{tooth_id: 'a'}], [], ['a-mask', 'b-mask']);
  assert.equal(missing.teeth[0].tooth_mask_index, undefined);
  const explicit = contourInputs([{tooth_id: 'b', tooth_mask_index: 1}], [], ['a-mask', 'b-mask']);
  assert.equal(explicit.teeth[0].tooth_mask_index, 1);
});

test('unavailable contour explains missing anatomy and failed image evidence', () => {
  assert.match(contourReason({reason: 'no_complete_neighboring_landmarks'}), /apex.*Missing apices/);
  assert.match(contourReason({reason: 'no_reliable_image_supported_boundary', rejected_pairs: [{reason: 'weak_image_edge_evidence'}]}), /weak or ambiguous/);
});

test('automatic contour request reuses image and masks and does not call detection models', async () => {
  const original = globalThis.fetch, calls = [];
  globalThis.fetch = async (url, options) => {
    calls.push([url, options]);
    return calls.length === 1 ? {ok: true, blob: async () => new Blob(['image'], {type: 'image/png'})}
      : {ok: true, json: async () => ({status: 'review_required', proposals: []})};
  };
  try {
    const inputs = {teeth: [], tooth_protection_mask_urls: ['mask']};
    await getContourProposals({imageId: 'a', src: 'blob:original', width: 100, height: 100}, inputs);
    assert.equal(calls.length, 2);
    assert.equal(calls[0][0], 'blob:original');
    assert.match(calls[1][0], /rbl-scenarios\/contours\?image_id=a$/);
    assert.deepEqual(JSON.parse(calls[1][1].body.get('payload')), inputs);
  } finally {globalThis.fetch = original;}
});

test('no uncertain, missing, or out-of-range measurement becomes a scenario baseline', () => {
  const review = {image_id: 'sample', connected_perio_kpt: {instances: [{instance_id: 1, direct_rbl: {
    mesial: {status: 'uncertain', rbl_percent: 45}, distal: {status: 'acceptable', rbl_percent: 101},
  }}]}};
  assert.equal(scenarioCandidate(review), null);
  review.connected_perio_kpt.instances[0].direct_rbl.mesial = {status: 'acceptable', rbl_percent: 0};
  assert.equal(scenarioCandidate(review).rbl_percent, 0);
});

test('highest acceptable site is carried forward with its original image and site identity', () => {
  const review = {image_id: 'image-A', connected_perio_kpt: {instances: [
    {instance_id: 1, direct_rbl: {mesial: {status: 'acceptable', rbl_percent: 20}}},
    {instance_id: 2, direct_rbl: {distal: {status: 'acceptable', rbl_percent: 35}}},
  ]}};
  assert.deepEqual(scenarioCandidate(review), {image_id: 'image-A', tooth_id: '2', surface_id: 'distal',
    rbl_percent: 35, measurement_source: 'perio_kpt_direct_rbl'});
});

test('blank, nonfinite and pixel-only length cannot initialize a physical denominator', () => {
  for (const value of ['', ' ', '0', '-1', '1', '7.99', '25.01', '100', 'Infinity', 'NaN', '101']) assert.equal(positiveLength(value), null);
  assert.equal(positiveLength('13'), 13);
  assert.equal(positiveLength('8'), 8);
  assert.equal(positiveLength('25'), 25);
});

test('reviewed pixel geometry is scale invariant and invalid roots remain unavailable', () => {
  const points = {cej: [50, 10], crest: [50, 30], apex: [50, 90]};
  assert.equal(projectedRbl(points), 25);
  assert.equal(projectedRbl(Object.fromEntries(Object.entries(points).map(([k, p]) => [k, p.map(v => v * 2)]))), 25);
  assert.equal(projectedRbl({...points, apex: points.cej}), null);
  assert.equal(projectedRbl({...points, crest: [50, 0]}), null);
  assert.equal(projectedRbl({...points, apex: null}), null);
  assert.equal(projectedRbl({cej: [50, 10], crest: [50, 30]}), null);
  assert.equal(projectedRbl(null), null);
});
