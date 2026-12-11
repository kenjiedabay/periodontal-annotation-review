import test from 'node:test';
import assert from 'node:assert/strict';
import {scenarioAtMonth, boneVisibility, UNTREATED_TIMELINE_MONTHS} from './rblPolygons.ts';

function fixture(marks = {cej: [80, 60], crest: [90, 100], apex: [80, 220]}, rbl = 25) {
  const surface = {status: 'projected', tooth_id: '1', surface_id: 'surface-1', original: marks,
    current_rbl_percent: rbl, root_length: {value_mm: 13, source: 'assumed'},
    treated: {crest: marks.crest, rbl_percent: rbl}, untreated: {crest: marks.crest, rbl_percent: rbl}, trajectory: []};
  return {anchor: {surfaces: [surface], parameters: {untreated_annual_mm: .57 / 7, treated_annual_mm: 0}, projected_count: 1, withheld_count: 0},
    baselines: [{tooth_id: '1', surface_id: 'surface-1', rbl_percent: rbl}]};
}

test('local slider computation follows the exported formula at all six horizons', () => {
  const {anchor, baselines} = fixture(), expected = [25, 25.31, 25.63, 26.25, 26.88, 28.13];
  const before = structuredClone(anchor);
  [0, 6, 12, 24, 36, 60].forEach((m, i) => {
    const result = scenarioAtMonth(anchor, baselines, m), surface = result.surfaces[0];
    assert.equal(result.follow_up_months, m); assert.equal(surface.untreated.rbl_percent, expected[i]);
    assert.equal(surface.treated.rbl_percent, 25); assert.deepEqual(surface.treated.crest, [90, 100]);
    assert.ok(surface.untreated.displacement_pixels < 6);
  });
  assert.deepEqual(anchor, before);
});
test('zero month retains exact crests and subsequent depths grow monotonically', () => {
  const {anchor, baselines} = fixture(); let depth = 0;
  for (const m of [0, 1, 6, 12, 24, 36, 60]) {
    const result = scenarioAtMonth(anchor, baselines, m).surfaces[0];
    assert.ok(result.untreated.displacement_pixels >= depth); depth = result.untreated.displacement_pixels;
    if (!m) assert.deepEqual(result.untreated.crest, result.original.crest);
  }
});
test('four timeline horizons independently use the validated baseline without compounding', () => {
  const {anchor, baselines} = fixture(), before = structuredClone(anchor);
  assert.deepEqual(UNTREATED_TIMELINE_MONTHS, [12, 24, 36, 60]);
  const results = UNTREATED_TIMELINE_MONTHS.map(m => scenarioAtMonth(anchor, baselines, m));
  assert.deepEqual(results.map(r => r.surfaces[0].untreated.rbl_percent), [25.63, 26.25, 26.88, 28.13]);
  for (const result of results) {
    assert.deepEqual(result.surfaces[0].original, before.surfaces[0].original);
    assert.deepEqual(result.surfaces[0].treated.crest, before.surfaces[0].original.crest);
  }
  assert.deepEqual(anchor, before);
});
test('repeated local slider evaluation is deterministic and does not change input', () => {
  const {anchor, baselines} = fixture(), before = structuredClone(anchor);
  assert.deepEqual(scenarioAtMonth(anchor, baselines, 12), scenarioAtMonth(anchor, baselines, 12));
  assert.deepEqual(anchor, before);
});
test('upper and rotated roots use their own direction and preserve lateral crest offsets', () => {
  for (const marks of [{cej: [80, 300], crest: [90, 250], apex: [80, 100]},
    {cej: [60, 60], crest: [107.5, 107.5], apex: [250, 250]}]) {
    const {anchor, baselines} = fixture(marks);
    const future = scenarioAtMonth(anchor, baselines, 60).surfaces[0];
    const root = marks.apex.map((a, i) => a - marks.cej[i]);
    const displacement = future.untreated.crest.map((a, i) => a - marks.crest[i]);
    assert.ok(future.untreated.displacement_pixels > 0);
    assert.ok(Math.abs(displacement[0] * root[1] - displacement[1] * root[0]) < 1e-8);
    assert.ok(displacement.reduce((sum, a, i) => sum + a * root[i], 0) > 0);
  }
});
test('100 percent and apex capping do not allow geometric extrapolation', () => {
  const {anchor, baselines} = fixture({cej: [80, 60], crest: [90, 218.4], apex: [80, 220]}, 99);
  anchor.surfaces[0].root_length.value_mm = .1;
  const surface = scenarioAtMonth(anchor, baselines, 60).surfaces[0];
  assert.equal(surface.untreated.rbl_percent, 100); assert.equal(surface.untreated.crest[1], 220);
  assert.ok(surface.untreated.crest[1] <= 220);
  const atApex = fixture({cej: [80, 60], crest: [90, 220], apex: [80, 220]}, 100);
  assert.equal(scenarioAtMonth(atApex.anchor, atApex.baselines, 60).surfaces[0].untreated.displacement_pixels, 0);
});
test('nonzero configured treated rates are respected; stabilization is not hardcoded', () => {
  const {anchor, baselines} = fixture(); anchor.parameters.treated_annual_mm = .02;
  const surface = scenarioAtMonth(anchor, baselines, 60).surfaces[0];
  assert.ok(surface.treated.rbl_percent > 25); assert.ok(surface.treated.displacement_pixels > 0);
});
test('missing or mismatched baselines remain withheld; durations and rates are validated', () => {
  const {anchor, baselines} = fixture();
  assert.equal(scenarioAtMonth(anchor, [], 60).projected_count, 0);
  assert.equal(scenarioAtMonth(anchor, [{...baselines[0], rbl_percent: 0}], 60).surfaces[0].status, 'withheld');
  for (const m of [-1, 61, NaN, 1.5]) assert.throws(() => scenarioAtMonth(anchor, baselines, m));
  anchor.parameters.untreated_annual_mm = Infinity;
  assert.throws(() => scenarioAtMonth(anchor, baselines, 60));
});
test('binary tooth exclusion protects union and borders without changing mask input', () => {
  const a = new Uint8ClampedArray(9 * 9 * 4), b = a.slice();
  a[4 * (2 * 9 + 2) + 3] = 255; b[4 * (6 * 9 + 6) + 3] = 255;
  const before = a.slice(), mask = boneVisibility(9, 9, [a, b]);
  for (const [x, y] of [[2,2], [3,2], [6,6], [5,5]]) assert.equal(mask[(y * 9 + x) * 4 + 3], 0);
  assert.equal(mask[3], 255); assert.deepEqual(a, before);
});
test('missing, empty, opaque or mismatched masks are rejected', () => {
  assert.throws(() => boneVisibility(9, 9, []));
  assert.throws(() => boneVisibility(9, 9, [new Uint8ClampedArray(324)]));
  assert.throws(() => boneVisibility(9, 9, [new Uint8ClampedArray(324).fill(255)]));
  assert.throws(() => boneVisibility(9, 9, [new Uint8ClampedArray(4)]));
});
