import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';

const source = readFileSync(new URL('./clinicalOutputFields.tsx', import.meta.url), 'utf8');

test('clinical output source stays UTF-8 and contains no known mojibake', () => {
  assert.doesNotMatch(source, /â€”|â€“|Â·|Ã/);
  assert.match(source, /'—'/);
});

test('periapical landmark figure selects one tooth and remains conservative', () => {
  assert.match(source, /Choose detected tooth/);
  assert.match(source, /setSelectedId\(Number\(event\.target\.value\)\)/);
  assert.match(source, /visible\.map\(point=>/);
  assert.match(source, /Root and auxiliary channels remain withheld/);
  assert.doesNotMatch(source, /teeth\.flatMap\(t => t\.landmarks\.map/);
});

test('missing candidates and uncertain severity remain withheld', () => {
  assert.match(source, /'NOT ASSESSABLE — no detected tooth was available/);
  assert.match(source, /o\.status === 'acceptable' \? 'measured' : 'withheld'/);
});
