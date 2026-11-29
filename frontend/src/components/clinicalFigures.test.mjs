import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';

const figures=readFileSync(new URL('./clinicalFigures.tsx',import.meta.url),'utf8');
const styles=readFileSync(new URL('./clinicalOutput.css',import.meta.url),'utf8');

test('output image figures provide an accessible full-image viewer',()=>{
  assert.match(figures,/View full image/g);
  assert.match(figures,/role="dialog" aria-modal="true"/);
  assert.match(figures,/event\.key==='Escape'/);
  assert.match(figures,/Close full image/);
  assert.match(styles,/\.co-lightbox-backdrop\{position:fixed/);
});

test('focused radiographs open against the complete source viewBox',()=>{
  assert.match(figures,/viewBox=\{`0 0 \$\{width\} \$\{height\}`\}/);
  assert.match(figures,/children\?\.\(width\/220\)/);
});
