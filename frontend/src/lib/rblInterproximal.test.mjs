import test from 'node:test';
import assert from 'node:assert/strict';
import {contourRegion, assessContourRegion, assessRecoveryRegion} from './rblInterproximal.ts';

function fixture(depth = 8, spread = false) {
  const width = 180, height = 220, masks = [new Uint8ClampedArray(width*height*4), new Uint8ClampedArray(width*height*4)];
  for (let y=0;y<height;y++) {
    const l = spread ? Math.floor(49 - Math.max(0,y-70)*.15) : 49;
    const r = spread ? Math.ceil(110 + Math.max(0,y-70)*.15) : 110;
    for(let x=20;x<=l;x++) masks[0][(y*width+x)*4+3]=255;
    for(let x=r;x<150;x++) masks[1][(y*width+x)*4+3]=255;
  }
  const surfaces = [50,110].map((x,i)=>({tooth_id:String(i+1),surface_id:'site',status:'projected',
    original:{cej:[x,20],crest:[x,70],apex:[x,200]},
    treated:{crest:[x,70]},untreated:{crest:[x,70+depth]}}));
  const top = Array.from({length:61},(_,i)=>[50+i,70+4*Math.sin(i/60*Math.PI)]);
  const contour={contour_id:'gap',points:top,surface_refs:[{tooth_id:'1',surface_id:'site'},{tooth_id:'2',surface_id:'site'}],
    mask_indices:[0,1],source:'image_guided_proposal',review_status:'reviewer_confirmed',reviewer_id:'software-test'};
  return {contour,surfaces,data:{width,height,masks}};
}

test('one continuous region starts with the complete reviewed curve, verbatim',()=>{
  const {contour,surfaces,data}=fixture();const g=contourRegion(contour,surfaces,'untreated',data);
  assert.ok(g);assert.deepEqual(g.top,contour.points);assert.deepEqual(g.points.slice(0,g.top.length),contour.points);
  assert.ok(g.area>300);assert.ok(g.top.length>30);
});
test('the entire gap is covered; root mask edges widen its side walls',()=>{
  const a=fixture(20),b=fixture(20,true);
  const ga=contourRegion(a.contour,a.surfaces,'untreated',a.data),gb=contourRegion(b.contour,b.surfaces,'untreated',b.data);
  assert.ok(gb.area>ga.area);assert.ok(gb.points.some(p=>p[0]<50));assert.ok(gb.points.some(p=>p[0]>110));
  assert.ok(gb.points.every(p=>p[1]<=94.001));
});
test('unconfirmed valid proposals display automatically as experimental; rejection removes them',()=>{
  const {contour,surfaces,data}=fixture();
  const automatic=contourRegion({...contour,review_status:'needs_review',reviewer_id:undefined},surfaces,'untreated',data);
  assert.ok(automatic.area>0);assert.equal(automatic.experimental_unverified,true);
  assert.equal(contourRegion(contour,surfaces,'untreated',data).experimental_unverified,false);
  assert.equal(contourRegion({...contour,review_status:'rejected'},surfaces,'untreated',data),null);
  assert.equal(contourRegion({...contour,reviewer_id:''},surfaces,'untreated',data).experimental_unverified,true);
});

test('complete future curve and full baseline curve form the swept polygon',()=>{
  const {contour,surfaces,data}=fixture(12,true);const region=contourRegion({...contour,review_status:'needs_review'},surfaces,'untreated',data);
  assert.equal(region.future.length,contour.points.length);
  for(const p of [...region.top,...region.future])assert.ok(region.points.some(q=>p[0]===q[0]&&p[1]===q[1]));
  assert.ok(region.area>500);
});
test('zero months and treated stabilization keep the whole baseline with no region',()=>{
  for(const [depth,scenario] of [[0,'untreated'],[10,'treated']]) {
    const {contour,surfaces,data}=fixture(depth);const g=contourRegion(contour,surfaces,scenario,data);
    assert.deepEqual(g.top,contour.points);assert.equal(g.area,0);assert.equal(g.depth,0);
  }
});
test('months increase depth without changing the baseline; reverse is deterministic',()=>{
  let area=0;
  for(const month of [0,12,24,36,48,60]) {
    const f=fixture(month/6);const g=contourRegion(f.contour,f.surfaces,'untreated',f.data);
    assert.ok(g.area>=area);area=g.area;assert.deepEqual(g.top,f.contour.points);assert.ok(g.depth<=10);
  }
});
test('missing associated surfaces, missing root boundaries and apex overflow are withheld',()=>{
  const {contour,surfaces,data}=fixture();
  assert.equal(contourRegion(contour,surfaces.slice(1),'untreated',data),null);
  assert.equal(contourRegion(contour,surfaces,'untreated',{...data,masks:[]}),null);
  const overflow=fixture(200);assert.equal(contourRegion(overflow.contour,overflow.surfaces,'untreated',overflow.data),null);
});
test('upper roots use their own apical direction',()=>{
  const f=fixture(8);
  const flip=p=>[p[0],219-p[1]];
  f.contour.points=f.contour.points.map(flip);
  for(const s of f.surfaces) {s.original=Object.fromEntries(Object.entries(s.original).map(([k,p])=>[k,flip(p)]));s.untreated.crest=flip(s.untreated.crest);s.treated.crest=flip(s.treated.crest);}
  const g=contourRegion(f.contour,f.surfaces,'untreated',f.data);assert.ok(g);assert.equal(g.depth,8);assert.ok(g.area>0);
});
test('a rotated image retains continuous root-bounded coverage without a vertical-shift assumption',()=>{
  const f=fixture(8);const rotate=p=>[219-p[1],p[0]];
  const rotated=f.data.masks.map(old=>{const next=new Uint8ClampedArray(old.length);for(let y=0;y<220;y++)for(let x=0;x<180;x++)next[(x*220+219-y)*4+3]=old[(y*180+x)*4+3];return next;});
  f.data={width:220,height:180,masks:rotated};f.contour.points=f.contour.points.map(rotate);
  for(const s of f.surfaces){s.original=Object.fromEntries(Object.entries(s.original).map(([k,p])=>[k,rotate(p)]));s.untreated.crest=rotate(s.untreated.crest);s.treated.crest=rotate(s.treated.crest);}
  const g=contourRegion(f.contour,f.surfaces,'untreated',f.data);assert.ok(g);assert.equal(g.depth,8);assert.ok(g.area>300);assert.deepEqual(g.top,f.contour.points);
  const advanced=contourRegion(f.contour,f.surfaces,'untreated',f.data,false,95);
  assert.ok(advanced);assert.ok(advanced.renderedRblPercent.every(v=>Math.abs(v-95)<1e-8));
  assert.ok(advanced.future[0][0]<advanced.top[0][0]);
});

test('hypothetical severity targets match actual endpoint depth and never change the baseline or time results',()=>{
  const f=fixture(), before=structuredClone(f.surfaces), baseline=structuredClone(f.contour.points);
  const timed=contourRegion(f.contour,f.surfaces,'untreated',f.data);
  let area=0;
  for(const target of [40,60,80,95]) {
    const g=contourRegion(f.contour,f.surfaces,'untreated',f.data,false,target);
    assert.ok(g);assert.ok(g.area>area);area=g.area;
    assert.deepEqual(g.top,baseline);
    assert.ok(g.renderedRblPercent.every(v=>Math.abs(v-target)<1e-8));
    assert.ok(g.points.every(p=>p[1]<=200));
  }
  assert.deepEqual(f.surfaces,before);
  assert.deepEqual(contourRegion(f.contour,f.surfaces,'untreated',f.data),timed);
});

test('upper roots extend apically upward at 95 percent with matching rendered RBL',()=>{
  const f=fixture();const flip=p=>[p[0],219-p[1]];
  f.contour.points=f.contour.points.map(flip);
  for(const s of f.surfaces)for(const [k,p] of Object.entries(s.original))s.original[k]=flip(p);
  const g=contourRegion(f.contour,f.surfaces,'untreated',f.data,false,95);
  assert.ok(g);assert.ok(g.future[0][1]<g.top[0][1]);
  assert.ok(g.renderedRblPercent.every(v=>Math.abs(v-95)<1e-8));
});

test('deep root walls are followed incrementally when taper exceeds the old baseline search radius',()=>{
  const f=fixture();const width=400,height=220;
  const masks=[new Uint8ClampedArray(width*height*4),new Uint8ClampedArray(width*height*4)];
  for(let y=0;y<height;y++) {
    const l=160-Math.max(0,y-70)*.4,r=240+Math.max(0,y-70)*.4;
    for(let x=60;x<=l;x++)masks[0][(y*width+x)*4+3]=255;
    for(let x=Math.ceil(r);x<340;x++)masks[1][(y*width+x)*4+3]=255;
  }
  f.data={width,height,masks};
  f.contour.points=Array.from({length:79},(_,i)=>[161+i,70]);
  f.surfaces.forEach((s,i)=>{s.original={cej:[160+i*80,20],crest:[160+i*80,70],apex:[160+i*80,200]};});
  const g=contourRegion(f.contour,f.surfaces,'untreated',f.data,false,95);
  assert.ok(g);assert.ok(g.future[0][0]<130);assert.ok(g.future.at(-1)[0]>270);
  assert.ok(g.renderedRblPercent.every(v=>Math.abs(v-95)<1e-8));
});

test('severity demonstrations retain missing-boundary, intervening-tooth and apex-plane safeguards',()=>{
  const f=fixture();
  const third=new Uint8ClampedArray(f.data.width*f.data.height*4);
  for(let y=110;y<140;y++)for(let x=75;x<85;x++)third[(y*f.data.width+x)*4+3]=255;
  const obstructed=assessContourRegion(f.contour,f.surfaces,'untreated',{...f.data,masks:[...f.data.masks,third]},95);
  assert.equal(obstructed.region,null);assert.match(obstructed.reason,/intervening segmented tooth/);
  const curved=structuredClone(f.contour);curved.points[30][1]=85;
  const apex=assessContourRegion(curved,f.surfaces,'untreated',f.data,95);
  assert.equal(apex.region,null);assert.match(apex.reason,/apex plane/);
  assert.equal(contourRegion(f.contour,f.surfaces,'untreated',{...f.data,masks:[]},false,95),null);
  assert.equal(contourRegion(f.contour,f.surfaces,'untreated',f.data,false,96),null);
  const below=contourRegion(f.contour,f.surfaces,'untreated',f.data,false,20);
  assert.equal(below.depth,0);assert.ok(below.renderedRblPercent.every(v=>v>20));
});

function recoveryFixture() {
  const f=fixture(8);for(const s of f.surfaces)s.root_length={value_mm:13,source:'assumed'};
  return f;
}

test('coronal recovery grows through four hypothetical levels and stops 2 mm apical to CEJ',()=>{
  const f=recoveryFixture(),before=structuredClone(f),target=2/13*100;
  let area=0;
  for(const percent of [25,50,75,100]) {
    const a=assessRecoveryRegion(f.contour,f.surfaces,f.data,percent,2);assert.ok(a.region,a.reason);
    const g=a.region;assert.deepEqual(g.top,f.contour.points);assert.ok(g.area>area);area=g.area;
    assert.ok(g.future[0][1]<g.top[0][1]);
    g.renderedRblPercent.forEach((v,i)=>{
      const expected=g.baselineRblPercent[i]-(g.baselineRblPercent[i]-target)*percent/100;
      assert.ok(Math.abs(v-expected)<1e-7);assert.ok(v>=target-1e-7);
    });
    assert.ok(g.points.every(p=>p[1]>=20+180*2/13-1e-6));
  }
  assert.deepEqual(f,before);
});

test('upper and rotated roots recover in the coronal direction without moving the green baseline',()=>{
  for(const rotate of [false,true]) {
    const f=recoveryFixture(),transform=rotate ? p=>[219-p[1],p[0]] : p=>[p[0],219-p[1]];
    const masks=f.data.masks.map(old=>{const next=new Uint8ClampedArray(old.length);for(let y=0;y<220;y++)for(let x=0;x<180;x++){
      const [xx,yy]=transform([x,y]);next[(yy*(rotate?220:180)+xx)*4+3]=old[(y*180+x)*4+3];
    }return next;});
    f.data={width:rotate?220:180,height:rotate?180:220,masks};f.contour.points=f.contour.points.map(transform);
    for(const s of f.surfaces)for(const k of ['cej','crest','apex'])s.original[k]=transform(s.original[k]);
    const a=assessRecoveryRegion(f.contour,f.surfaces,f.data,100,2);assert.ok(a.region,a.reason);
    assert.deepEqual(a.region.top,f.contour.points);
    if(rotate)assert.ok(a.region.future[0][0]>a.region.top[0][0]);else assert.ok(a.region.future[0][1]>a.region.top[0][1]);
    assert.ok(a.region.renderedRblPercent.every(v=>Math.abs(v-200/13)<1e-7));
  }
});

test('recovery withholds healthy baselines, missing masks, invalid assumptions and unsupported target corridors',()=>{
  const f=recoveryFixture();
  for(const [percent,mm] of [[101,2],[-1,2],[50,0],[50,NaN]])assert.equal(assessRecoveryRegion(f.contour,f.surfaces,f.data,percent,mm).region,null);
  assert.equal(assessRecoveryRegion(f.contour,f.surfaces,{...f.data,masks:[]},50,2).region,null);
  const invalid=structuredClone(f.surfaces);invalid[0].root_length.value_mm=1;
  assert.equal(assessRecoveryRegion(f.contour,invalid,f.data,50,2).region,null);
  assert.equal(assessRecoveryRegion(f.contour,f.surfaces,f.data,50,4).region,null);
  const masks=f.data.masks.map(m=>m.slice());
  for(let y=0;y<65;y++)for(let x=0;x<f.data.width;x++)masks[0][(y*f.data.width+x)*4+3]=0;
  const missing=assessRecoveryRegion(f.contour,f.surfaces,{...f.data,masks},50,2);
  assert.equal(missing.region,null);assert.match(missing.reason,/root-mask boundary/);
  const zero=assessRecoveryRegion(f.contour,f.surfaces,f.data,0,2);assert.equal(zero.region.depth,0);
});
