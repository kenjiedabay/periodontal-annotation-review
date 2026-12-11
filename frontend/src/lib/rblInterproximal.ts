import type {ContourProposal, ProjectedSurface} from './rblScenarios';
import type {Point} from './rblPolygons';

type Masks = {width: number; height: number; masks: Uint8ClampedArray[]};
type Diagnostic = {reason?: string};
type RecoveryProjection = {targetFractions: [number, number]; fraction: number};
const dot = (a: Point, b: Point) => a[0] * b[0] + a[1] * b[1];
const subtract = (a: Point, b: Point): Point => [a[0] - b[0], a[1] - b[1]];
const add = (p: Point, v: Point, scale = 1): Point => [p[0] + v[0] * scale, p[1] + v[1] * scale];
const magnitude = (p: Point) => Math.hypot(...p);
const unit = (p: Point): Point => [p[0] / magnitude(p), p[1] / magnitude(p)];

// Simplify subpixel staircase noise in an observed raster wall. Both endpoints
// stay exact and every removed point is within 0.75 pixel of the retained wall,
// inside the existing one-pixel tooth guard. No absent root edge is bridged.
function observedWall(points: Point[]): Point[] {
  if (points.length < 3) return points;
  const start=points[0], end=points[points.length-1], delta=subtract(end,start), length2=dot(delta,delta);
  let farthest=0, index=0;
  for (let i=1; i<points.length-1; i++) {
    const t=length2 ? Math.max(0,Math.min(1,dot(subtract(points[i],start),delta)/length2)) : 0;
    const distance=magnitude(subtract(points[i],add(start,delta,t)));
    if (distance>farthest) {farthest=distance;index=i;}
  }
  if (farthest<=.75) return [start,end];
  return [...observedWall(points.slice(0,index+1)).slice(0,-1),...observedWall(points.slice(index))];
}

function facingBoundary(data: Masks, maskIndex: number, seed: Point, direction: Point, radius: number): Point | null {
  const mask = data.masks[maskIndex];
  if (!mask || mask.length !== data.width * data.height * 4) return null;
  const occupied = (p: Point) => {
    const x = Math.floor(p[0]), y = Math.floor(p[1]);
    return x >= 0 && y >= 0 && x < data.width && y < data.height && mask[(y * data.width + x) * 4 + 3] >= 128;
  };
  let best: Point | null = null, distance = Infinity;
  for (let offset = -radius; offset <= radius; offset += .5) {
    const p = add(seed, direction, offset);
    if (Math.abs(offset) < distance && occupied(add(p, direction, -1)) && !occupied(add(p, direction, 1))) {
      best = add(p, direction, 1); distance = Math.abs(offset);
    }
  }
  return best;
}

export function contourVerified(contour: ContourProposal) {
  return contour.review_status === 'reviewer_confirmed' && !!contour.reviewer_id?.trim();
}

/** Image-supported, geometrically valid proposals may drive the experimental
 * illustration without claiming reviewer verification. Rejection remains final
 * until the reviewer explicitly changes that decision.
 * The top is retained verbatim. Root-facing mask edges define the side walls;
 * there is no contour-width parameter and no extrapolation across missing edges.
 */
export function contourRegion(contour: ContourProposal, surfaces: ProjectedSurface[], scenario: 'treated' | 'untreated', data: Masks, baselineOnly = false, targetPercent?: number, diagnostic?: Diagnostic, recovery?: RecoveryProjection) {
  const withhold = (reason: string) => {if (diagnostic) diagnostic.reason = reason; return null;};
  if (!['needs_review', 'reviewer_confirmed'].includes(contour.review_status) || contour.points.length < 3) return withhold('Contour is rejected or incomplete.');
  const pair = contour.surface_refs.map(ref => surfaces.find(s => s.tooth_id === ref.tooth_id && s.surface_id === ref.surface_id));
  if (!pair[0] || !pair[1] || pair[0].tooth_id === pair[1].tooth_id || contour.mask_indices[0] === contour.mask_indices[1]) return withhold('Complete neighboring surface-to-mask associations are unavailable.');
  const selected = pair as [ProjectedSurface, ProjectedSurface];
  if (contour.mask_indices.some(i => !data.masks[i] || data.masks[i].length !== data.width * data.height * 4)) return withhold('Associated tooth masks are missing or have incorrect dimensions.');
  if (!contour.points.every(p => p.every(Number.isFinite) && p[0] >= 0 && p[1] >= 0 && p[0] < data.width && p[1] < data.height)) return withhold('The proposed baseline is outside the original image.');
  const roots = selected.map(s => subtract(s.original.apex, s.original.cej));
  if (roots.some(r => !r.every(Number.isFinite) || magnitude(r) < 5)) return withhold('Root landmarks do not establish a valid axis.');
  if ([topEndpoint(contour, 0), topEndpoint(contour, 1)].some((p, i) =>
    magnitude(subtract(p, selected[i].original.crest)) > Math.max(4, magnitude(roots[i]) * .12))) return withhold('The contour endpoints do not match the associated crest landmarks.');
  const axes = roots.map(unit);
  if (dot(axes[0], axes[1]) < .65) return withhold('The associated root directions are incompatible.');
  const along = unit(add(axes[0], axes[1]));
  let across: Point = [along[1], -along[0]];
  const top = contour.points;
  if (dot(subtract(top[top.length - 1], top[0]), across) < 0) across = [-across[0], -across[1]];
  // A contour may curve but cannot jump backwards into an unrelated root gap.
  if (top.some((p, i) => i > 0 && dot(subtract(p, top[i - 1]), across) < -.25)) return withhold('The baseline turns back across its interproximal gap.');
  if (targetPercent !== undefined && (!Number.isFinite(targetPercent) || targetPercent < 0 || targetPercent > 95)) return withhold('The hypothetical target must be between 0 and 95% RBL.');
  const endpointFractions = selected.map((s, i) => dot(subtract(topEndpoint(contour, i), s.original.cej), roots[i]) / dot(roots[i], roots[i]));
  // A severity target is an absolute CEJ-to-apex fraction, independent of years.
  // Anchor it to the displayed curve itself, so mask-following does not silently
  // change a 95% label into a different rendered depth.
  const displacement = recovery ? roots.map((root,i) => root.map(v => v * (recovery.targetFractions[i]-endpointFractions[i]) * recovery.fraction) as Point)
    : targetPercent === undefined ? selected.map(s => subtract(s[scenario].crest, s.original.crest))
    : roots.map((root, i) => root.map(v => v * Math.max(0, targetPercent / 100 - endpointFractions[i])) as Point);
  const motionSign = recovery ? -1 : 1;
  if (displacement.some((v, i) => motionSign * dot(v, axes[i]) < -1e-8)) return withhold(recovery ? 'A requested shift reverses the coronal direction.' : 'A requested shift reverses the apical direction.');
  const depth = Math.max(...displacement.map(v => magnitude(v)));
  const baselineRblPercent = endpointFractions.map(v => 100 * v);
  if (!depth || baselineOnly) return {top, future: top, points: top, depth: 0, area: 0, contour, experimental_unverified: !contourVerified(contour), baselineRblPercent, renderedRblPercent: baselineRblPercent};
  const opposite: Point = [-across[0], -across[1]];
  const normals = axes.map((axis, i) => {
    const normal: Point = [axis[1], -axis[0]];
    return dot(normal, i ? opposite : across) < 0 ? [-normal[0], -normal[1]] as Point : normal;
  });
  const walls: [Point[], Point[]] = [[], []];
  const steps = Math.max(1, Math.ceil(depth));
  for (const side of [0, 1] as const) for (let distance = 0; distance < magnitude(displacement[side]) - 1e-9;) {
    const previous = walls[side][walls[side].length - 1] ?? (side ? top[top.length - 1] : top[0]);
    const advance = Math.min(1, magnitude(displacement[side]) - distance);
    const seed = add(previous, axes[side], motionSign * advance);
    distance += advance;
    // Follow each associated root's normal, not a fixed vertical direction or
    // one average transverse line. The previous observed edge seeds the next
    // pixel step; missing edges still withhold the entire region.
    const boundary = facingBoundary(data, contour.mask_indices[side], seed, normals[side], Math.max(4, magnitude(roots[side]) * .15));
    if (!boundary) return withhold('A continuous facing root-mask boundary is unavailable before the requested depth.');
    walls[side].push(boundary);
  }
  // A target below one endpoint must not invent a replacement root wall.
  for (const side of [0, 1] as const) if (!walls[side].length) walls[side].push(topEndpoint(contour, side));
  const wallAt = (side: 0 | 1, fraction: number): Point => {
    const index = fraction * (walls[side].length-1), low = Math.floor(index), high = Math.ceil(index);
    return add(walls[side][low], subtract(walls[side][high], walls[side][low]), index-low);
  };
  // A deeper sweep must not turn one gap into a bridge through another tooth.
  for (let k = 0; k < steps; k++) {
    const left = wallAt(0, k / steps), right = wallAt(1, k / steps);
    const samples = Math.max(1, Math.ceil(magnitude(subtract(right, left))));
    for (let j = 0; j <= samples; j++) {
      const p = add(left, subtract(right, left), j / samples);
      const x = Math.floor(p[0]), y = Math.floor(p[1]);
      if (x < 0 || y < 0 || x >= data.width || y >= data.height) return withhold('The requested root-wall sweep leaves the image.');
      if (data.masks.some((mask, i) => !contour.mask_indices.includes(i) && mask[(y * data.width + x) * 4 + 3] >= 128))
        return withhold('An intervening segmented tooth interrupts the deeper interproximal space.');
    }
  }
  const endSeeds = [add(top[0], displacement[0]), add(top[top.length - 1], displacement[1])];
  const corrections = walls.map((wall, i) => subtract(wall[wall.length - 1], endSeeds[i]));
  const arc = [0];
  for (let i = 1; i < top.length; i++) arc.push(arc[i - 1] + magnitude(subtract(top[i], top[i - 1])));
  if (!arc[arc.length - 1]) return withhold('The baseline curve has no measurable span.');
  let future = top.map((p, i) => {
    const t = arc[i] / arc[arc.length - 1];
    const delta = add(displacement[0], subtract(displacement[1], displacement[0]), t);
    const lateral = add(corrections[0], subtract(corrections[1], corrections[0]), t);
    return add(add(p, delta), lateral);
  });
  if (recovery) {
    // Coronal recovery interpolates the observed baseline toward a bounded
    // illustrative target, reducing its curvature residual as recovery grows.
    // At full recovery the future curve is the healthy-level chord; no part of
    // that hypothetical boundary is represented as observed patient anatomy.
    const ends: [Point,Point] = [future[0],future[future.length-1]];
    future = future.map((_,i) => {
      const t=arc[i]/arc[arc.length-1];
      const baselineChord=add(top[0],subtract(top[top.length-1],top[0]),t);
      return add(add(ends[0],subtract(ends[1],ends[0]),t),subtract(top[i],baselineChord),1-recovery.fraction);
    });
  }
  if (targetPercent !== undefined) {
    const endpoints: [Point,Point] = [future[0],future[future.length-1]];
    // A large hypothetical sweep can turn a raster baseline's endpoint kink
    // back through its root wall. Preserve the full middle curvature while
    // tapering that residual smoothly to the two exact target intersections.
    // This changes neither the observed baseline nor either target depth.
    future = future.map((p,i) => {
      const t=arc[i]/arc[arc.length-1], chord=add(endpoints[0],subtract(endpoints[1],endpoints[0]),t);
      return add(chord,subtract(p,chord),4*t*(1-t));
    });
  }
  if (Array.from({length: steps + 1}, (_, i) => i / steps).some(t => dot(subtract(wallAt(1,t), wallAt(0,t)), across) <= 0) ||
    future.some((p, i) => i > 0 && dot(subtract(p, future[i - 1]), across) < -.25)) return withhold('The swept root walls cross or the future curve reverses across the gap.');
  // Kaggle's refined construction sweeps the complete baseline curve into its
  // complete future curve, rather than making a fixed-width strip per crest.
  // Observed root-facing wall vertices keep the whole segmented gap enclosed.
  const points = [...top, ...observedWall([top[top.length-1],...walls[1]]).slice(1), ...future.slice().reverse(), ...observedWall([top[0],...walls[0]]).slice(1).reverse()];
  if (points.some(p => p[0] < 0 || p[1] < 0 || p[0] >= data.width || p[1] >= data.height)) return withhold('The requested region leaves the original radiograph.');
  // Preserve the existing apex-plane bound for both associated roots.
  if (points.some(p => selected.some((s, i) => dot(subtract(p, s.original.apex), axes[i]) > 1e-5))) return withhold('The complete swept region would cross an associated root apex plane; the target is withheld.');
  const cross = (a: Point, b: Point, c: Point) => (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
  for (let i = 0; i < points.length; i++) for (let j = i + 2; j < points.length; j++) {
    if (i === 0 && j === points.length-1) continue;
    const a = points[i], b = points[(i+1)%points.length], c = points[j], d = points[(j+1)%points.length];
    if (cross(a,b,c)*cross(a,b,d) < -1e-7 && cross(c,d,a)*cross(c,d,b) < -1e-7) {
      const denominator = (b[0]-a[0])*(d[1]-c[1])-(b[1]-a[1])*(d[0]-c[0]);
      const t = ((c[0]-a[0])*(d[1]-c[1])-(c[1]-a[1])*(d[0]-c[0])) / denominator;
      const intersection = add(a, subtract(b,a), t), x = Math.floor(intersection[0]), y = Math.floor(intersection[1]);
      // Root-facing raster edges can overlap the hypothetical future curve
      // inside a protected tooth pixel. That intersection is fully removed by
      // the existing tooth mask + one-pixel guard, so it cannot affect visible
      // bone geometry. Intersections in visible bone remain withheld.
      let protectedIntersection = false;
      for (let yy=y-1; yy<=y+1; yy++) for (let xx=x-1; xx<=x+1; xx++)
        if (xx>=0 && yy>=0 && xx<data.width && yy<data.height && data.masks.some(mask=>mask[(yy*data.width+xx)*4+3]>=128)) protectedIntersection=true;
      if (!protectedIntersection) return withhold('The swept polygon intersects itself in visible bone space; the region is withheld.');
    }
  }
  let signed = 0;
  points.forEach((p, i) => {const q = points[(i + 1) % points.length]; signed += p[0] * q[1] - q[0] * p[1];});
  const renderedRblPercent = selected.map((s, i) => {
    const endpoint = future[i ? future.length - 1 : 0];
    return 100 * dot(subtract(endpoint, s.original.cej), roots[i]) / dot(roots[i], roots[i]);
  });
  return {top, future, points, depth, area: Math.abs(signed) / 2, contour, experimental_unverified: !contourVerified(contour), baselineRblPercent, renderedRblPercent};
}

export function assessContourRegion(contour: ContourProposal, surfaces: ProjectedSurface[], scenario: 'treated' | 'untreated', data: Masks, targetPercent?: number) {
  const diagnostic: Diagnostic = {};
  const region = contourRegion(contour, surfaces, scenario, data, false, targetPercent, diagnostic);
  if (region) return {region, reason: region.depth ? undefined : 'The target is at or below the baseline; no additional loss is rendered.'};
  return {region: null, reason: diagnostic.reason};
}

function topEndpoint(contour: ContourProposal, side: number): Point {
  return contour.points[side ? contour.points.length - 1 : 0];
}

/** Extend the same validated sweep coronally. No new model/inference pipeline.
 * Require a complete supported corridor to the illustrative target before
 * displaying any recovery, and cap every visible vertex at that target chord.
 */
export function assessRecoveryRegion(contour: ContourProposal, surfaces: ProjectedSurface[], data: Masks, recoveryPercent: number, healthyOffsetMm: number) {
  const fail = (reason: string) => ({region: null, healthy: null, reason});
  if (!Number.isFinite(recoveryPercent) || recoveryPercent < 0 || recoveryPercent > 100 || !Number.isFinite(healthyOffsetMm) || healthyOffsetMm <= 0)
    return fail('Recovery must be 0–100% with a positive CEJ-to-crest target.');
  const pair=contour.surface_refs.map(ref=>surfaces.find(s=>s.tooth_id===ref.tooth_id && s.surface_id===ref.surface_id));
  if (!pair[0] || !pair[1]) return fail('Complete neighboring CEJ, crest and apex landmarks are required for recovery.');
  const selected=pair as [ProjectedSurface,ProjectedSurface];
  if (selected.some(s=>!Number.isFinite(s.root_length?.value_mm) || s.root_length.value_mm<8 || s.root_length.value_mm>25 || healthyOffsetMm>=s.root_length.value_mm))
    return fail('A valid explicitly assumed root length (8–25 mm) is required; pixels are not millimeters.');
  const fractions=selected.map(s=>healthyOffsetMm/s.root_length.value_mm) as [number,number];
  const baseline=contourRegion(contour,surfaces,'treated',data,true);
  if (!baseline) return fail('The baseline contour or its associated root masks fails the existing geometry checks.');
  if (baseline.baselineRblPercent.some((v,i)=>v<=100*fractions[i]+1e-7))
    return fail('A neighboring baseline is already at or above the illustrative healthy target; this gap has no supported recovery region.');
  const diagnostic: Diagnostic={};
  const full=contourRegion(contour,surfaces,'treated',data,false,undefined,diagnostic,{targetFractions:fractions,fraction:1});
  if (!full) return fail(diagnostic.reason || 'The target corridor cannot be resolved from the existing root masks.');
  const healthy=full.future;
  const roots=selected.map(s=>unit(subtract(s.original.apex,s.original.cej)));
  const along=unit(add(roots[0],roots[1])), chord=subtract(healthy[healthy.length-1],healthy[0]);
  let normal: Point=[-chord[1],chord[0]];
  if (dot(normal,along)<0) normal=[-normal[0],-normal[1]];
  const withinTarget=(points: Point[])=>points.every(p=>dot(subtract(p,healthy[0]),normal)>=-1e-5);
  if (!withinTarget(full.top)) return fail('The baseline already crosses the illustrative target within this gap; recovery is withheld.');
  const region=recoveryPercent===100 ? full : contourRegion(contour,surfaces,'treated',data,false,undefined,diagnostic,{targetFractions:fractions,fraction:recoveryPercent/100});
  if (!region) return fail(diagnostic.reason || 'The recovery outline cannot be resolved safely.');
  if (!withinTarget(region.points) || region.renderedRblPercent.some((v,i)=>v<100*fractions[i]-1e-6 || v>region.baselineRblPercent[i]+1e-6))
    return fail('The recovery polygon would exceed the illustrative healthy bone-level target.');
  return {region,healthy,reason: region.depth ? undefined : 'No recovery requested.'};
}
