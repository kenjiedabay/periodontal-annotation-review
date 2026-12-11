"""Image-guided crest proposals, never confirmed anatomy or a new trained model.

The available crop model predicts points, not contours. Search only supported
image edges between facing segmented roots. Proposals remain unverified even
when displayed automatically; optional reviewer decisions do not change evidence.
"""
import base64
import math

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import Field

from .api import Landmarks, ScenarioRoute, StrictModel

router = APIRouter(prefix='/analysis/rbl-scenarios', tags=['image-guided contour proposals'], route_class=ScenarioRoute)


class ProposalSurface(StrictModel):
    surface_id: str = Field(min_length=1, max_length=80)
    landmarks: Landmarks


class ProposalTooth(StrictModel):
    tooth_id: str = Field(min_length=1, max_length=80)
    surfaces: list[ProposalSurface] = Field(max_length=32)
    tooth_mask_index: int | None = Field(default=None, ge=0, strict=True)


class ProposalInput(StrictModel):
    teeth: list[ProposalTooth] = Field(max_length=128)
    tooth_protection_mask_urls: list[str] = Field(max_length=128)


@router.post('/contours')
def contour_proposals(image_id: str, payload: str = Form(...), file: UploadFile = File(...)):
    """Recompute proposals after image/landmark edits, without rerunning models."""
    if len(payload) > 30 * 1024 * 1024:
        raise HTTPException(413, 'Contour inputs exceed 30 MB')
    try:
        localized = ProposalInput.model_validate_json(payload).model_dump(exclude_none=True)
    except ValueError as error:
        raise HTTPException(422, 'Invalid contour landmarks or tooth-mask associations') from error
    data = file.file.read(30 * 1024 * 1024 + 1)
    if len(data) > 30 * 1024 * 1024:
        raise HTTPException(413, 'Image exceeds 30 MB')
    from app.review_foundation import assert_ai_access
    assert_ai_access(image_id, data)
    original = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if original is None:
        raise HTTPException(422, 'Unsupported radiograph')
    if original.shape[0] * original.shape[1] > 40_000_000:
        raise HTTPException(413, 'Image exceeds 40 million pixels')
    return propose_contours(original, localized)


def decode_mask(url, width, height):
    if not isinstance(url, str) or not url.startswith('data:image/png;base64,'):
        raise ValueError('Missing original-pixel tooth mask')
    data = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(',', 1)[1], validate=True), np.uint8), cv2.IMREAD_UNCHANGED)
    if data is None or data.shape != (height, width, 4):
        raise ValueError('Tooth mask dimensions or format differ from the image')
    result = data[:, :, 3] >= 128
    if not result.any() or result.all():
        raise ValueError('Empty or fully opaque tooth mask')
    return result


def sample(image, x, y):
    return cv2.remap(image, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def facing_boundary(mask, point, direction, tolerance):
    height, width = mask.shape
    def occupied(p):
        x, y = np.floor(p).astype(int)
        return 0 <= x < width and 0 <= y < height and mask[y, x]
    candidates = []
    for offset in np.arange(-tolerance, tolerance + .25, .5):
        p = point + offset * direction
        if occupied(p - direction) and not occupied(p + direction):
            candidates.append((abs(offset), p + direction))
    return min(candidates, key=lambda p: p[0])[1] if candidates else None


def edge_path(gray, masks, left, right, li, ri, bone_line=None):
    lmarks, rmarks = left['landmarks'], right['landmarks']
    roots = [np.array(m['apex'], float) - np.array(m['cej'], float) for m in (lmarks, rmarks)]
    lengths = [float(np.linalg.norm(r)) for r in roots]
    if min(lengths) < 20:
        return None, 'invalid_root_geometry'
    axes = [r / length for r, length in zip(roots, lengths)]
    if float(axes[0] @ axes[1]) < .65:
        return None, 'incompatible_root_directions'
    along = axes[0] + axes[1]; along /= np.linalg.norm(along)
    across = np.array([along[1], -along[0]])
    crests = [np.array(m['crest'], float) for m in (lmarks, rmarks)]
    if (crests[1] - crests[0]) @ across < 0:
        across *= -1
    difference = crests[1] - crests[0]
    span = float(difference @ across)
    if not 3 < span < min(lengths) * .8 or abs(float(difference @ along)) > min(lengths) * .35:
        return None, 'unresolved_interproximal_association'
    normals = []
    for axis, toward in zip(axes, (across, -across)):
        normal = np.array([axis[1], -axis[0]])
        normals.append(normal if normal @ toward >= 0 else -normal)
    # Intersect each measured crest level with its own facing root mask, using
    # a normal perpendicular to that root. The baseline then shares the same
    # CEJ-to-apex reference as both numerical and hypothetical RBL depths.
    endpoints = [facing_boundary(masks[li], crests[0], normals[0], max(3, lengths[0] * .08)),
                 facing_boundary(masks[ri], crests[1], normals[1], max(3, lengths[1] * .08))]
    if any(p is None for p in endpoints):
        return None, 'root_facing_boundaries_unavailable'
    union = np.logical_or.reduce(masks).astype(np.uint8)
    # A point outside a binary mask can still sample its bilinear edge. Move
    # only across the same measured root level to obtain the existing pixel
    # guard, rather than moving the anatomical baseline apically/coronally.
    for i in range(2):
        guarded = next((endpoints[i]+offset*normals[i] for offset in (0, .5, 1, 1.5)
                        if sample(union, np.array([[endpoints[i][0]+offset*normals[i][0]]]),
                                  np.array([[endpoints[i][1]+offset*normals[i][1]]]))[0, 0] == 0), None)
        if guarded is None:
            return None, 'root_facing_boundaries_unavailable'
        endpoints[i] = guarded
    origin = endpoints[0]
    span = float((endpoints[1] - origin) @ across)
    end_v = float((endpoints[1] - origin) @ along)
    if span < 4:
        return None, 'no_visible_interproximal_gap'
    # The old fixed rectangle could truncate the crest inside a flared gap.
    # Trace in normalized gap coordinates: each axial row spans the actual two
    # facing mask boundaries. Widening the search does not create image evidence.
    margin = max(4, min(64, min(lengths) * .20))
    rows = np.arange(math.floor(min(0, end_v) - margin), math.ceil(max(0, end_v) + margin) + 1)
    bounds = []
    for level in rows:
        lp = facing_boundary(masks[li], origin + level * along, across, max(4, lengths[0] * .15))
        rp = facing_boundary(masks[ri], endpoints[1] + (level - end_v) * along, -across, max(4, lengths[1] * .15))
        valid = lp is not None and rp is not None and float((rp-lp) @ across) >= 4
        bounds.append((lp, rp) if valid else None)
    widths = [float((p[1]-p[0]) @ across) for p in bounds if p is not None]
    if not widths:
        return None, 'root_facing_boundaries_unavailable'
    columns = max(5, int(math.ceil(max(widths))) + 1)
    fractions = np.linspace(0, 1, columns)
    x = np.full((len(rows), columns), -1., dtype=float)
    y = np.full_like(x, -1.)
    for row, pair in enumerate(bounds):
        if pair is not None:
            line = pair[0][None] + fractions[:, None] * (pair[1]-pair[0])[None]
            x[row], y[row] = line[:, 0], line[:, 1]
    union = np.logical_or.reduce(masks).astype(np.uint8)
    # Do not search through roots or an intervening tooth.
    blocked = sample(union, x, y) > 0
    height, width = gray.shape
    blocked |= (x < 1) | (y < 1) | (x >= width - 1) | (y >= height - 1)
    blurred = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), .8)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3) / 8
    gradient = sample(gx, x, y) * along[0] + sample(gy, x, y) * along[1]
    valid_strength = gradient[~blocked]
    scale = max(3., float(np.percentile(valid_strength, 90))) if valid_strength.size else 3.
    # Keep ridge-strength information above the 90th-percentile scale. The old
    # saturation at 1 made a broad blur shoulder as cheap as the crest itself,
    # so smoothness could flatten a genuinely curved boundary into a short run.
    costs = 1 - np.clip(gradient / scale, 0, 2)
    if bone_line is not None:
        costs += .3 * (1 - sample(bone_line, x, y))
    costs[blocked] = np.inf
    costs[np.abs(rows) > 2, 0] = np.inf
    costs[np.abs(rows - end_v) > 2, -1] = np.inf
    previous = costs[:, 0].copy()
    parents = np.full(costs.shape, -1, np.int32)
    for col in range(1, columns):
        current = np.full(len(rows), np.inf)
        for row in range(len(rows)):
            lo, hi = max(0, row - 2), min(len(rows), row + 3)
            options = previous[lo:hi] + .1 * (np.arange(lo, hi) - row) ** 2
            # A row transition may not jump across a discontinuous segmentation
            # edge or turn backwards across the gap.
            dx, dy = x[row, col] - x[lo:hi, col-1], y[row, col] - y[lo:hi, col-1]
            options[(np.hypot(dx,dy) > 3.5) | (dx*across[0]+dy*across[1] < -.25)] = np.inf
            best = lo + int(np.argmin(options))
            current[row] = costs[row, col] + options[best - lo]
            parents[row, col] = best
        previous = current
    if not np.isfinite(previous).any():
        return None, 'no_connected_image_supported_path'
    row = int(np.argmin(previous)); path_rows = [row]
    for col in range(columns - 1, 0, -1):
        row = int(parents[row, col]); path_rows.append(row)
    path_rows.reverse(); ids = np.array(path_rows); cols = np.arange(columns)
    strengths = gradient[ids, cols]
    points = np.column_stack([x[ids, cols], y[ids, cols]])
    points[[0, -1]] = endpoints
    if (np.any(sample(union, points[:, 0][None], points[:, 1][None]) > 0)
        or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) > 3.5)
        or np.any(np.diff(points, axis=0) @ across < -.25)):
        return None, 'no_connected_image_supported_path'
    strengths = sample(gx, points[:, 0][None], points[:, 1][None])[0]*along[0] + sample(gy, points[:, 0][None], points[:, 1][None])[0]*along[1]
    # Refine staircase-shaped DP rows inside the same observed gap. Accept the
    # smooth subpixel path only if the original image and all masks independently
    # support it; retain the measured endpoints and never fabricate a fallback.
    raw_points = points.copy()
    refined = False
    if len(points) >= 5:
        smooth_rows = np.convolve(np.pad(np.array(path_rows, float), (2, 2), mode='edge'),
                                  [.0625, .25, .375, .25, .0625], mode='valid')
        smooth_rows[[0, -1]] = ids[[0, -1]]
        low = np.floor(smooth_rows).astype(int)
        high = np.minimum(low + 1, len(rows) - 1)
        fraction = smooth_rows - low
        candidate = np.column_stack([(1-fraction)*a[low, cols] + fraction*a[high, cols] for a in (x, y)])
        candidate[[0, -1]] = points[[0, -1]]
        candidate_strength = sample(gx, candidate[:, 0][None], candidate[:, 1][None])[0]*along[0] + sample(gy, candidate[:, 0][None], candidate[:, 1][None])[0]*along[1]
        candidate_contrast = sample(blurred, (candidate[:, 0]+2*along[0])[None], (candidate[:, 1]+2*along[1])[None])[0] - sample(blurred, (candidate[:, 0]-2*along[0])[None], (candidate[:, 1]-2*along[1])[None])[0]
        candidate_support = float(np.mean((candidate_strength >= 2) & (candidate_contrast >= 4)))
        if (np.all(candidate[:, 0] >= 1) and np.all(candidate[:, 0] < width-1)
            and np.all(candidate[:, 1] >= 1) and np.all(candidate[:, 1] < height-1)
            and not np.any(sample(union, candidate[:, 0][None], candidate[:, 1][None]) > 0)
            and np.all(np.linalg.norm(np.diff(candidate, axis=0), axis=1) <= 3.5)
            and np.all(np.diff(candidate, axis=0) @ across >= -.25)
            and candidate_support >= .55 and np.median(candidate_strength) >= 2):
            points, strengths, refined = candidate, candidate_strength, True
    contrast = sample(blurred, (points[:, 0] + 2 * along[0])[None], (points[:, 1] + 2 * along[1])[None])[0] - sample(blurred, (points[:, 0] - 2 * along[0])[None], (points[:, 1] - 2 * along[1])[None])[0]
    support = float(np.mean((strengths >= 2) & (contrast >= 4)))
    if support < .55 or float(np.median(strengths)) < 2:
        return None, 'weak_image_edge_evidence'
    return {'points': points.tolist(), 'evidence': {'supported_fraction': support,
        'median_directional_gradient': float(np.median(strengths)), 'median_contrast': float(np.median(contrast)),
        'method': 'mask_normalized_gap_dynamic_path_v3', 'bone_line_hint_used': bone_line is not None,
        'subpixel_refinement_accepted': refined,
        'endpoint_shift_pixels': float(np.max(np.linalg.norm(points[[0, -1]]-raw_points[[0, -1]], axis=1))),
        'landmark_endpoint_axial_error_pixels': max(abs(float((points[i]-crest) @ axis)) for i, crest, axis in ((0, crests[0], axes[0]), (-1, crests[1], axes[1]))),
        'full_gap_span_pixels': span, 'search_gap_width_range_pixels': [min(widths), max(widths)],
        'dense_vertex_count': len(points), 'fixed_width_strip_used': False},
        'surface_refs': [{'tooth_id': s['tooth_id'], 'surface_id': s['surface_id']} for s in (left, right)],
        'mask_indices': [li, ri], 'source': 'image_guided_proposal', 'review_status': 'needs_review'}, None


def propose_contours(original, localized, anatomy=None):
    result = {'status': 'unavailable', 'proposals': [], 'rejected_pairs': [],
        'requires_individual_review': False, 'reviewer_verification_optional': True,
        'experimental_unverified': True, 'clinical_validation': False,
        'limitation': 'Image-guided paths are proposals, not model-segmented or confirmed anatomical bone boundaries.',
        'bone_line_model_status': (anatomy or {}).get('model_status', 'unavailable')}
    teeth = localized.get('teeth', []); urls = localized.get('tooth_protection_mask_urls', [])
    height, width = original.shape[:2]
    if not teeth or not urls or (len(urls) < len(teeth) and any('tooth_mask_index' not in t for t in teeth)):
        result['reason'] = 'complete_tooth_masks_required'; return result
    if len(urls) != len(teeth) and any('tooth_mask_index' not in t for t in teeth):
        result['reason'] = 'tooth_mask_association_unavailable'; return result
    indices = [t.get('tooth_mask_index', i) for i, t in enumerate(teeth)]
    if len(set(indices)) != len(indices) or any(type(i) is not int or not 0 <= i < len(urls) for i in indices):
        result['reason'] = 'tooth_mask_association_unavailable'; return result
    try:
        masks = [decode_mask(url, width, height) for url in urls]
    except (ValueError, cv2.error):
        result['reason'] = 'invalid_tooth_masks'; return result
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) if original.ndim == 3 else original
    bone_line = None
    if anatomy and anatomy.get('model_status') == 'available' and anatomy.get('bone_overlay_url'):
        try:
            bone_line = decode_mask(anatomy['bone_overlay_url'], width, height).astype(np.float32)
        except (ValueError, cv2.error):
            pass
    def complete(surface):
        marks = surface.get('landmarks') or {}
        return all(isinstance(marks.get(k), (list, tuple)) and len(marks[k]) == 2
                   and all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in marks[k])
                   and 0 <= marks[k][0] < width and 0 <= marks[k][1] < height for k in ('cej', 'crest', 'apex'))
    surfaces = [[{**s, 'tooth_id': t['tooth_id']} for s in t.get('surfaces', []) if complete(s)] for t in teeth]
    if sum(bool(s) for s in surfaces) < 2:
        result.update(status='not_assessable', reason='no_complete_neighboring_landmarks')
        return result
    for li in range(len(teeth)):
        for ri in range(li + 1, len(teeth)):
            if not surfaces[li] or not surfaces[ri]: continue
            pairs = [(l, r) for l in surfaces[li] for r in surfaces[ri]]
            pairs.sort(key=lambda pair: np.linalg.norm(np.array(pair[0]['landmarks']['crest']) - pair[1]['landmarks']['crest']))
            proposal, reason = None, 'unresolved_interproximal_association'
            # A failed closest point association must not hide a different
            # image-supported facing surface pair on the same neighboring teeth.
            for left, right in pairs:
                proposal, reason = edge_path(gray, masks, left, right, indices[li], indices[ri], bone_line)
                if proposal is not None:
                    break
            if proposal is None:
                result['rejected_pairs'].append({'tooth_ids': [teeth[li]['tooth_id'], teeth[ri]['tooth_id']], 'reason': reason})
            else:
                proposal['contour_id'] = f"gap-{teeth[li]['tooth_id']}-{teeth[ri]['tooth_id']}"
                result['proposals'].append(proposal)
    result['status'] = 'experimental_proposals' if result['proposals'] else 'not_assessable'
    if not result['proposals']:
        result['reason'] = 'no_reliable_image_supported_boundary'
    return result
