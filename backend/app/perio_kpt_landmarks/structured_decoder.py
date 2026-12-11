"""Joint top-k anatomical decoder for Perio-KPT heatmaps."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import itertools
import numpy as np
import torch
from .schema import LANDMARK_INDEX

FAMILIES=((LANDMARK_INDEX['CEJ-m'],LANDMARK_INDEX['CEJ-d']),
          (LANDMARK_INDEX['BL-m'],LANDMARK_INDEX['BL-d']),
          (LANDMARK_INDEX['RL-m'],LANDMARK_INDEX['RL-d']))


@dataclass(frozen=True)
class StructuredDecoderConfig:
    """Explicit settings for one frozen decoder candidate."""
    top_k: int = 5
    nms_radius_px: int = 8
    minimum_pair_separation_px: float = 5.0
    maximum_pair_candidates: int = 20
    uncertain_margin: float = .005

    def validate(self):
        if self.top_k < 1 or self.nms_radius_px < 1 or self.maximum_pair_candidates < 1:
            raise ValueError('top_k, nms_radius_px, and maximum_pair_candidates must be positive')
        if self.minimum_pair_separation_px < 0 or self.uncertain_margin < 0:
            raise ValueError('separation and uncertainty margin must be non-negative')

    def as_dict(self):
        return asdict(self)


STRICT_V1 = StructuredDecoderConfig()
COVERAGE_CANDIDATES_V2 = {
    'coverage_top8_radius6_sep4': StructuredDecoderConfig(8, 6, 4.0, 40),
    'coverage_top10_radius4_sep3': StructuredDecoderConfig(10, 4, 3.0, 60),
}

def topk_peaks(channel:np.ndarray,valid:np.ndarray,k:int=5,radius:int=8):
    work=channel.copy();work[~valid]=-np.inf;answer=[]
    for _ in range(k):
        flat=int(np.argmax(work));score=float(work.flat[flat])
        if not np.isfinite(score):break
        y,x=np.unravel_index(flat,work.shape);answer.append((np.array([float(x),float(y)]),score));yy,xx=np.ogrid[:work.shape[0],:work.shape[1]];work[(xx-x)**2+(yy-y)**2<radius**2]=-np.inf
    return answer

def _geometry(cej,bone,root):
    axis=root-cej;length=float(np.linalg.norm(axis))
    if length<5:return None
    vector=bone-cej;fraction=float(np.dot(vector,axis)/(length*length));perpendicular=float(abs(axis[0]*vector[1]-axis[1]*vector[0])/length)
    if fraction<0 or fraction>1.25:return None
    return max(0.,1.-perpendicular/max(8.,.35*length))

def decode_structured(probabilities:torch.Tensor,valid_content:torch.Tensor,class_ids:torch.Tensor,k:int=5,uncertain_margin:float=.005,config:StructuredDecoderConfig|None=None):
    if config is None:
        config = StructuredDecoderConfig(top_k=k, uncertain_margin=uncertain_margin)
    config.validate()
    outputs=[]
    for item in range(probabilities.shape[0]):
        values=probabilities[item].detach().cpu().numpy();valid=valid_content[item].bool().cpu().numpy();peaks=[topk_peaks(values[i],valid,config.top_k,config.nms_radius_px) for i in range(values.shape[0])]
        baseline=[p[0][0] for p in peaks];class_id=int(class_ids[item]);pairs=[]
        family_count=2 if class_id==0 else 3
        for left,right in FAMILIES[:family_count]:
            candidates=[]
            for a,b in itertools.product(peaks[left],peaks[right]):
                separation=float(np.linalg.norm(a[0]-b[0]))
                if separation>=config.minimum_pair_separation_px:candidates.append((a,b,(a[1]+b[1])/2+.08*min(1.,separation/64)))
            pairs.append(sorted(candidates,key=lambda x:x[2],reverse=True)[:config.maximum_pair_candidates])
        root_c=peaks[LANDMARK_INDEX['RL-c']][:5] if class_id==0 else [(None,0.)]
        solutions=[]
        for combination in itertools.product(*pairs,root_c):
            chosen_pairs=combination[:-1];central=combination[-1];signs=[np.sign(pair[0][0][0]-pair[1][0][0]) for pair in chosen_pairs];consistency=sum(sign==signs[0] for sign in signs)/len(signs)
            selected=[x.copy() for x in baseline];score=sum(pair[2] for pair in chosen_pairs)/len(chosen_pairs)+.15*consistency
            for (left,right),pair in zip(FAMILIES,chosen_pairs):selected[left],selected[right]=pair[0][0],pair[1][0]
            if class_id==0:selected[LANDMARK_INDEX['RL-c']]=central[0];score+=.1*central[1]
            roots=(selected[6],selected[6]) if class_id==0 else (selected[2],selected[5]);geometries=(_geometry(selected[0],selected[1],roots[0]),_geometry(selected[3],selected[4],roots[1]))
            if any(x is None for x in geometries):continue
            score+=.12*sum(geometries)/2;solutions.append((score,selected))
        solutions.sort(key=lambda x:x[0],reverse=True)
        if not solutions:outputs.append({'points':baseline,'status':'not_assessable','reason':'no_plausible_joint_assignment','margin':None,'config':config.as_dict()});continue
        margin=solutions[0][0]-solutions[1][0] if len(solutions)>1 else float('inf');outputs.append({'points':solutions[0][1],'status':'acceptable' if margin>=config.uncertain_margin else 'uncertain','reason':None if margin>=config.uncertain_margin else 'competing_joint_assignments','margin':margin,'config':config.as_dict()})
    return outputs
