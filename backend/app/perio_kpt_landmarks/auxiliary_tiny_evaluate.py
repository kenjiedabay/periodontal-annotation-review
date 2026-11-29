"""Evaluate tiny-set landmark and anatomical validity before/after overfit."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from .auxiliary import PerioLandmarkAuxNet
from .evaluation import decode_heatmaps
from .geometry import calculate_rbl
from .model import balanced_masked_heatmap_loss
from .train import DEFAULT_ENCODER, DEFAULT_MANIFEST, seed_everything
from .training_data import PerioCropDataset

def evaluate(model, loader, device):
    model.eval(); errors=[]; invalid=0; assessable=0
    with torch.inference_mode():
        for batch in loader:
            image=batch['image'].to(device); content=batch['valid_content'].to(device)
            out=model(image); points,_=decode_heatmaps(out['heatmaps'].sigmoid(),content)
            for i in range(len(points)):
                pred=points[i].cpu().tolist(); truth=batch['points'][i].tolist(); avail=batch['availability'][i].bool().tolist()
                for p,t,ok in zip(pred,truth,avail):
                    if ok: errors.append(float(np.linalg.norm(np.asarray(p)-np.asarray(t))))
                predicted=[tuple(p) for p in pred]
                for surface in ('mesial','distal'):
                    result=calculate_rbl(predicted,surface,indices=None)
                    if result['status']=='assessable': assessable+=1
                    else: invalid+=1
    return {'mean_landmark_error_pixels':float(np.mean(errors)) if errors else None,'invalid_geometry_count':invalid,'assessable_surface_count':assessable}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=None)
    args = parser.parse_args()
    root=Path(__file__).resolve().parents[3]
    run=(args.run if args.run is not None else root/'artifacts/perio-kpt-landmarks/gate5/auxiliary_tiny_overfit').resolve()
    payload=torch.load(run/'best.pt',map_location='cpu',weights_only=False); manifest=json.loads(DEFAULT_MANIFEST.read_text(encoding='utf-8')); fold=manifest['folds'][0]; data=PerioCropDataset(DEFAULT_MANIFEST,fold['train_image_ids'],256,{0,1,2},augment=False); loader=DataLoader(Subset(data,list(range(8))),batch_size=2,shuffle=False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); initial=PerioLandmarkAuxNet(); initial.landmark.load_encoder(DEFAULT_ENCODER); initial.to(device); final=PerioLandmarkAuxNet(); final.load_state_dict(payload['model_state']); final.to(device)
    report={'initial':evaluate(initial,loader,device),'final':evaluate(final,loader,device),'pass_landmark_error':False,'pass_anatomical_validity':False}
    report['pass_landmark_error']=report['final']['mean_landmark_error_pixels'] < report['initial']['mean_landmark_error_pixels']; report['pass_anatomical_validity']=report['final']['invalid_geometry_count'] <= report['initial']['invalid_geometry_count']; report['overall_pass']=report['pass_landmark_error'] and report['pass_anatomical_validity']; (run/'tiny_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
