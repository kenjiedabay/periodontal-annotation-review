from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from .model import PerioLandmarkNet
from .train import DEFAULT_MANIFEST, DEFAULT_ENCODER, seed_everything
from .training_data import PerioCropDataset
from .evaluation import decode_heatmaps
from .geometry import calculate_rbl
from .schema import LANDMARK_NAMES, TOOTH_CLASSES, OBJECT_CLASS_NAMES, rbl_indices

ROOT=Path(__file__).resolve().parents[3]
BASELINE=ROOT/'artifacts/perio-kpt-landmarks/gate2/pilot_fold0_30epoch_resumable_v1/best.pt'
PILOT=ROOT/'artifacts/perio-kpt-landmarks/gate5/pilot_fold0_geometry_target_v3/best.pt'

def evaluate(path, loader, device):
    model=PerioLandmarkNet(11); model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model_state_dict']); model.to(device).eval()
    errors=[]; by_l=defaultdict(list); by_c=defaultdict(list); rbl=defaultdict(list); invalid=defaultdict(int)
    with torch.inference_mode():
      for b in loader:
        images=b['image'].to(device); content=b['valid_content'].to(device)
        pred,_=decode_heatmaps(model(images).float().sigmoid(),content)
        for i in range(images.shape[0]):
          cls=int(b['class_id'][i]); avail=b['availability'][i].bool().tolist(); pp=pred[i].cpu().tolist(); tt=b['points'][i].tolist()
          for k,v in enumerate(avail):
            if v:
              e=float(np.linalg.norm(np.asarray(pp[k])-np.asarray(tt[k]))); errors.append(e); by_l[k].append(e); by_c[cls].append(e)
          truth=[tuple(x) if v else None for x,v in zip(tt,avail)]
          estimate=[tuple(x) for x in pp]
          for s in ('mesial','distal'):
            a=calculate_rbl(truth,s,indices=rbl_indices(cls,s)); q=calculate_rbl(estimate,s,indices=rbl_indices(cls,s))
            if a['status']=='assessable' and q['status']=='assessable': rbl[s].append(q['rbl_percent']-a['rbl_percent'])
            elif a['status']=='assessable': invalid[s]+=1
    diag=np.sqrt(2)*256; arr=np.asarray(errors); out={'overall':{'count':len(errors),'mean_pixel_error':float(arr.mean()),'pck_0.05':float((arr/diag<=.05).mean()),'pck_0.10':float((arr/diag<=.10).mean())},'per_landmark':{},'by_root_class':{},'rbl':{}}
    for k,n in enumerate(LANDMARK_NAMES):
      x=np.asarray(by_l[k]); out['per_landmark'][n]={'count':len(x),'mean_pixel_error':float(x.mean()) if len(x) else None}
    for c in sorted(TOOTH_CLASSES):
      x=np.asarray(by_c[c]); out['by_root_class'][OBJECT_CLASS_NAMES[c]]={'count':len(x),'mean_pixel_error':float(x.mean()) if len(x) else None}
    for s in ('mesial','distal'):
      x=np.asarray(rbl[s]); out['rbl'][s]={'count':len(x),'mae':float(np.abs(x).mean()) if len(x) else None,'rmse':float(np.sqrt((x*x).mean())) if len(x) else None,'invalid':invalid[s]}
    return out

def main():
  seed_everything(42); m=json.loads(DEFAULT_MANIFEST.read_text()); fold=m['folds'][0]; ds=PerioCropDataset(DEFAULT_MANIFEST,fold['validation_image_ids'],256,TOOTH_CLASSES); loader=DataLoader(ds,batch_size=4,shuffle=False,num_workers=0); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  report={'baseline':evaluate(BASELINE,loader,device),'geometry_pilot':evaluate(PILOT,loader,device)}
  (ROOT/'artifacts/perio-kpt-landmarks/gate5/pilot_fold0_geometry_target_v3/baseline_comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
