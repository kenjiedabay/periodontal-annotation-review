from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from .model import PerioLandmarkNet, balanced_masked_heatmap_loss
from .auxiliary import target_guided_anatomical_consistency_loss
from .train import DEFAULT_MANIFEST
from .training_data import PerioCropDataset
from .schema import LANDMARK_INDEX, LANDMARK_NAMES, TOOTH_CLASSES, OBJECT_CLASS_NAMES

ROOT=Path(__file__).resolve().parents[3]
BASELINE=ROOT/'artifacts/perio-kpt-landmarks/gate2/pilot_fold0_30epoch_resumable_v1/best.pt'
PILOT=ROOT/'artifacts/perio-kpt-landmarks/gate5/pilot_fold0_geometry_target_v3/best.pt'

def run_model(path, loader, device):
 model=PerioLandmarkNet(11);model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model_state_dict']);model.to(device).eval(); out=[]
 with torch.inference_mode():
  for b in loader:
   im=b['image'].to(device);t=b['target'].to(device);a=b['availability'].to(device);c=b['valid_content'].to(device);p=model(im);heat,parts=balanced_masked_heatmap_loss(p,t,a,c);geom=target_guided_anatomical_consistency_loss(p,b['points'].to(device),a,b['class_id'].to(device),c)
   out.append({'record_ids':list(b['record_id']),'heat':float(heat),'geometry':float(geom),'foreground':float(parts['foreground'][parts['visible']].mean()),'background':float(parts['background'][parts['visible']].mean())})
 return out

def main():
 m=json.loads(DEFAULT_MANIFEST.read_text());f=m['folds'][0];ds=PerioCropDataset(DEFAULT_MANIFEST,f['validation_image_ids'],256,TOOTH_CLASSES);loader=DataLoader(ds,batch_size=4,shuffle=False,num_workers=0);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 report={'scope':'read-only paired fold-0 validation ablation','baseline':run_model(BASELINE,loader,device),'geometry_pilot':run_model(PILOT,loader,device),'interpretation':{'baseline_active':True,'geometry_pilot_not_selected':True,'label_ambiguity_requires_expert_review':True}}
 path=ROOT/'artifacts/perio-kpt-landmarks/gate5/pilot_fold0_geometry_target_v3/root_failure_ablation.json';path.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
