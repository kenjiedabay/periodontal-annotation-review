"""No-training fold-0 DenPAR predicted-box evaluation of the direct RBL model."""
from __future__ import annotations
import json
from pathlib import Path
import cv2, numpy as np, torch
from .data import annotation_points_original, load_image, parse_label
from .geometry import calculate_rbl, expand_box, make_letterbox_transform, normalized_box_to_xyxy
from .rbl_regression import PerioRBLRegressor, categorized_rbl
from .schema import TOOTH_CLASSES, rbl_indices
from .train import DEFAULT_MANIFEST
from app.tooth_segmentation import service as detector

ROOT=Path(__file__).resolve().parents[3]
PILOT=ROOT/'artifacts/perio-kpt-landmarks/gate4/rbl_regression_pilot_fold0_v1'
OUTPUT=PILOT/'connected_evaluation'

def iou(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]);x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    return inter/max(1e-9,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def crop_tensor(image, box):
    h,w=image.shape; expanded=expand_box(box,w,h,.20); t=make_letterbox_transform(expanded,w,h,256)
    x1,y1,_,_=t.crop_xyxy; affine=np.asarray([[t.scale,0,t.offset_x-t.scale*x1],[0,t.scale,t.offset_y-t.scale*y1]],np.float32)
    crop=cv2.warpAffine(image,affine,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return torch.from_numpy(crop.astype(np.float32)/255).unsqueeze(0).repeat(3,1,1)

def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);manifest=json.loads(DEFAULT_MANIFEST.read_text());fold=manifest['folds'][0]
    sources={s['image_id']:s for s in manifest['sources']};cal=json.loads((PILOT/'calibration.json').read_text())
    payload=torch.load(PILOT/'best.pt',map_location='cpu',weights_only=False);model=PerioRBLRegressor();model.load_state_dict(payload['model_state_dict'])
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');model.to(device).eval();rows=[];missed=[]
    for image_id in fold['validation_image_ids']:
        source=sources[image_id];image=load_image(ROOT/source['image_path']);annotations,_=parse_label(ROOT/source['label_path'])
        annotations=[a for a in annotations if a.class_id in TOOTH_CLASSES]
        response=detector.predict(image_id,cv2.cvtColor(image,cv2.COLOR_GRAY2BGR));pred=response.get('instances',[]);used=set();h,w=image.shape
        for ann in annotations:
            gt_box=normalized_box_to_xyxy(ann.normalized_box,w,h); ranked=sorted(((iou(gt_box,p['bbox']),j,p) for j,p in enumerate(pred) if j not in used),reverse=True,key=lambda x:x[0])
            if not ranked or ranked[0][0]<.5: missed.append({'record_id':ann.record_id,'best_iou':ranked[0][0] if ranked else 0});continue
            overlap,j,det=ranked[0];used.add(j);tensor=crop_tensor(image,det['bbox']).unsqueeze(0).to(device)
            classes=torch.tensor([ann.class_id],device=device)
            with torch.inference_mode(): value=model(tensor,classes)[0].cpu().tolist(); alternatives=[model(tensor,torch.tensor([c],device=device))[0].cpu().tolist() for c in range(3)]
            truth_points=annotation_points_original(ann,w,h)
            for s,surface in enumerate(('mesial','distal')):
                truth=calculate_rbl(truth_points,surface,indices=rbl_indices(ann.class_id,surface))
                if truth['status']!='assessable':continue
                radius=cal['error_radius_percentage_points'][surface]; category=categorized_rbl(value[s],radius)
                spread=max(x[s] for x in alternatives)-min(x[s] for x in alternatives)
                rows.append({'record_id':ann.record_id,'surface':surface,'class_id':ann.class_id,'detector_iou':overlap,
                  'truth':truth['rbl_percent'],'prediction':value[s],'error':value[s]-truth['rbl_percent'],
                  'category':category,'root_class_prediction_spread':spread})
    result={}
    for surface in ('mesial','distal'):
        selected=[r for r in rows if r['surface']==surface];e=np.asarray([r['error'] for r in selected]);accepted=[r for r in selected if r['category']['status']=='acceptable']
        result[surface]={'paired_count':len(selected),'mae_percentage_points':float(np.abs(e).mean()) if len(e) else None,
          'rmse_percentage_points':float(np.sqrt(np.square(e).mean())) if len(e) else None,'acceptable_count':len(accepted),
          'acceptable_coverage':len(accepted)/max(1,len(selected)),'mean_root_class_spread':float(np.mean([r['root_class_prediction_spread'] for r in selected])) if selected else None}
    report={'condition':'B: DenPAR predicted tooth box -> 20% expanded crop -> direct RBL model','matched_teeth':len({r['record_id'] for r in rows}),
      'missed_teeth':len(missed),'minimum_match_iou':.5,'metrics':result,
      'root_class_note':'Ground-truth root class used only to isolate detector-crop error; frontend has no validated root-class input.',
      'frontend_ready':False,'reasons':['category coverage must be adequate','root-class inference is not validated','dentist label review remains incomplete']}
    (OUTPUT/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));(OUTPUT/'missed.json').write_text(json.dumps(missed,indent=2));(OUTPUT/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
