"""Validation-only calibration of the existing DenPAR bone-line checkpoint."""
from __future__ import annotations
import json
from pathlib import Path
import cv2, numpy as np, torch
from app.anatomy_prediction import ROOT, SmallUNet, _thin_bone_line

DATA=ROOT/'DenPAR Radiographs Dataset/Dataset/Validation'
OUTPUT=ROOT/'artifacts/denpar-bone-line/calibration_v1'

def ground_truth(annotation:dict,w:int,h:int,size:int=256):
    target=np.zeros((size,size),np.uint8);sx,sy=size/w,size/h
    for line in annotation.get('Bone_Lines',[]):
        pts=np.asarray([[round(p[0]*sx),round(p[1]*sy)] for p in line],np.int32)
        if len(pts)>1:cv2.polylines(target,[pts],False,1,1,cv2.LINE_8)
    return target

def distances(source,target):
    if not source.any() or not target.any():return np.asarray([],dtype=float)
    field=cv2.distanceTransform((1-target).astype(np.uint8),cv2.DIST_L2,5)
    return field[source>0]

def main():
    OUTPUT.mkdir(parents=True,exist_ok=True);checkpoint=torch.load(ROOT/'models/bone_line_unet_256/best.pt',map_location='cpu',weights_only=True)
    model=SmallUNet(1).eval();model.load_state_dict(checkpoint['state_dict']);thresholds=[.55,.60,.65,.70,.75,.80,.85]
    totals={str(t):{'pred':0,'gt':0,'pred_near':0,'gt_near':0,'p2g':[],'g2p':[]} for t in thresholds};tol=6
    annotations=sorted((DATA/'Bone Level Annotations').glob('*.json'))
    with torch.inference_mode():
        for path in annotations:
            ann=json.loads(path.read_text())
            if 'Image_id' not in ann: continue
            image=cv2.imread(str(DATA/'Images'/ann['Image_id']),cv2.IMREAD_GRAYSCALE)
            if image is None:continue
            gt=ground_truth(ann,image.shape[1],image.shape[0]);inp=cv2.resize(image,(256,256)).astype(np.float32)/255
            prob=model(torch.from_numpy(inp[None,None])).sigmoid()[0,0].numpy()
            for threshold in thresholds:
                pred=_thin_bone_line((prob>=threshold).astype(np.uint8));p2g=distances(pred,gt);g2p=distances(gt,pred);item=totals[str(threshold)]
                item['pred']+=len(p2g);item['gt']+=len(g2p);item['pred_near']+=int((p2g<=tol).sum());item['gt_near']+=int((g2p<=tol).sum());item['p2g'].extend(p2g.tolist());item['g2p'].extend(g2p.tolist())
    rows=[]
    for threshold in thresholds:
        x=totals[str(threshold)];precision=x['pred_near']/max(1,x['pred']);recall=x['gt_near']/max(1,x['gt']);f1=2*precision*recall/max(1e-12,precision+recall)
        rows.append({'threshold':threshold,'tolerance_pixels_at_256':tol,'precision':precision,'recall':recall,'f1':f1,
          'prediction_to_truth_mean_px':float(np.mean(x['p2g'])),'truth_to_prediction_mean_px':float(np.mean(x['g2p'])),
          'truth_to_prediction_p95_px':float(np.percentile(x['g2p'],95))})
    best=max(rows,key=lambda x:x['f1']);report={'scope':'existing checkpoint; validation-only; no training or test use','validation_images':len(annotations),'rows':rows,'selected':best,
      'old_threshold':checkpoint['threshold'],'measurement_note':'Distances are measured at 256x256 and must be scaled to original pixels.'}
    (OUTPUT/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
