"""Paired V2/V3 validation comparison and blinded dentist-review export."""
from __future__ import annotations
import csv,json,random
from pathlib import Path
import cv2,numpy as np,torch
from app.perio_kpt_landmarks.model import PerioLandmarkNet
from train_bone_lines import ROOT,SmallUNet,records

OUT=ROOT/'artifacts/denpar-bone-line/v2_v3_comparison_final';REVIEW=OUT/'dentist_review/reviewer_bundle'
def prepared(item,size,clahe):
 im=cv2.imread(str(item['image']),0);h,w=im.shape;s=min(size/w,size/h);rw,rh=round(w*s),round(h*s);ox,oy=(size-rw)//2,(size-rh)//2;res=cv2.resize(im,(rw,rh));res=cv2.createCLAHE(2.,(8,8)).apply(res) if clahe else res
 canvas=np.zeros((size,size),np.uint8);canvas[oy:oy+rh,ox:ox+rw]=res;gt=np.zeros_like(canvas);valid=np.zeros_like(canvas);valid[oy:oy+rh,ox:ox+rw]=1
 for line in item['lines']:
  p=np.asarray([[round(x*s)+ox,round(y*s)+oy] for x,y in line],np.int32)
  if len(p)>1:cv2.polylines(gt,[p],False,1,3,cv2.LINE_AA)
 return canvas,gt,valid
def measure(pred,gt,valid):
 pred=(pred>0)&(valid>0);truth=gt>0;tol=max(1,round(.015625*len(gt)));k=2*tol+1;near_t=cv2.dilate(truth.astype(np.uint8),np.ones((k,k),np.uint8))>0;near_p=cv2.dilate(pred.astype(np.uint8),np.ones((k,k),np.uint8))>0
 precision=(pred&near_t).sum()/max(1,pred.sum());recall=(truth&near_p).sum()/max(1,truth.sum());f1=2*precision*recall/max(1e-9,precision+recall);diag=len(gt)*np.sqrt(2)
 if not pred.any() or not truth.any():return {'precision':precision,'recall':recall,'f1':f1,'p2g':1.,'g2p':1.,'symmetric':1.}
 p2g=float(cv2.distanceTransform((~truth).astype(np.uint8),cv2.DIST_L2,5)[pred].mean())/diag;g2p=float(cv2.distanceTransform((~pred).astype(np.uint8),cv2.DIST_L2,5)[truth].mean())/diag
 return {'precision':precision,'recall':recall,'f1':f1,'p2g':p2g,'g2p':g2p,'symmetric':(p2g+g2p)/2}
def main():
 OUT.mkdir(parents=True,exist_ok=True);REVIEW.mkdir(parents=True,exist_ok=True);items=records('Validation');device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
 p2=torch.load(ROOT/'models/bone_line_unet_256_v2_pilot/best.pt',map_location='cpu',weights_only=True);v2=SmallUNet().to(device).eval();v2.load_state_dict(p2['state_dict'])
 p3=torch.load(ROOT/'models/bone_line_resnet18_unet_384_v3_pilot_retry3/best.pt',map_location='cpu',weights_only=True);v3=PerioLandmarkNet(1).to(device).eval();v3.load_state_dict(p3['state_dict'])
 rows=[]
 with torch.inference_mode():
  for item in items:
   models=[]
   for name,size,clahe,model,th in [('v2',256,False,v2,p2['threshold']),('v3',384,True,v3,p3['threshold'])]:
    image,gt,valid=prepared(item,size,clahe);tensor=torch.from_numpy(image.astype(np.float32)/255)[None,None].repeat(1,3 if name=='v3' else 1,1,1).to(device);prob=model(tensor).sigmoid()[0,0].cpu().numpy();pred=(prob>=th).astype(np.uint8)*valid;models.append((name,measure(pred,gt,valid),image,gt,pred))
   rows.append({'image_id':item['id'],**{name:m for name,m,*_ in models},'_v3_visual':models[1][2:]})
 summary={name:{key:float(np.mean([r[name][key] for r in rows])) for key in ('precision','recall','f1','p2g','g2p','symmetric')} for name in ('v2','v3')}
 ranked=sorted(rows,key=lambda r:r['v3']['symmetric']);chosen=ranked[:4]+ranked[len(ranked)//2-2:len(ranked)//2+2]+ranked[-4:];random.Random(42).shuffle(chosen);key=[]
 with (REVIEW/'review_form.csv').open('w',newline='',encoding='utf-8') as f:
  writer=csv.writer(f);writer.writerow(['case_id','bone_line_correct','anatomically_plausible','continuity_acceptable','false_lines_present','missing_lines_present','assessable','reason','comments'])
  for i,row in enumerate(chosen,1):
   case=f'BL-{i:02d}';image,gt,pred=row.pop('_v3_visual');overlay=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR);overlay[pred>0]=(0,176,255);cv2.imwrite(str(REVIEW/f'{case}.png'),overlay);writer.writerow([case,'','','','','','','','']);key.append({'case_id':case,'image_id':row['image_id'],'selection_rank':'best' if row in ranked[:4] else 'worst' if row in ranked[-4:] else 'typical','v3_metrics':row['v3']})
 (REVIEW/'README.md').write_text('# Blinded DenPAR V3 bone-line review\n\nReview the orange predicted bone-level lines without access to model version, ground truth, or selection category. Complete `review_form.csv`. Do not infer diagnosis, severity, or treatment.\n')
 (OUT/'analyst_blinding_key.json').write_text(json.dumps(key,indent=2));report={'scope':'paired official DenPAR validation; no test use','images':len(rows),'standardized_tolerance_fraction_of_width':.015625,'summary':summary,'decision':{'v3_improves_f1':summary['v3']['f1']>summary['v2']['f1'],'v3_improves_geometry':summary['v3']['symmetric']<summary['v2']['symmetric'],'promote':summary['v3']['f1']>summary['v2']['f1'] and summary['v3']['symmetric']<summary['v2']['symmetric']},'expert_review_status':'pending','reviewer_bundle':str(REVIEW)}
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
