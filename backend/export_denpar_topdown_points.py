"""Export fixed-threshold oracle-crop top-down predictions in original coordinates."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import cv2,numpy as np,torch
from torch import nn
from train_bone_lines import SmallUNet
from train_denpar_topdown_landmarks import rows,SIZE
def main():
 a=argparse.ArgumentParser();a.add_argument('--checkpoint',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--threshold',type=float,default=.5);o=a.parse_args()
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); m=SmallUNet();m.head=nn.Conv2d(8,2,1);m.load_state_dict(torch.load(o.checkpoint,map_location='cpu',weights_only=True)['state_dict']);m.to(dev).eval();out={}
 with torch.inference_mode():
  for iid,im,(l,t,r,b),_ in rows('Validation'):
   crop=cv2.resize(im[t:b,l:r],(SIZE,SIZE)).astype('float32')/255; p=m(torch.from_numpy(crop[None,None]).to(dev)).sigmoid()[0].cpu().numpy(); h,w=b-t,r-l; entry=out.setdefault(iid,{'cej':[],'apex':[]})
   for c,key,limit in ((0,'cej',2),(1,'apex',1)):
    q=p[c];mx=cv2.dilate(q,np.ones((9,9),np.uint8));n,lab=cv2.connectedComponents(((q>=o.threshold)&(q>=mx-1e-6)).astype('uint8'));cand=[]
    for z in range(1,n):
     ys,xs=np.where(lab==z);k=np.argmax(q[ys,xs]);cand.append((q[ys[k],xs[k]],xs[k],ys[k]))
    for s,x,y in sorted(cand,reverse=True)[:limit]:entry[key].append([float(l+x*w/SIZE),float(t+y*h/SIZE),float(s)])
 o.out.parent.mkdir(parents=True,exist_ok=True);o.out.write_text(json.dumps(out),encoding='utf-8');print(json.dumps({'images':len(out),'output':str(o.out),'threshold':o.threshold}))
if __name__=='__main__':main()
