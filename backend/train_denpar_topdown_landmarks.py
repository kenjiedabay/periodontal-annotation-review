"""Exploratory oracle-tooth-crop CEJ/apex landmark pilot; Training/Validation only."""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
import cv2,numpy as np,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from train_bone_lines import ROOT,SmallUNet

DATA=ROOT/'datasets/sources/denpar/Dataset'; SIZE=256
def image_path(split,i):
 p=DATA/split/'Images'/f'{i}.jpg'
 if not p.exists() and split=='Training':p=ROOT/'dataset/raw'/f'{i}.jpg'
 return p
def rows(split):
 out=[]
 for f in sorted((DATA/split/'Key Points Annotations').glob('*.json')):
  if not f.stem.isdecimal():continue
  im=cv2.imread(str(image_path(split,f.stem)),0)
  if im is None:continue
  kp=json.loads(f.read_text(encoding='utf-8')); masks=[]
  for p in sorted((DATA/split/'Masks (Tooth-wise)'/f.stem).glob('*.png')):
   m=cv2.imread(str(p),0)>0
   if m.any():masks.append(m)
  if not masks:continue
  d=[cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,3) for m in masks]
  pts=[[],[]]
  for ci,(key,tol) in enumerate((('CEJ_Points',8),('Apex_Points',15))):
   for x,y in kp.get(key,[]):
    if 0<=round(x)<im.shape[1] and 0<=round(y)<im.shape[0]:
     j=int(np.argmin([z[round(y),round(x)] for z in d]))
     if d[j][round(y),round(x)]<=tol:pts[ci].append((j,float(x),float(y)))
  for j,m in enumerate(masks):
   yy,xx=np.nonzero(m); pad=round(.15*max(xx.max()-xx.min()+1,yy.max()-yy.min()+1)); box=(max(0,xx.min()-pad),max(0,yy.min()-pad),min(im.shape[1],xx.max()+pad+1),min(im.shape[0],yy.max()+pad+1))
   q=[[x,y] for c in pts for k,x,y in c if k==j]
   if q:out.append((f.stem,im,box,[[[x,y] for k,x,y in pts[c] if k==j] for c in range(2)]))
 return out
class Crops(Dataset):
 def __init__(self,r):self.r=r
 def __len__(self):return len(self.r)
 def __getitem__(self,n):
  i,im,(l,t,r,b),pts=self.r[n]; crop=im[t:b,l:r]; h,w=crop.shape; x=cv2.resize(crop,(SIZE,SIZE)).astype('float32')/255; target=np.zeros((2,SIZE,SIZE),'float32')
  for c,ps in enumerate(pts):
   for px,py in ps:cv2.circle(target[c],(min(SIZE-1,round((px-l)*SIZE/w)),min(SIZE-1,round((py-t)*SIZE/h))),3,1,-1)
  return torch.from_numpy(x[None]),torch.from_numpy(target)
def main():
 a=argparse.ArgumentParser();a.add_argument('--epochs',type=int,default=1);a.add_argument('--output',type=Path,required=True);o=a.parse_args();random.seed(42);np.random.seed(42);torch.manual_seed(42);o.output.mkdir(parents=True,exist_ok=False)
 tr,va=rows('Training'),rows('Validation');dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');m=SmallUNet();m.head=nn.Conv2d(8,2,1);m.to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.001);hist=[]
 for e in range(1,o.epochs+1):
  m.train();losses=[]
  for x,y in DataLoader(Crops(tr),batch_size=8,shuffle=True,num_workers=0):
   x,y=x.to(dev),y.to(dev);opt.zero_grad();z=m(x);p=nn.functional.binary_cross_entropy_with_logits(z,y,reduction='none');loss=(p*y).sum()/y.sum().clamp_min(1)+(p*(1-y)).sum()/(1-y).sum().clamp_min(1);loss.backward();opt.step();losses.append(float(loss.detach()))
  hist.append({'epoch':e,'loss':float(np.mean(losses))});torch.save({'state_dict':m.state_dict(),'size':SIZE,'epoch':e},o.output/'last.pt')
 (o.output/'report.json').write_text(json.dumps({'train_crops':len(tr),'validation_crops':len(va),'history':hist,'test_used':False,'labeling':'nearest-mask geometric proxy'},indent=2))
if __name__=='__main__':main()
