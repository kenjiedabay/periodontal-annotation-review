#!/usr/bin/env python3
"""Train a synthetic-only conditional follow-up image generator for DenPAR pairs."""
from __future__ import annotations
import argparse,csv,json,random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'datasets/sources/denpar_periodontitis_longitudinal_synthetic'
OUT=ROOT/'artifacts/denpar-synthetic-followup-generator-v1'

class Pairs(Dataset):
 def __init__(self,rows,size=64): self.rows,self.size=rows,size
 def __len__(self): return len(self.rows)
 def im(self,p):
  with Image.open(SOURCE/p) as x:return np.asarray(x.convert('L').resize((self.size,self.size),Image.Resampling.BILINEAR),np.float32)/255
 def __getitem__(self,i):
  r=self.rows[i]; b,f=self.im(r['baseline_file']),self.im(r['followup_file']); delta=float(r['abs_delta_px'])/260; severe=1. if r['sev_to']=='severe' else 0.
  c=np.stack([b,np.full_like(b,delta),np.full_like(b,severe)]);return torch.from_numpy(c),torch.from_numpy(f[None])

class Generator(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(3,32,5,2,2),nn.ReLU(),nn.Conv2d(32,64,3,2,1),nn.ReLU(),nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,1,4,2,1),nn.Sigmoid())
 def forward(self,x): return self.net(x)

def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--epochs',type=int,default=50);p.add_argument('--patience',type=int,default=10);a=p.parse_args()
 if OUT.exists():raise FileExistsError(OUT)
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(min(4,torch.get_num_threads()))
 rows=list(csv.DictReader((SOURCE/'pairs.csv').open()));tr=[r for r in rows if r['denpar_split']=='Training'];va=[r for r in rows if r['denpar_split']=='Validation']
 if {r['baseline_id'] for r in tr}&{r['baseline_id'] for r in va}:raise ValueError('baseline leakage')
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');m=Generator().to(dev);opt=torch.optim.Adam(m.parameters(),1e-3);loss=nn.L1Loss();tl=DataLoader(Pairs(tr),128,True,num_workers=0);vl=DataLoader(Pairs(va),128,num_workers=0);OUT.mkdir(parents=True);best=1e9;stale=0;hist=[]
 for e in range(1,a.epochs+1):
  m.train()
  for x,y in tl: opt.zero_grad();z=m(x.to(dev));q=loss(z,y.to(dev));q.backward();opt.step()
  m.eval();v=[]
  with torch.no_grad():
   for x,y in vl:v.append(float(loss(m(x.to(dev)),y.to(dev)).item()))
  score=float(np.mean(v));hist.append({'epoch':e,'validation_l1':score});print(json.dumps(hist[-1]),flush=True)
  if score<best:best,stale=score,0;torch.save({'state_dict':m.state_dict(),'size':64,'status':'SYNTHETIC_DEMONSTRATION_ONLY'},OUT/'best.pt')
  else:stale+=1
  if stale>=a.patience:break
 (OUT/'report.json').write_text(json.dumps({'status':'SYNTHETIC_DEMONSTRATION_ONLY','task':'conditional baseline plus selected synthetic scenario to synthetic follow-up image','training_pairs':len(tr),'validation_pairs':len(va),'testing_pairs_untouched':len([r for r in rows if r['denpar_split']=='Testing']),'best_validation_l1':best,'epochs_completed':len(hist),'history':hist,'limitations':['Generated output is an illustrative synthetic scenario, not a patient forecast or clinical evidence.']},indent=2)+'\n')
if __name__=='__main__':main()
