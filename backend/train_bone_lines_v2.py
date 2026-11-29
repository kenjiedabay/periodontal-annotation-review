"""Low-resource DenPAR bone-line V2 pilot; preserves the V1 checkpoint."""
#train_bone_lines_v2.py
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import cv2,numpy as np,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from app.perio_kpt_landmarks.thermal import ThermalMonitor
from train_bone_lines import ROOT,SmallUNet,records

class LetterboxLines(Dataset):
 def __init__(self,items,size=256):self.items,self.size=items,size
 def __len__(self):return len(self.items)
 def __getitem__(self,index):
  item=self.items[index];image=cv2.imread(str(item['image']),cv2.IMREAD_GRAYSCALE);h,w=image.shape;s=min(self.size/w,self.size/h);rw,rh=round(w*s),round(h*s);ox,oy=(self.size-rw)//2,(self.size-rh)//2
  canvas=np.zeros((self.size,self.size),np.uint8);canvas[oy:oy+rh,ox:ox+rw]=cv2.resize(image,(rw,rh));target=np.zeros_like(canvas)
  for line in item['lines']:
   pts=np.asarray([[round(x*s)+ox,round(y*s)+oy] for x,y in line],np.int32)
   if len(pts)>1:cv2.polylines(target,[pts],False,1,3,cv2.LINE_AA)
  valid=np.zeros_like(canvas);valid[oy:oy+rh,ox:ox+rw]=1
  return torch.from_numpy(canvas[None].astype(np.float32)/255),torch.from_numpy(target[None].astype(np.float32)),torch.from_numpy(valid[None].astype(np.float32))

def loss_fn(logits,target,valid):
 prob=logits.sigmoid();positive=target>0;negative=~positive.bool();bce=nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')
 pt=torch.where(positive,prob,1-prob);alpha=torch.where(positive,torch.tensor(.75,device=logits.device),torch.tensor(.25,device=logits.device));focal=(alpha*(1-pt).square()*bce*valid).sum()/valid.sum().clamp_min(1)
 tp=(prob*target*valid).sum();fp=(prob*(1-target)*valid).sum();fn=((1-prob)*target*valid).sum();tversky=1-(tp+1)/(tp+.70*fp+.30*fn+1)
 return focal+tversky

def metrics(model,loader,device,threshold):
 mp=pt=mt=tt=0
 with torch.inference_mode():
  for image,target,valid in loader:
   pred=(model(image.to(device)).sigmoid()>=threshold).cpu()&valid.bool();truth=target.bool();radius=6;kernel=13
   near_t=nn.functional.max_pool2d(truth.float(),kernel,1,radius).bool();near_p=nn.functional.max_pool2d(pred.float(),kernel,1,radius).bool();mp+=(pred&near_t).sum().item();pt+=pred.sum().item();mt+=(truth&near_p).sum().item();tt+=truth.sum().item()
 precision=mp/max(1,pt);recall=mt/max(1,tt);return {'precision':precision,'recall':recall,'f1':2*precision*recall/max(1e-12,precision+recall)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=5);p.add_argument('--output',type=Path,default=ROOT/'models/bone_line_unet_256_v2_pilot');a=p.parse_args()
 if not 1<=a.epochs<=5:raise ValueError('V2 pilot is limited to five epochs')
 if a.output.exists() and any(a.output.iterdir()):raise FileExistsError(f'immutable output exists: {a.output}')
 a.output.mkdir(parents=True);random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');train=LetterboxLines(records('Training'));val=LetterboxLines(records('Validation'));g=torch.Generator().manual_seed(42)
 opts=dict(batch_size=4,num_workers=2,pin_memory=device.type=='cuda',persistent_workers=True);tl=DataLoader(train,shuffle=True,generator=g,**opts);vl=DataLoader(val,shuffle=False,**opts)
 model=SmallUNet().to(device);source=torch.load(ROOT/'models/bone_line_unet_256/best.pt',map_location='cpu',weights_only=True);model.load_state_dict(source['state_dict']);optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
 monitor=ThermalMonitor(a.output/'gpu_telemetry.csv',72,65,78,30);monitor.start();started=time.perf_counter();history=[];best=-1
 try:
  for epoch in range(1,a.epochs+1):
   model.train();losses=[]
   for image,target,valid in tl:
    if not monitor.wait_if_hot():raise RuntimeError('thermal_stop')
    image,target,valid=image.to(device),target.to(device),valid.to(device);optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda',enabled=device.type=='cuda'):loss=loss_fn(model(image),target,valid)
    if not torch.isfinite(loss):raise FloatingPointError('non-finite loss')
    scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(optimizer);scaler.update();losses.append(float(loss));time.sleep(.05)
   candidates=[(t,metrics(model,vl,device,t)) for t in (.5,.6,.7,.75,.8,.85,.9)];threshold,m=max(candidates,key=lambda x:x[1]['f1']);row={'epoch':epoch,'loss':float(np.mean(losses)),'threshold':threshold,**m};history.append(row);print(json.dumps(row),flush=True)
   if m['f1']>best:best=m['f1'];torch.save({'state_dict':model.state_dict(),'size':256,'epoch':epoch,'threshold':threshold,'preprocessing':'aspect_ratio_letterbox','loss':'focal_plus_fp_weighted_tversky'},a.output/'best.pt')
 finally:monitor.close()
 report={'task':'DenPAR bone-line V2 controlled pilot','source_checkpoint':str(ROOT/'models/bone_line_unet_256/best.pt'),'source_preserved':True,'train_images':len(train),'validation_images':len(val),'history':history,'best_validation_f1':best,'v1_validation_f1':.5406353577286239,'promote':best>.5406353577286239,'thermal':{'maximum_temperature_c':monitor.maximum_temperature,'events':monitor.events},'runtime_seconds':time.perf_counter()-started}
 (a.output/'pilot_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
