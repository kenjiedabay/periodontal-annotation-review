"""Controlled 384px ResNet-18 U-Net DenPAR bone-line experiment."""
#train_bone_lines_v3.py
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import cv2,numpy as np,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from app.perio_kpt_landmarks.model import PerioLandmarkNet
from app.perio_kpt_landmarks.thermal import ThermalMonitor
from train_bone_lines import ROOT,records

SIZE=384
class LineData(Dataset):
 def __init__(self,items):self.items=items
 def __len__(self):return len(self.items)
 def __getitem__(self,i):
  x=self.items[i];im=cv2.imread(str(x['image']),0);h,w=im.shape;s=min(SIZE/w,SIZE/h);rw,rh=round(w*s),round(h*s);ox,oy=(SIZE-rw)//2,(SIZE-rh)//2
  c=np.zeros((SIZE,SIZE),np.uint8);c[oy:oy+rh,ox:ox+rw]=cv2.createCLAHE(2.0,(8,8)).apply(cv2.resize(im,(rw,rh)));t=np.zeros_like(c);v=np.zeros_like(c);v[oy:oy+rh,ox:ox+rw]=1
  for line in x['lines']:
   p=np.asarray([[round(a*s)+ox,round(b*s)+oy] for a,b in line],np.int32)
   if len(p)>1:cv2.polylines(t,[p],False,1,3,cv2.LINE_AA)
  distance=cv2.distanceTransform((1-t).astype(np.uint8),cv2.DIST_L2,5);negative_weight=1+np.minimum(distance/24,2)
  image=torch.from_numpy(c.astype(np.float32)/255).unsqueeze(0).repeat(3,1,1)
  return image,torch.from_numpy(t[None].astype(np.float32)),torch.from_numpy(v[None].astype(np.float32)),torch.from_numpy(negative_weight[None].astype(np.float32))

def objective(logits,target,valid,neg_weight):
 p=logits.sigmoid();pos=target>0;bce=nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none');pt=torch.where(pos,p,1-p);alpha=torch.where(pos,.75,.25)
 focal=(alpha*(1-pt).square()*bce*torch.where(pos,torch.ones_like(neg_weight),neg_weight)*valid).sum()/valid.sum().clamp_min(1)
 tp=(p*target*valid).sum();fp=(p*(1-target)*valid).sum();fn=((1-p)*target*valid).sum();return focal+1-(tp+1)/(tp+.7*fp+.3*fn+1)

def evaluate(model,loader,device):
 cached=[]
 with torch.inference_mode():
  for image,target,valid,_ in loader:cached.append((model(image.to(device)).sigmoid().cpu(),target.bool(),valid.bool()))
 rows=[]
 for th in (.35,.4,.45,.5,.55,.6,.65,.7):
  mp=pt=mt=tt=0
  for prob,truth,valid in cached:
   # Match v2's normalized tolerance: 6 / 256 == 9 / 384.
   pred=(prob>=th)&valid;near_t=nn.functional.max_pool2d(truth.float(),19,1,9).bool();near_p=nn.functional.max_pool2d(pred.float(),19,1,9).bool();mp+=(pred&near_t).sum().item();pt+=pred.sum().item();mt+=(truth&near_p).sum().item();tt+=truth.sum().item()
  precision=mp/max(1,pt);recall=mt/max(1,tt);rows.append({'threshold':th,'precision':precision,'recall':recall,'f1':2*precision*recall/max(1e-9,precision+recall)})
 chosen=max(rows,key=lambda x:x['f1']);p2g=[];g2p=[]
 for prob,truth,valid in cached:
  pred=(prob>=chosen['threshold'])&valid
  for a,b in zip(pred[:,0].numpy(),truth[:,0].numpy()):
   if a.any() and b.any():p2g.extend(cv2.distanceTransform((~b).astype(np.uint8),cv2.DIST_L2,5)[a].tolist());g2p.extend(cv2.distanceTransform((~a).astype(np.uint8),cv2.DIST_L2,5)[b].tolist())
 chosen.update({'pred_to_gt_mean_px':float(np.mean(p2g)),'gt_to_pred_mean_px':float(np.mean(g2p)),'gt_to_pred_p95_px':float(np.percentile(g2p,95)),
                'pred_to_gt_normalized':float(np.mean(p2g))/(SIZE*np.sqrt(2)),'gt_to_pred_normalized':float(np.mean(g2p))/(SIZE*np.sqrt(2))})
 return chosen,rows

def main():
 a=argparse.ArgumentParser();a.add_argument('--epochs',type=int,default=5);a.add_argument('--epoch-offset',type=int,default=0);a.add_argument('--initial-checkpoint',type=Path);a.add_argument('--output',type=Path,default=ROOT/'models/bone_line_resnet18_unet_384_v3_pilot_retry3');o=a.parse_args();
 if not 1<=o.epochs<=5 or o.epoch_offset+o.epochs>5:raise ValueError('pilot limited to five total epochs')
 if o.output.exists() and any(o.output.iterdir()):raise FileExistsError(o.output)
 o.output.mkdir(parents=True);random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 device=torch.device('cuda:0');train=LineData(records('Training'));val=LineData(records('Validation'));gen=torch.Generator().manual_seed(42);opts=dict(batch_size=2,num_workers=2,pin_memory=True,persistent_workers=True);tl=DataLoader(train,shuffle=True,generator=gen,**opts);vl=DataLoader(val,shuffle=False,**opts)
 model=PerioLandmarkNet(1);model.load_encoder(ROOT/'.torch-cache/hub/checkpoints/resnet18-f37072fd.pth');model.to(device);history=[];best=-1;stale=0
 if o.initial_checkpoint:
  initial=torch.load(o.initial_checkpoint,map_location='cpu',weights_only=True);model.load_state_dict(initial['state_dict']);chosen,_=evaluate(model,vl,device);history.append({'epoch':o.epoch_offset,'loss':None,**chosen,'source_checkpoint':str(o.initial_checkpoint)});best=chosen['f1'];torch.save(initial,o.output/'best.pt')
 opt=torch.optim.AdamW(model.parameters(),lr=5e-5 if o.initial_checkpoint else 1e-4,weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda');monitor=ThermalMonitor(o.output/'gpu_telemetry.csv',72,65,78,30);monitor.start();started=time.perf_counter()
 try:
  for epoch in range(o.epoch_offset+1,o.epoch_offset+o.epochs+1):
   model.train();losses=[];opt.zero_grad(set_to_none=True)
   for step,(image,target,valid,weight) in enumerate(tl,1):
    if not monitor.wait_if_hot():raise RuntimeError('thermal_stop')
    image,target,valid,weight=[x.to(device) for x in (image,target,valid,weight)]
    with torch.amp.autocast('cuda'):loss=objective(model(image),target,valid,weight)
    scaler.scale(loss/2).backward()
    if step%2==0 or step==len(tl):scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
    losses.append(float(loss.detach()));time.sleep(.05)
   chosen,thresholds=evaluate(model,vl,device);row={'epoch':epoch,'loss':float(np.mean(losses)),**chosen};history.append(row);print(json.dumps(row),flush=True)
   if chosen['f1']>best:best=chosen['f1'];stale=0;torch.save({'state_dict':model.state_dict(),'size':SIZE,'epoch':epoch,'threshold':chosen['threshold'],'architecture':'resnet18_unet','preprocessing':'clahe_letterbox'},o.output/'best.pt')
   else:stale+=1
   if stale>=2:break
 finally:monitor.close()
 report={'history':history,'best_validation_f1':best,'v2_f1':.6828568114,'promote':best>.6828568114 and min(x['gt_to_pred_mean_px'] for x in history)<12,'thermal':{'maximum_temperature_c':monitor.maximum_temperature,'events':monitor.events},'runtime_seconds':time.perf_counter()-started,'test_used':False,'expert_review':'pending'};(o.output/'pilot_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
