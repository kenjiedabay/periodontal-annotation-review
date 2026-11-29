"""Low-resource fold-0 pilot for class-aware Perio-KPT v2."""
from __future__ import annotations
import argparse,json,time
from collections import defaultdict
from pathlib import Path
import cv2,numpy as np,torch
from torch.utils.data import DataLoader
from .checkpointing import load_exact_checkpoint,save_exact_checkpoint,seed_worker,worker_seed_config
from .evaluation import decode_heatmaps
from .geometry import calculate_rbl
from .model import PerioLandmarkNet
from .model_v2 import ClassAwarePerioLandmarkNet,class_aware_loss,select_class_heatmaps
from .pilot import metric_group
from .schema import LANDMARK_NAMES,OBJECT_CLASS_NAMES,TOOTH_CLASSES,rbl_indices
from .thermal import ThermalMonitor
from .train import DEFAULT_ENCODER,DEFAULT_MANIFEST,seed_everything
from .training_data import PerioCropDataset

#v2 pilot.py

ROOT=Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT=ROOT/'artifacts/perio-kpt-landmarks/gate3/v2_fold0_low_resource_pilot_v1'

def predict(model,batch,device,v2=True):
    image=batch['image'].to(device); content=batch['valid_content'].to(device)
    with torch.inference_mode(),torch.amp.autocast('cuda',enabled=True):
        if v2:
            all_logits,class_logits=model(image); predicted_class=class_logits.argmax(1); logits=select_class_heatmaps(all_logits,predicted_class)
        else: logits=model(image); predicted_class=batch['class_id'].to(device)
    points,confidence=decode_heatmaps(logits.float().sigmoid(),content)
    return points.cpu(),confidence.cpu(),predicted_class.cpu()

def evaluate(model,loader,device,monitor,v2=True,save_dir:Path|None=None):
    model.eval(); errors=defaultdict(list); by_class=defaultdict(list); all_errors=[]; rbl=defaultdict(list); invalid=defaultdict(int); gt_valid=defaultdict(int); confusion=np.zeros((3,3),dtype=int); collapse=0; collapse_total=0; overlays=[]
    for batch in loader:
        if not monitor.wait_if_hot(): raise RuntimeError('thermal_stop')
        decoded,confidence,predicted_class=predict(model,batch,device,v2)
        for item in range(len(batch['record_id'])):
            truth_class=int(batch['class_id'][item]); chosen_class=int(predicted_class[item]); confusion[truth_class,chosen_class]+=1
            available=batch['availability'][item].bool(); target=batch['points'][item]; prediction=decoded[item]
            for channel in torch.where(available)[0].tolist():
                error=float(torch.linalg.vector_norm(prediction[channel]-target[channel])); errors[channel].append(error);by_class[truth_class].append(error);all_errors.append(error)
            for a,b in ((0,3),(1,4),(2,5)):
                if bool(available[a]&available[b]): collapse_total+=1;collapse+=int(float(torch.linalg.vector_norm(prediction[a]-prediction[b]))<5)
            truth_points=[tuple(x.tolist()) if bool(ok) else None for x,ok in zip(target,available)]
            predicted_points=[tuple(x.tolist()) for x in prediction]
            for surface in ('mesial','distal'):
                truth=calculate_rbl(truth_points,surface,indices=rbl_indices(truth_class,surface)); estimate=calculate_rbl(predicted_points,surface,indices=rbl_indices(chosen_class,surface))
                if truth['status']=='assessable':
                    gt_valid[surface]+=1
                    if estimate['status']=='assessable': rbl[surface].append(estimate['rbl_percent']-truth['rbl_percent'])
                    else: invalid[surface]+=1
            if save_dir is not None and len(overlays)<8:
                pixels=(batch['image'][item,0].numpy()*255).clip(0,255).astype(np.uint8); image=cv2.cvtColor(pixels,cv2.COLOR_GRAY2BGR)
                for channel in torch.where(available)[0].tolist():
                    t=tuple(int(round(x)) for x in target[channel].tolist());p=tuple(int(round(x)) for x in prediction[channel].tolist());cv2.circle(image,t,4,(0,255,0),-1);cv2.drawMarker(image,p,(0,0,255),cv2.MARKER_CROSS,9,1)
                path=save_dir/f"{len(overlays)+1:02d}_{batch['record_id'][item].replace(':','_')}.png";path.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(path),image);overlays.append(str(path))
    rbl_report={}
    for surface in ('mesial','distal'):
        values=np.asarray(rbl[surface]);rbl_report[surface]={'ground_truth_assessable_count':gt_valid[surface],'paired_assessable_count':len(values),'prediction_invalid_count':invalid[surface],'mae_percentage_points':float(np.abs(values).mean()) if len(values) else None,'rmse_percentage_points':float(np.sqrt(np.square(values).mean())) if len(values) else None}
    overall=metric_group(all_errors); total=int(confusion.sum()); root_accuracy=float(np.trace(confusion)/total) if total else None
    return {'overall':overall,'per_landmark':{LANDMARK_NAMES[i]:metric_group(errors[i]) for i in range(11)},'by_tooth_class':{OBJECT_CLASS_NAMES[i]:metric_group(by_class[i]) for i in range(3)},'root_class_accuracy':root_accuracy,'root_class_confusion_matrix':confusion.tolist(),'same_family_collapse':{'count':collapse,'eligible':collapse_total,'rate':collapse/collapse_total if collapse_total else None},'rbl':rbl_report,'overlays':overlays}

def validation_score(metrics):
    nme=metrics['overall']['normalized_mean_error'] or 1.; maes=[x['mae_percentage_points'] for x in metrics['rbl'].values() if x['mae_percentage_points'] is not None];rbl=(sum(maes)/len(maes)/100) if maes else 1.;valid=sum(x['ground_truth_assessable_count'] for x in metrics['rbl'].values());bad=sum(x['prediction_invalid_count'] for x in metrics['rbl'].values());invalid=bad/max(1,valid);class_error=1-(metrics['root_class_accuracy'] or 0)
    return nme+rbl+.25*invalid+.1*class_error

def train_epoch(model,loader,device,monitor,optimizer,scaler,cooldown):
    model.train();optimizer.zero_grad(set_to_none=True);values=[];parts=defaultdict(list)
    for step,batch in enumerate(loader,1):
        if not monitor.wait_if_hot(): raise RuntimeError('thermal_stop')
        image=batch['image'].to(device);target=batch['target'].to(device);points=batch['points'].to(device);available=batch['availability'].to(device);content=batch['valid_content'].to(device);classes=batch['class_id'].to(device)
        with torch.amp.autocast('cuda',enabled=True): all_logits,class_logits=model(image);loss,detail=class_aware_loss(all_logits,class_logits,target,points,available,content,classes);scaled=loss/2
        if not torch.isfinite(loss): raise FloatingPointError('non-finite loss')
        scaler.scale(scaled).backward()
        if step%2==0 or step==len(loader):
            scaler.unscale_(optimizer)
            if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None): raise FloatingPointError('non-finite gradient')
            torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
        values.append(float(loss));
        for key in ('heatmap','classification','coordinate','separation','anatomical_order'):parts[key].append(float(detail[key]))
        if cooldown:time.sleep(cooldown)
    return float(np.mean(values)),{k:float(np.mean(v)) for k,v in parts.items()}

def validation_loss(model,loader,device,monitor):
    model.eval();values=[]
    with torch.inference_mode():
        for batch in loader:
            if not monitor.wait_if_hot():raise RuntimeError('thermal_stop')
            with torch.amp.autocast('cuda',enabled=True):out,classes=model(batch['image'].to(device));loss,_=class_aware_loss(out,classes,batch['target'].to(device),batch['points'].to(device),batch['availability'].to(device),batch['valid_content'].to(device),batch['class_id'].to(device))
            values.append(float(loss))
    return float(np.mean(values))

def run(args):
    if args.fold!=0 or not 5<=args.epochs<=10 or args.seed!=42:raise ValueError('authorized pilot requires fold 0, seed 42, and 5-10 epochs')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()):raise FileExistsError(f'immutable output exists: {output}')
    output.mkdir(parents=True);seed_everything(42);manifest=json.loads(DEFAULT_MANIFEST.read_text());fold=manifest['folds'][0]
    train=PerioCropDataset(DEFAULT_MANIFEST,fold['train_image_ids'],256,TOOTH_CLASSES);val=PerioCropDataset(DEFAULT_MANIFEST,fold['validation_image_ids'],256,TOOTH_CLASSES);generator=torch.Generator().manual_seed(42);opts=dict(batch_size=2,num_workers=2,pin_memory=True,persistent_workers=True,worker_init_fn=seed_worker)
    train_loader=DataLoader(train,shuffle=True,generator=generator,**opts);train_eval=DataLoader(train,shuffle=False,**opts);val_loader=DataLoader(val,shuffle=False,**opts)
    device=torch.device('cuda:0');model=ClassAwarePerioLandmarkNet();model.load_encoder(DEFAULT_ENCODER);model.to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4);scaler=torch.amp.GradScaler('cuda',init_scale=128,growth_interval=1000)
    config={'architecture':'class-aware-resnet18-unet-v2','fresh_imagenet_encoder':True,'fold':0,'maximum_epochs':args.epochs,'seed':42,'image_size':256,'batch_size':2,'gradient_accumulation':2,'effective_batch_size':4,'workers':2,'amp':True,'amp_initial_scale':128,'augmentation':'none','cooldown_seconds':args.cooldown,'early_stopping_patience':args.patience,'selection':'normalized landmark error + RBL MAE + invalid geometry + root-class error','thermal':{'pause_c':72,'resume_c':65,'stop_c':78},'manifest_sha256':manifest['manifest_sha256']};(output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    monitor=ThermalMonitor(output/'gpu_telemetry.csv',72,65,78,30);monitor.start();torch.cuda.reset_peak_memory_stats(device);started=time.perf_counter();history=[];best_score=float('inf');best_epoch=0;stale=0;worker=worker_seed_config(2,True,42)
    try:
        for epoch in range(1,args.epochs+1):
            train_loss,parts=train_epoch(model,train_loader,device,monitor,optimizer,scaler,args.cooldown);val_loss=validation_loss(model,val_loader,device,monitor);metrics=evaluate(model,val_loader,device,monitor,True);score=validation_score(metrics);row={'epoch':epoch,'train_loss':train_loss,'validation_loss':val_loss,'selection_score':score,'root_class_accuracy':metrics['root_class_accuracy'],'mean_pixel_error':metrics['overall']['mean_pixel_error'],'rbl_mesial_mae':metrics['rbl']['mesial']['mae_percentage_points'],'rbl_distal_mae':metrics['rbl']['distal']['mae_percentage_points'],'loss_components':parts};history.append(row);print(json.dumps(row),flush=True)
            state={'history':history,'best_score':best_score,'best_epoch':best_epoch,'stale_epochs':stale}
            if score<best_score-args.minimum_delta:
                best_score,best_epoch,stale=score,epoch,0;state.update(best_score=score,best_epoch=epoch,stale_epochs=0);save_exact_checkpoint(output/'best.pt',model=model,optimizer=optimizer,scaler=scaler,scheduler=None,dataloader_generator=generator,completed_epoch=epoch,config=config,source_fold_manifest=manifest,worker_seeding=worker,training_state=state)
            else:stale+=1;state['stale_epochs']=stale
            save_exact_checkpoint(output/'latest.pt',model=model,optimizer=optimizer,scaler=scaler,scheduler=None,dataloader_generator=generator,completed_epoch=epoch,config=config,source_fold_manifest=manifest,worker_seeding=worker,training_state=state)
            if stale>=args.patience:break
        payload=torch.load(output/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(payload['model_state_dict']);model.to(device)
        v2_val=evaluate(model,val_loader,device,monitor,True,output/'overlays/v2_validation');v2_train=evaluate(model,train_eval,device,monitor,True)
        v1=PerioLandmarkNet(11);old=torch.load(ROOT/'artifacts/perio-kpt-landmarks/gate2/pilot_fold0_30epoch_resumable_v1/best.pt',map_location='cpu',weights_only=False);v1.load_state_dict(old['model_state_dict']);v1.to(device).eval();v1_val=evaluate(v1,val_loader,device,monitor,False,output/'overlays/v1_validation')
        verify_model=ClassAwarePerioLandmarkNet();verify_opt=torch.optim.AdamW(verify_model.parameters(),lr=2e-4,weight_decay=1e-4);verify_scaler=torch.amp.GradScaler('cuda',init_scale=128,growth_interval=1000);verify_gen=torch.Generator().manual_seed(42);verified=load_exact_checkpoint(output/'best.pt',model=verify_model,optimizer=verify_opt,scaler=verify_scaler,scheduler=None,dataloader_generator=verify_gen,expected_config=config,expected_manifest_hash=manifest['manifest_sha256'])
    except RuntimeError as error:
        if str(error)=='thermal_stop':save_exact_checkpoint(output/'thermal_stop.pt',model=model,optimizer=optimizer,scaler=scaler,scheduler=None,dataloader_generator=generator,completed_epoch=len(history),config=config,source_fold_manifest=manifest,worker_seeding=worker,training_state={'history':history,'status':'thermal_stop'})
        raise
    finally:monitor.close()
    report={'status':'completed','best_epoch':best_epoch,'history':history,'v2':{'train':v2_train,'validation':v2_val},'v1_epoch12_validation':v1_val,'comparison':{'mean_pixel_error_change':v2_val['overall']['mean_pixel_error']-v1_val['overall']['mean_pixel_error'],'pck_0.05_change':v2_val['overall']['pck_0.05']-v1_val['overall']['pck_0.05'],'collapse_rate_change':v2_val['same_family_collapse']['rate']-v1_val['same_family_collapse']['rate']},'thermal':{'maximum_temperature_c':monitor.maximum_temperature,'events':monitor.events},'memory':{'nvidia_smi_max_used_mib':monitor.maximum_memory_mib,'torch_peak_allocated_mib':torch.cuda.max_memory_allocated(device)/2**20},'runtime_seconds':time.perf_counter()-started,'checkpoint_reload':{'success':verified['completed_epoch']==best_epoch,'sha256':verified['verified_sha256']},'config':config};(output/'pilot_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({'completed':True,'best_epoch':best_epoch,'max_temp':monitor.maximum_temperature,'runtime_seconds':report['runtime_seconds']},indent=2));return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--fold',type=int,default=0);p.add_argument('--epochs',type=int,default=10);p.add_argument('--seed',type=int,default=42);p.add_argument('--patience',type=int,default=3);p.add_argument('--minimum-delta',type=float,default=1e-4);p.add_argument('--cooldown',type=float,default=.05);p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);run(p.parse_args())
if __name__=='__main__':main()
