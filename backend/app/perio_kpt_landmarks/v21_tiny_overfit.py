"""Eight-crop v2.1 overfit gate; no validation or full-fold training."""
from __future__ import annotations
import argparse,json,time
from collections import defaultdict
from pathlib import Path
import cv2,numpy as np,torch
from torch.utils.data import DataLoader,Subset
from .checkpointing import save_exact_checkpoint,load_exact_checkpoint,seed_worker,worker_seed_config
from .evaluation import decode_heatmaps
from .model_v21 import SharedHeadPerioLandmarkNet,v21_loss
from .schema import LANDMARK_NAMES,TOOTH_CLASSES
from .thermal import ThermalMonitor
from .train import DEFAULT_MANIFEST,seed_everything
from .training_data import PerioCropDataset

ROOT=Path(__file__).resolve().parents[3];V1=ROOT/'artifacts/perio-kpt-landmarks/gate2/pilot_fold0_30epoch_resumable_v1/best.pt';OUTPUT=ROOT/'artifacts/perio-kpt-landmarks/gate3/v21_tiny_overfit_fold0'
RECORDS=['Image177:object-2','Image209:object-2','Image128:object-2','Image93:object-1','Image141:object-3','Image159:object-2','Image148:object-4','Image103:object-1']

def metrics(model,loader,device,overlay:Path|None=None):
    model.eval();errors=defaultdict(list);all_errors=[];correct=total=collapse=eligible=0;paths=[]
    with torch.inference_mode():
        for batch in loader:
            logits,classes=model(batch['image'].to(device));decoded,_=decode_heatmaps(logits.float().sigmoid(),batch['valid_content'].to(device));decoded=decoded.cpu();predicted_class=classes.argmax(1).cpu();correct+=int((predicted_class==batch['class_id']).sum());total+=len(predicted_class)
            for item in range(len(predicted_class)):
                available=batch['availability'][item].bool();target=batch['points'][item]
                for channel in torch.where(available)[0].tolist():e=float(torch.linalg.vector_norm(decoded[item,channel]-target[channel]));errors[channel].append(e);all_errors.append(e)
                for a,b in ((0,3),(1,4),(2,5)):
                    if bool(available[a]&available[b]):eligible+=1;collapse+=int(float(torch.linalg.vector_norm(decoded[item,a]-decoded[item,b]))<5)
                if overlay is not None:
                    image=cv2.cvtColor((batch['image'][item,0].numpy()*255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
                    for channel in torch.where(available)[0].tolist():
                        t=tuple(int(round(x)) for x in target[channel].tolist());p=tuple(int(round(x)) for x in decoded[item,channel].tolist());cv2.circle(image,t,4,(0,255,0),-1);cv2.drawMarker(image,p,(0,0,255),cv2.MARKER_CROSS,9,1)
                    path=overlay/f"{len(paths)+1:02d}_{batch['record_id'][item].replace(':','_')}.png";path.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(path),image);paths.append(str(path))
    values=np.asarray(all_errors);diag=np.sqrt(2)*256
    return {'mean_pixel_error':float(values.mean()),'pck_0.05':float((values/diag<=.05).mean()),'pck_0.01':float((values/diag<=.01).mean()),'root_class_accuracy':correct/total,'same_family_collapse_count':collapse,'same_family_eligible':eligible,'per_landmark':{LANDMARK_NAMES[i]:{'count':len(errors[i]),'mean_pixel_error':float(np.mean(errors[i])) if errors[i] else None} for i in range(11)},'overlays':paths}

def run(args):
    if args.seed!=42 or args.max_epochs>200:raise ValueError('tiny gate requires seed 42 and at most 200 epochs')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()):raise FileExistsError(f'immutable output exists: {output}')
    output.mkdir(parents=True);seed_everything(42);manifest=json.loads(DEFAULT_MANIFEST.read_text());fold=manifest['folds'][0];dataset=PerioCropDataset(DEFAULT_MANIFEST,fold['train_image_ids'],256,TOOTH_CLASSES);by_id={a.record_id:i for i,(_,a) in enumerate(dataset.records)}
    missing=[x for x in RECORDS if x not in by_id]
    if missing:raise ValueError(f'fixed records missing: {missing}')
    subset=Subset(dataset,[by_id[x] for x in RECORDS]);generator=torch.Generator().manual_seed(42);loader=DataLoader(subset,batch_size=2,shuffle=True,generator=generator,num_workers=2,persistent_workers=True,worker_init_fn=seed_worker);evaluation=DataLoader(subset,batch_size=2,shuffle=False,num_workers=2,persistent_workers=True,worker_init_fn=seed_worker)
    device=torch.device('cuda:0');model=SharedHeadPerioLandmarkNet();transfer=model.load_v1(V1);model.to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-5);scaler=torch.amp.GradScaler('cuda',init_scale=128,growth_interval=1000)
    config={'architecture':'shared-head-perio-v2.1','source_v1':str(V1),'source_v1_epoch':transfer['source_epoch'],'fixed_records':RECORDS,'maximum_epochs':args.max_epochs,'seed':42,'batch_size':2,'gradient_accumulation':2,'amp':True,'amp_initial_scale':128,'workers':2,'cooldown_seconds':args.cooldown,'loss_weights':{'heatmap':1,'root_class':.1,'coordinate':.05,'separation':.01,'anatomical_order':.01},'auxiliary_warmup_epochs':20,'thermal':{'pause_c':72,'resume_c':65,'stop_c':78},'manifest_sha256':manifest['manifest_sha256']};(output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8');(output/'selected_records.json').write_text(json.dumps([{'record_id':x,'dataset_index':by_id[x],'class_id':dataset.records[by_id[x]][1].class_id} for x in RECORDS],indent=2),encoding='utf-8')
    monitor=ThermalMonitor(output/'gpu_telemetry.csv',72,65,78,30);monitor.start();torch.cuda.reset_peak_memory_stats(device);started=time.perf_counter();initial=metrics(model,evaluation,device,output/'before');history=[];best_loss=float('inf');stale=0;optimizer.zero_grad(set_to_none=True)
    try:
        for epoch in range(1,args.max_epochs+1):
            model.train();values=[];scale=min(1.,epoch/20)
            for step,batch in enumerate(loader,1):
                if not monitor.wait_if_hot():raise RuntimeError('thermal_stop')
                with torch.amp.autocast('cuda',enabled=True):logits,classes=model(batch['image'].to(device));loss,_=v21_loss(logits,classes,batch['target'].to(device),batch['points'].to(device),batch['availability'].to(device),batch['valid_content'].to(device),batch['class_id'].to(device),scale);scaled=loss/2
                if not torch.isfinite(loss):raise FloatingPointError('non-finite loss')
                scaler.scale(scaled).backward()
                if step%2==0:
                    scaler.unscale_(optimizer)
                    if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise FloatingPointError('non-finite gradient')
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                values.append(float(loss.detach()));time.sleep(args.cooldown)
            mean=float(np.mean(values));history.append({'epoch':epoch,'loss':mean,'auxiliary_scale':scale})
            if mean<best_loss-1e-5:best_loss,stale=mean,0
            else:stale+=1
            if epoch%10==0:
                current=metrics(model,evaluation,device);print(json.dumps({'epoch':epoch,'loss':mean,**{k:current[k] for k in ('mean_pixel_error','pck_0.05','root_class_accuracy','same_family_collapse_count')}}),flush=True)
                if current['mean_pixel_error']<=2 and current['pck_0.05']>=.95 and current['root_class_accuracy']>=.999 and current['same_family_collapse_count']==0:break
            if stale>=30:break
        final=metrics(model,evaluation,device,output/'after');checkpoint=output/'best.pt';saved=save_exact_checkpoint(checkpoint,model=model,optimizer=optimizer,scaler=scaler,scheduler=None,dataloader_generator=generator,completed_epoch=len(history),config=config,source_fold_manifest=manifest,worker_seeding=worker_seed_config(2,True,42),training_state={'history':history,'final':final})
        reload_model=SharedHeadPerioLandmarkNet();reload_opt=torch.optim.AdamW(reload_model.parameters(),lr=1e-4,weight_decay=1e-5);reload_scaler=torch.amp.GradScaler('cuda',init_scale=128,growth_interval=1000);reload_gen=torch.Generator().manual_seed(42);loaded=load_exact_checkpoint(checkpoint,model=reload_model,optimizer=reload_opt,scaler=reload_scaler,scheduler=None,dataloader_generator=reload_gen,expected_config=config,expected_manifest_hash=manifest['manifest_sha256'])
    finally:monitor.close()
    reduction=1-history[-1]['loss']/history[0]['loss'];criteria={'loss_reduction_at_least_90_percent':reduction>=.9,'mean_pixel_error_at_most_2':final['mean_pixel_error']<=2,'pck_0.05_at_least_0.95':final['pck_0.05']>=.95,'root_class_accuracy_100_percent':final['root_class_accuracy']>=.999,'no_same_family_collapse':final['same_family_collapse_count']==0,'no_thermal_stop':not monitor.stopped.is_set(),'checkpoint_reload_exact':loaded['completed_epoch']==len(history)}
    report={'scope':'exactly eight fixed fold-0 training crops; no validation or full-fold training','transfer':transfer,'epochs_completed':len(history),'early_stopped':len(history)<args.max_epochs,'criteria':criteria,'all_passed':all(criteria.values()),'initial':initial,'final':final,'loss':{'initial':history[0]['loss'],'final':history[-1]['loss'],'reduction_fraction':reduction},'history':history,'thermal':{'maximum_temperature_c':monitor.maximum_temperature,'events':monitor.events},'memory':{'nvidia_smi_max_used_mib':monitor.maximum_memory_mib,'torch_peak_allocated_mib':torch.cuda.max_memory_allocated(device)/2**20},'runtime_seconds':time.perf_counter()-started,'checkpoint':saved,'checkpoint_reload':{'success':criteria['checkpoint_reload_exact'],'sha256':loaded['verified_sha256']}}
    (output/'overfit_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({'all_passed':report['all_passed'],'epochs':len(history),'final':final,'max_temp':monitor.maximum_temperature,'runtime':report['runtime_seconds']},indent=2));return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--max-epochs',type=int,default=200);p.add_argument('--cooldown',type=float,default=.05);p.add_argument('--output',type=Path,default=OUTPUT);run(p.parse_args())
if __name__=='__main__':main()
