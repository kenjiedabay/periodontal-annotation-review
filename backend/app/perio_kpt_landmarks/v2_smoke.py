"""One-epoch low-resource fold-0 smoke test for class-aware Perio-KPT v2."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .checkpointing import save_exact_checkpoint,load_exact_checkpoint,seed_worker,worker_seed_config
from .evaluation import decode_heatmaps
from .model_v2 import ClassAwarePerioLandmarkNet,class_aware_loss,select_class_heatmaps
from .schema import TOOTH_CLASSES
from .thermal import ThermalMonitor
from .train import DEFAULT_ENCODER,DEFAULT_MANIFEST,seed_everything
from .training_data import PerioCropDataset

ROOT=Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT=ROOT/'artifacts/perio-kpt-landmarks/gate3/v2_low_resource_smoke_fold0'

def run(args):
    if args.epochs!=1 or args.fold!=0 or args.seed!=42: raise ValueError('v2 smoke is locked to fold 0, seed 42, exactly one epoch')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required for protected smoke test')
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()): raise FileExistsError(f'immutable output already exists: {output}')
    output.mkdir(parents=True); seed_everything(42)
    manifest=json.loads(DEFAULT_MANIFEST.read_text(encoding='utf-8')); fold=manifest['folds'][0]
    train=PerioCropDataset(DEFAULT_MANIFEST,fold['train_image_ids'],256,TOOTH_CLASSES); validation=PerioCropDataset(DEFAULT_MANIFEST,fold['validation_image_ids'],256,TOOTH_CLASSES)
    generator=torch.Generator().manual_seed(42); options=dict(batch_size=2,num_workers=2,pin_memory=True,persistent_workers=True,worker_init_fn=seed_worker)
    train_loader=DataLoader(train,shuffle=True,generator=generator,**options); val_loader=DataLoader(validation,shuffle=False,**options)
    device=torch.device('cuda:0'); model=ClassAwarePerioLandmarkNet(); model.load_encoder(DEFAULT_ENCODER); model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4); scaler=torch.amp.GradScaler('cuda',enabled=True,init_scale=128.0,growth_interval=1000)
    config={'architecture':'class-aware-resnet18-unet-v2','fold':0,'maximum_epochs':1,'seed':42,'image_size':256,'batch_size':2,'gradient_accumulation':2,'effective_batch_size':4,'workers':2,'amp':True,'batch_cooldown_seconds':args.cooldown,'thermal':{'pause_c':72,'resume_c':65,'stop_c':78},'manifest_sha256':manifest['manifest_sha256']}
    (output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    monitor=ThermalMonitor(output/'gpu_telemetry.csv',72,65,78,30); monitor.start(); torch.cuda.reset_peak_memory_stats(device); started=time.perf_counter()
    totals=[]; components={k:[] for k in ('heatmap','classification','coordinate','separation','anatomical_order')}; optimizer.zero_grad(set_to_none=True)
    try:
        model.train()
        for step,batch in enumerate(train_loader,1):
            if not monitor.wait_if_hot(): raise RuntimeError('thermal_stop')
            image=batch['image'].to(device); target=batch['target'].to(device); available=batch['availability'].to(device); content=batch['valid_content'].to(device); points=batch['points'].to(device); classes=batch['class_id'].to(device)
            with torch.amp.autocast('cuda',enabled=True): all_logits,class_logits=model(image); loss,detail=class_aware_loss(all_logits,class_logits,target,points,available,content,classes); scaled=loss/2
            if not torch.isfinite(loss): raise FloatingPointError('non-finite loss')
            scaler.scale(scaled).backward()
            if step%2==0 or step==len(train_loader):
                scaler.unscale_(optimizer)
                if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None): raise FloatingPointError('non-finite gradient')
                torch.nn.utils.clip_grad_norm_(model.parameters(),5); scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            totals.append(float(loss.detach()));
            for key in components: components[key].append(float(detail[key].detach()))
            if args.cooldown: time.sleep(args.cooldown)
        model.eval(); validation_losses=[]; class_correct=class_total=0; errors=[]
        with torch.inference_mode():
            for batch in val_loader:
                if not monitor.wait_if_hot(): raise RuntimeError('thermal_stop')
                image=batch['image'].to(device); target=batch['target'].to(device); available=batch['availability'].to(device); content=batch['valid_content'].to(device); points=batch['points'].to(device); classes=batch['class_id'].to(device)
                with torch.amp.autocast('cuda',enabled=True): all_logits,class_logits=model(image); loss,_=class_aware_loss(all_logits,class_logits,target,points,available,content,classes)
                validation_losses.append(float(loss)); predicted_class=class_logits.argmax(1); class_correct+=int((predicted_class==classes).sum()); class_total+=len(classes)
                chosen=select_class_heatmaps(all_logits,predicted_class); decoded,_=decode_heatmaps(chosen.float().sigmoid(),content)
                mask=available.bool()&torch.isfinite(points).all(-1); errors.extend(torch.linalg.vector_norm(decoded-points,dim=-1)[mask].cpu().tolist())
        checkpoint=output/'latest.pt'; saved=save_exact_checkpoint(checkpoint,model=model,optimizer=optimizer,scaler=scaler,scheduler=None,dataloader_generator=generator,completed_epoch=1,config=config,source_fold_manifest=manifest,worker_seeding=worker_seed_config(2,True,42),training_state={'train_loss':float(np.mean(totals)),'validation_loss':float(np.mean(validation_losses))})
        reload_model=ClassAwarePerioLandmarkNet(); reload_optimizer=torch.optim.AdamW(reload_model.parameters(),lr=2e-4,weight_decay=1e-4); reload_scaler=torch.amp.GradScaler('cuda',enabled=True,init_scale=128.0,growth_interval=1000); reload_generator=torch.Generator().manual_seed(42)
        loaded=load_exact_checkpoint(checkpoint,model=reload_model,optimizer=reload_optimizer,scaler=reload_scaler,scheduler=None,dataloader_generator=reload_generator,expected_config=config,expected_manifest_hash=manifest['manifest_sha256'])
    except RuntimeError as error:
        if str(error)=='thermal_stop': save_exact_checkpoint(output/'thermal_stop.pt',model=model,optimizer=optimizer,scaler=scaler,scheduler=None,dataloader_generator=generator,completed_epoch=0,config=config,source_fold_manifest=manifest,worker_seeding=worker_seed_config(2,True,42),training_state={'status':'thermal_stop'} )
        raise
    finally: monitor.close()
    report={'status':'completed','train_loss':float(np.mean(totals)),'validation_loss':float(np.mean(validation_losses)),'loss_components':{k:float(np.mean(v)) for k,v in components.items()},'root_class_accuracy':class_correct/class_total,'mean_landmark_error_pixels':float(np.mean(errors)),'thermal':{'maximum_temperature_c':monitor.maximum_temperature,'events':monitor.events},'memory':{'nvidia_smi_max_used_mib':monitor.maximum_memory_mib,'torch_peak_allocated_mib':torch.cuda.max_memory_allocated(device)/2**20},'runtime_seconds':time.perf_counter()-started,'checkpoint':saved,'checkpoint_reload':{'success':loaded['completed_epoch']==1,'verified_sha256':loaded['verified_sha256']},'config':config}
    (output/'smoke_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2)); return report

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--fold',type=int,default=0); parser.add_argument('--epochs',type=int,default=1); parser.add_argument('--seed',type=int,default=42); parser.add_argument('--cooldown',type=float,default=.05); parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT); run(parser.parse_args())
if __name__=='__main__': main()
