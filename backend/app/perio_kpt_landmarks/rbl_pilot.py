"""Controlled fold-0 pilot and uncertainty calibration for direct RBL regression."""
#rbl_pilot.py
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .checkpointing import load_exact_checkpoint, save_exact_checkpoint, seed_worker, worker_seed_config
from .rbl_regression import (PerioRBLRegressor, categorized_rbl,
                             radiographic_bone_loss_category, rbl_targets)
from .schema import TOOTH_CLASSES
from .thermal import ThermalMonitor
from .train import DEFAULT_MANIFEST, seed_everything
from .train_rbl import DEFAULT_V1, epoch
from .training_data import PerioCropDataset

ROOT=Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT=ROOT/'artifacts/perio-kpt-landmarks/gate4/rbl_regression_pilot_fold0_v1'

def evaluate(model, loader, device, monitor):
    model.eval(); rows=[]
    with torch.inference_mode():
        for batch in loader:
            if not monitor.wait_if_hot(): raise RuntimeError('thermal_stop')
            images=batch['image'].to(device); classes=batch['class_id'].to(device)
            pred=model(images,classes).cpu(); target,mask=rbl_targets(batch['points'],batch['availability'],batch['class_id'])
            for i,rid in enumerate(batch['record_id']):
                for s,surface in enumerate(('mesial','distal')):
                    if bool(mask[i,s]): rows.append({'record_id':rid,'class_id':int(classes[i]),'surface':surface,
                        'truth':float(target[i,s]),'prediction':float(pred[i,s]),'error':float(pred[i,s]-target[i,s])})
    return rows

def summarize(rows, radii=None):
    result={}; all_errors=[]
    for surface in ('mesial','distal'):
        selected=[r for r in rows if r['surface']==surface]; errors=np.asarray([r['error'] for r in selected]); all_errors.extend(errors)
        radius=float(np.quantile(np.abs(errors),.90)) if radii is None else float(radii[surface])
        accepted=[]; correct=0
        for row in selected:
            category=categorized_rbl(row['prediction'],radius)
            if category['status']=='acceptable':
                accepted.append(row); correct+=radiographic_bone_loss_category(row['truth'])==category['category']
        result[surface]={'count':len(selected),'mae_percentage_points':float(np.abs(errors).mean()),
            'rmse_percentage_points':float(np.sqrt(np.square(errors).mean())), 'calibrated_p90_error_radius':radius,
            'acceptable_count':len(accepted),'acceptable_coverage':len(accepted)/max(1,len(selected)),
            'category_accuracy_when_acceptable':correct/max(1,len(accepted))}
    errors=np.asarray(all_errors)
    result['overall']={'count':len(errors),'mae_percentage_points':float(np.abs(errors).mean()),
                       'rmse_percentage_points':float(np.sqrt(np.square(errors).mean()))}
    return result

def run(args):
    if args.fold!=0 or not 1<=args.epochs<=10 or args.seed!=42: raise ValueError('pilot permits fold 0, seed 42, 1-10 epochs')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required for thermally protected pilot')
    seed_everything(42); output=args.output.resolve()
    if output.exists() and any(output.iterdir()): raise FileExistsError(f'immutable output exists: {output}')
    output.mkdir(parents=True); manifest=json.loads(DEFAULT_MANIFEST.read_text()); fold=manifest['folds'][0]
    train_ds=PerioCropDataset(DEFAULT_MANIFEST,fold['train_image_ids'],256,TOOTH_CLASSES)
    val_ds=PerioCropDataset(DEFAULT_MANIFEST,fold['validation_image_ids'],256,TOOTH_CLASSES)
    gen=torch.Generator().manual_seed(42); opts=dict(batch_size=2,num_workers=2,pin_memory=True,persistent_workers=True,worker_init_fn=seed_worker)
    train=DataLoader(train_ds,shuffle=True,generator=gen,**opts); val=DataLoader(val_ds,shuffle=False,**opts)
    device=torch.device('cuda:0'); model=PerioRBLRegressor(); init=model.load_v1_encoder(args.v1_checkpoint); model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4); scaler=torch.amp.GradScaler('cuda',enabled=True)
    config={'task':'direct_rbl_fold0_pilot','fold':0,'maximum_epochs':args.epochs,'seed':42,'image_size':256,
      'batch_size':2,'gradient_accumulation':2,'workers':2,'amp':True,'augmentation':'none','allowed_classes':[0,1,2],
      'early_stopping_patience':3,'source_v1':str(args.v1_checkpoint.resolve()),'manifest_sha256':manifest['manifest_sha256']}
    (output/'config.json').write_text(json.dumps(config,indent=2)); monitor=ThermalMonitor(output/'gpu_telemetry.csv',72,65,78,30)
    torch.cuda.reset_peak_memory_stats(device); started=time.perf_counter(); monitor.start(); history=[]; best=float('inf'); best_epoch=0; stale=0
    try:
        for e in range(1,args.epochs+1):
            tl,_=epoch(model,train,device,monitor,optimizer,scaler); vl,_=epoch(model,val,device,monitor)
            history.append({'epoch':e,'train_loss':tl,'validation_loss':vl}); print(f'epoch={e} train={tl:.6f} validation={vl:.6f}',flush=True)
            state={'history':history,'best_validation_loss':min(best,vl),'best_epoch':e if vl<best else best_epoch}
            if vl<best-1e-5:
                best=vl;best_epoch=e;stale=0
                save_exact_checkpoint(output/'best.pt',model=model,optimizer=optimizer,scaler=scaler,scheduler=None,dataloader_generator=gen,
                  completed_epoch=e,config=config,source_fold_manifest=manifest,worker_seeding=worker_seed_config(2,True,42),training_state=state)
            else: stale+=1
            save_exact_checkpoint(output/'latest.pt',model=model,optimizer=optimizer,scaler=scaler,scheduler=None,dataloader_generator=gen,
              completed_epoch=e,config=config,source_fold_manifest=manifest,worker_seeding=worker_seed_config(2,True,42),training_state={**state,'stale':stale})
            if stale>=3: break
        payload=torch.load(output/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(payload['model_state_dict']);model.to(device)
        train_rows=evaluate(model,train,device,monitor); val_rows=evaluate(model,val,device,monitor)
        radii={s:float(np.quantile(np.abs([r['error'] for r in val_rows if r['surface']==s]),.90)) for s in ('mesial','distal')}
        calibration={'method':'fold-0 validation absolute residual 90th percentile','error_radius_percentage_points':radii,
          'rule':'uncertain when prediction +/- calibrated radius crosses 15% or 33%; no clinical stage assigned'}
        (output/'calibration.json').write_text(json.dumps(calibration,indent=2));
        (output/'validation_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in val_rows))
        reload_model=PerioRBLRegressor();ro=torch.optim.AdamW(reload_model.parameters(),lr=1e-4,weight_decay=1e-4);rs=torch.amp.GradScaler('cuda');rg=torch.Generator()
        verified=load_exact_checkpoint(output/'best.pt',model=reload_model,optimizer=ro,scaler=rs,scheduler=None,dataloader_generator=rg,expected_config=config,expected_manifest_hash=manifest['manifest_sha256'])
    finally: monitor.close()
    report={'status':'completed','best_epoch':best_epoch,'history':history,'train':summarize(train_rows,radii),'validation':summarize(val_rows,radii),
      'calibration':calibration,'initialization':init,'thermal':{'maximum_temperature_c':monitor.maximum_temperature,'events':monitor.events},
      'memory':{'max_used_mib':monitor.maximum_memory_mib,'torch_peak_reserved_mib':torch.cuda.max_memory_reserved(device)/2**20},
      'runtime_seconds':time.perf_counter()-started,'checkpoint_reload':{'success':True,'sha256':verified['verified_sha256']},
      'release_gate':'dentist review and connected predicted-crop evaluation required before frontend use'}
    (output/'pilot_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--fold',type=int,default=0);p.add_argument('--epochs',type=int,default=10);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--v1-checkpoint',type=Path,default=DEFAULT_V1);p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);run(p.parse_args())
if __name__=='__main__':main()
