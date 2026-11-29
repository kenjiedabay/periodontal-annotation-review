"""No-training argmax versus structured-decoder evaluation."""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader,Subset
from .evaluation import decode_heatmaps
from .geometry import calculate_rbl
from .model import PerioLandmarkNet
from .model_v21 import SharedHeadPerioLandmarkNet
from .pilot import metric_group
from .schema import LANDMARK_NAMES,TOOTH_CLASSES,rbl_indices
from .structured_decoder import decode_structured
from .train import DEFAULT_MANIFEST
from .training_data import PerioCropDataset

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'artifacts/perio-kpt-landmarks/gate3/structured_decoder_experiment_v1';V1=ROOT/'artifacts/perio-kpt-landmarks/gate2/pilot_fold0_30epoch_resumable_v1/best.pt';V21=ROOT/'artifacts/perio-kpt-landmarks/gate3/v21_tiny_overfit_fold0/best.pt';SELECTED=ROOT/'artifacts/perio-kpt-landmarks/gate3/v21_tiny_overfit_fold0/selected_records.json'

def evaluate(model,loader,device,v21):
    results={name:{'errors':defaultdict(list),'all':[],'rbl':defaultdict(list),'invalid':defaultdict(int),'gt_valid':defaultdict(int),'collapse':0,'eligible':0,'uncertain':0,'not_assessable':0,'accepted':0,'improved':0,'worsened':0,'unchanged':0} for name in ('argmax','structured')}
    model.eval()
    with torch.inference_mode():
      for batch in loader:
        images=batch['image'].to(device);content=batch['valid_content'].to(device)
        if v21:logits,class_logits=model(images);classes=class_logits.argmax(1).cpu()
        else:logits=model(images);classes=batch['class_id']
        probabilities=logits.float().sigmoid().cpu();argmax,_=decode_heatmaps(probabilities,batch['valid_content']);structured=decode_structured(probabilities,batch['valid_content'],classes)
        for item in range(len(batch['record_id'])):
            truth_class=int(batch['class_id'][item]);chosen_class=int(classes[item]);available=batch['availability'][item].bool();target=batch['points'][item];sets={'argmax':argmax[item].numpy(),'structured':np.asarray(structured[item]['points'])};status=structured[item]['status'];results['structured'][status if status in ('uncertain','not_assessable') else 'accepted']+=1
            for name,prediction in sets.items():
                for channel in torch.where(available)[0].tolist():error=float(np.linalg.norm(prediction[channel]-target[channel].numpy()));results[name]['errors'][channel].append(error);results[name]['all'].append(error)
                for a,b in ((0,3),(1,4),(2,5)):
                    if bool(available[a]&available[b]):results[name]['eligible']+=1;results[name]['collapse']+=int(np.linalg.norm(prediction[a]-prediction[b])<5)
                truth=[tuple(x.tolist()) if bool(ok) else None for x,ok in zip(target,available)];pred=[tuple(x) for x in prediction]
                for surface in ('mesial','distal'):
                    gt=calculate_rbl(truth,surface,indices=rbl_indices(truth_class,surface));estimate=calculate_rbl(pred,surface,indices=rbl_indices(chosen_class,surface))
                    if gt['status']=='assessable':results[name]['gt_valid'][surface]+=1
                    if gt['status']=='assessable' and estimate['status']=='assessable':results[name]['rbl'][surface].append(estimate['rbl_percent']-gt['rbl_percent'])
                    elif gt['status']=='assessable':results[name]['invalid'][surface]+=1
            old=np.mean([np.linalg.norm(sets['argmax'][i]-target[i].numpy()) for i in torch.where(available)[0].tolist()]);new=np.mean([np.linalg.norm(sets['structured'][i]-target[i].numpy()) for i in torch.where(available)[0].tolist()]);bucket='improved' if new<old-1e-6 else 'worsened' if new>old+1e-6 else 'unchanged';results['structured'][bucket]+=1
    reports={}
    for name,r in results.items():
        rbl={}
        for surface in ('mesial','distal'):
            values=np.asarray(r['rbl'][surface]);rbl[surface]={'ground_truth_assessable':r['gt_valid'][surface],'paired_assessable':len(values),'invalid':r['invalid'][surface],'coverage':len(values)/max(1,r['gt_valid'][surface]),'mae':float(np.abs(values).mean()) if len(values) else None,'rmse':float(np.sqrt(np.square(values).mean())) if len(values) else None}
        reports[name]={'overall':metric_group(r['all']),'per_landmark':{LANDMARK_NAMES[i]:metric_group(r['errors'][i]) for i in range(11)},'collapse':{'count':r['collapse'],'eligible':r['eligible'],'rate':r['collapse']/max(1,r['eligible'])},'rbl':rbl,'acceptance':{'acceptable':r['accepted'],'uncertain':r['uncertain'],'not_assessable':r['not_assessable']},'case_change':{'improved':r['improved'],'worsened':r['worsened'],'unchanged':r['unchanged']}}
    return reports

def run(output:Path=OUT):
    if output.exists() and any(output.iterdir()):raise FileExistsError(f'immutable output exists: {output}')
    output.mkdir(parents=True,exist_ok=True);manifest=json.loads(DEFAULT_MANIFEST.read_text());fold=manifest['folds'][0];train=PerioCropDataset(DEFAULT_MANIFEST,fold['train_image_ids'],256,TOOTH_CLASSES);validation=PerioCropDataset(DEFAULT_MANIFEST,fold['validation_image_ids'],256,TOOTH_CLASSES);ids=[x['record_id'] for x in json.loads(SELECTED.read_text())];by_id={a.record_id:i for i,(_,a) in enumerate(train.records)};tiny=Subset(train,[by_id[x] for x in ids]);loaders={'tiny8':DataLoader(tiny,batch_size=2,shuffle=False,num_workers=0),'fold0_validation':DataLoader(validation,batch_size=2,shuffle=False,num_workers=0)}
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');models={'v1_epoch12':(PerioLandmarkNet(11),V1,False),'v21_tiny':(SharedHeadPerioLandmarkNet(),V21,True)};report={'scope':'inference only; no optimizer or training','device':str(device),'decoder':{'top_k':5,'nms_radius':8,'minimum_pair_separation':5,'uncertain_margin':.005,'orientation':'joint consistency; no fixed left/right assumption'},'results':{}}
    for model_name,(model,path,is_v21) in models.items():model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model_state_dict']);model.to(device);report['results'][model_name]={split:evaluate(model,loader,device,is_v21) for split,loader in loaders.items()}
    report['decision']={}
    for model_name in models:
        base=report['results'][model_name]['fold0_validation']['argmax'];new=report['results'][model_name]['fold0_validation']['structured'];report['decision'][model_name]={'mean_error_change':new['overall']['mean_pixel_error']-base['overall']['mean_pixel_error'],'pck_0.05_change':new['overall']['pck_0.05']-base['overall']['pck_0.05'],'collapse_change':new['collapse']['count']-base['collapse']['count'],'accepted_coverage':new['acceptance']['acceptable']/len(validation),'accept':new['overall']['mean_pixel_error']<base['overall']['mean_pixel_error'] and new['rbl']['mesial']['mae']<=base['rbl']['mesial']['mae'] and new['rbl']['distal']['mae']<=base['rbl']['distal']['mae'] and new['acceptance']['acceptable']/len(validation)>=.8}
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report['decision'],indent=2));return report
if __name__=='__main__':run()
