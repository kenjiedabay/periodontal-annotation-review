"""No-training BL-d/RL-d and collapse analysis for the v2.1 tiny-set checkpoint."""
from __future__ import annotations
import csv,json,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from torch.utils.data import DataLoader,Subset
from .evaluation import decode_heatmaps
from .model import balanced_masked_heatmap_loss
from .model_v21 import SharedHeadPerioLandmarkNet
from .schema import LANDMARK_INDEX,LANDMARK_NAMES,TOOTH_CLASSES
from .train import DEFAULT_MANIFEST
from .training_data import PerioCropDataset

ROOT=Path(__file__).resolve().parents[3];RUN=ROOT/'artifacts/perio-kpt-landmarks/gate3/v21_tiny_overfit_fold0';OUT=ROOT/'artifacts/perio-kpt-landmarks/gate3/v21_failure_analysis_v1'
RECORDS=json.loads((RUN/'selected_records.json').read_text()); PAIRS=(('CEJ-m','CEJ-d'),('BL-m','BL-d'),('RL-m','RL-d'))

def peaks(channel,valid,count=5,radius=8):
    value=channel.copy();value[~valid]=-np.inf;result=[]
    for _ in range(count):
        index=int(np.argmax(value));score=float(value.flat[index])
        if not np.isfinite(score):break
        y,x=np.unravel_index(index,value.shape);result.append({'x':float(x),'y':float(y),'confidence':score});yy,xx=np.ogrid[:value.shape[0],:value.shape[1]];value[(xx-x)**2+(yy-y)**2<radius**2]=-np.inf
    return result

def run(output:Path=OUT):
    if output.exists() and any(output.iterdir()):raise FileExistsError(f'immutable diagnostic exists: {output}')
    output.mkdir(parents=True);manifest=json.loads(DEFAULT_MANIFEST.read_text());fold=manifest['folds'][0];dataset=PerioCropDataset(DEFAULT_MANIFEST,fold['train_image_ids'],256,TOOTH_CLASSES);by_id={a.record_id:i for i,(_,a) in enumerate(dataset.records)};subset=Subset(dataset,[by_id[x['record_id']] for x in RECORDS]);loader=DataLoader(subset,batch_size=1,shuffle=False,num_workers=0)
    checkpoint=torch.load(RUN/'best.pt',map_location='cpu',weights_only=False);model=SharedHeadPerioLandmarkNet();model.load_state_dict(checkpoint['model_state_dict']);model.eval();cases=[];collapses=[]
    with torch.inference_mode():
      for batch in loader:
        logits,class_logits=model(batch['image']);prob=logits.sigmoid();decoded,confidence=decode_heatmaps(prob,batch['valid_content']);rid=batch['record_id'][0];available=batch['availability'][0].bool();target=batch['points'][0];prediction=decoded[0];valid=batch['valid_content'][0].bool().numpy();image=(batch['image'][0,0].numpy()*255).astype(np.uint8);ys,xs=np.where(valid);content_box=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]
        _,losses=balanced_masked_heatmap_loss(logits,batch['target'],available[None].float(),batch['valid_content']);channel_data={}
        for name in ('BL-m','BL-d','RL-m','RL-d'):
            i=LANDMARK_INDEX[name]
            if not available[i]:continue
            secondary=peaks(prob[0,i].numpy(),valid);t=target[i].numpy();p=prediction[i].numpy();counterpart={'BL-d':'BL-m','RL-d':'RL-m','BL-m':'BL-d','RL-m':'RL-d'}[name];ci=LANDMARK_INDEX[counterpart];counter=target[ci].numpy() if available[ci] else None
            channel_data[name]={'target':t.tolist(),'prediction':p.tolist(),'error_pixels':float(np.linalg.norm(p-t)),'confidence':float(confidence[0,i]),'top_peaks':secondary,'correct_peak_rank':next((rank+1 for rank,peak in enumerate(secondary) if np.linalg.norm(np.array([peak['x'],peak['y']])-t)<=8),None),'foreground_loss':float(losses['foreground'][0,i]),'background_loss':float(losses['background'][0,i]),'coordinate_l1_normalized':float(np.abs(p-t).mean()/256),'distance_to_counterpart_target':float(np.linalg.norm(p-counter)) if counter is not None else None,'closer_to_counterpart_than_own':bool(counter is not None and np.linalg.norm(p-counter)<np.linalg.norm(p-t))}
        case_collapses=[]
        for left,right in PAIRS:
            a,b=LANDMARK_INDEX[left],LANDMARK_INDEX[right]
            if available[a] and available[b]:
                distance=float(torch.linalg.vector_norm(prediction[a]-prediction[b]));
                if distance<5:case_collapses.append({'pair':[left,right],'distance_pixels':distance});collapses.append({'record_id':rid,'pair':[left,right],'distance_pixels':distance})
        distal_targets=[target[LANDMARK_INDEX[n]].numpy() for n in ('BL-d','RL-d') if available[LANDMARK_INDEX[n]]];edge=min([min(t[0]-content_box[0],content_box[2]-t[0],t[1]-content_box[1],content_box[3]-t[1]) for t in distal_targets],default=None)
        cases.append({'record_id':rid,'class_id':int(batch['class_id'][0]),'predicted_class_id':int(class_logits.argmax(1)[0]),'image_quality_proxy':{'contrast_std':float(image[valid].std()),'laplacian_variance':float(cv2.Laplacian(image,cv2.CV_64F)[valid].var())},'crop_context':{'valid_content_box':content_box,'minimum_distal_target_to_content_edge_pixels':float(edge) if edge is not None else None,'context_flag':bool(edge is not None and edge<8)},'channels':channel_data,'collapses':case_collapses})
    affected=[case for case in cases if case['collapses'] or any(v['error_pixels']>8 for k,v in case['channels'].items() if k in ('BL-d','RL-d'))]
    package=output/'expert_review_package';reviewer=package/'reviewer_bundle';analyst=package/'analyst_only';images=reviewer/'images';images.mkdir(parents=True);analyst.mkdir(parents=True);key=[];review_rows=[]
    for number,case in enumerate(affected,1):
        case_id=f'DISTAL-{number:03d}';sample=dataset[by_id[case['record_id']]];gray=(sample['image'][0].numpy()*255).astype(np.uint8);overlay=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        for name in ('CEJ-m','BL-m','RL-m','CEJ-d','BL-d','RL-d','RL-c'):
            i=LANDMARK_INDEX[name]
            if bool(sample['availability'][i]):x,y=(int(round(v)) for v in sample['points'][i].tolist());cv2.circle(overlay,(x,y),4,(0,255,0),-1);cv2.putText(overlay,name,(x+5,max(10,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.32,(0,255,0),1)
        path=images/f'{case_id}.png';cv2.imwrite(str(path),overlay);key.append({'case_id':case_id,'record_id':case['record_id'],'class_id':case['class_id'],'selection_reason':'distal_error_or_remaining_collapse','image_sha256':hashlib.sha256(path.read_bytes()).hexdigest()});review_rows.append({'case_id':case_id,'root_class':['single_root','double_root','triple_root'][case['class_id']],'bl_d_correct':'','rl_d_correct':'','mesial_distal_association_correct':'','surface_assessable':'','reason_codes':'','comments':''})
    fields=list(review_rows[0]) if review_rows else ['case_id'];
    with (reviewer/'review_form.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(review_rows)
    (reviewer/'README.md').write_text('# Blinded distal-landmark review\n\nReview only the green ground-truth landmarks. For BL-d and RL-d answer yes, no, uncertain, or not_applicable. Confirm mesial/distal association and surface assessability. If no or uncertain, provide a reason: misplaced, reversed, not_visible, overlapping_anatomy, low_image_quality, crop_context_insufficient, definition_ambiguous, or other. Do not diagnose disease or edit images.\n',encoding='utf-8');(analyst/'blinding_key.json').write_text(json.dumps(key,indent=2),encoding='utf-8')
    summary={'scope':'no training; eight fixed v2.1 tiny-set crops','checkpoint':str(RUN/'best.pt'),'cases':cases,'remaining_collapses':collapses,'affected_review_cases':len(affected),'reviewer_bundle':str(reviewer),'interpretation':{'label_ambiguity':'requires blinded dental-expert review; not inferred from model error alone','source_labels_modified':False}}
    (output/'failure_analysis.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps({'remaining_collapses':collapses,'affected_review_cases':len(affected),'output':str(output)},indent=2));return summary
if __name__=='__main__':run()
