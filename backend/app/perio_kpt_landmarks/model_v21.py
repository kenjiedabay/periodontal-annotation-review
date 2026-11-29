"""Perio-KPT v2.1: v1-compatible shared landmarks plus root classification."""
from __future__ import annotations
from pathlib import Path
import torch
from torch import nn
from .model import PerioLandmarkNet,balanced_masked_heatmap_loss
from .model_v2 import CLASS_APPLICABILITY,soft_coordinates

class SharedHeadPerioLandmarkNet(PerioLandmarkNet):
    def __init__(self):
        super().__init__(11); self.classifier=nn.Linear(512,3)
    def forward(self,image):
        stem=self.stem(image);one=self.layer1(self.pool(stem));two=self.layer2(one);three=self.layer3(two);four=self.layer4(three)
        classes=self.classifier(nn.functional.adaptive_avg_pool2d(four,1).flatten(1))
        value=self.up4(four,three);value=self.up3(value,two);value=self.up2(value,one);value=self.up1(value,stem)
        value=nn.functional.interpolate(value,scale_factor=2,mode='bilinear',align_corners=False)
        return self.head(value),classes
    def load_v1(self,path:Path)->dict:
        payload=torch.load(path,map_location='cpu',weights_only=False);result=self.load_state_dict(payload['model_state_dict'],strict=False)
        if set(result.missing_keys)!={'classifier.weight','classifier.bias'} or result.unexpected_keys:raise ValueError(f'incompatible v1 checkpoint: {result}')
        return {'source_epoch':payload.get('completed_epoch'),'missing_new_keys':result.missing_keys}

def v21_loss(logits,class_logits,targets,points,availability,valid_content,class_ids,auxiliary_scale:float=1.0):
    applicable=CLASS_APPLICABILITY.to(class_ids.device)[class_ids];visible=availability.bool()&applicable&torch.isfinite(points).all(-1)
    heatmap,detail=balanced_masked_heatmap_loss(logits,targets,visible.float(),valid_content);classification=nn.functional.cross_entropy(class_logits,class_ids)
    predicted=soft_coordinates(logits.float(),valid_content);size=float(logits.shape[-1]);coordinate=nn.functional.smooth_l1_loss(predicted[visible]/size,points.float()[visible]/size)
    separation=logits.sum()*0
    for a,b in ((0,3),(1,4)):
        mask=visible[:,a]&visible[:,b]
        if mask.any():separation+=torch.relu(.04-torch.linalg.vector_norm((predicted[:,a]-predicted[:,b])/size,dim=-1)[mask]).mean()
    order=logits.sum()*0;terms=0
    for item in range(len(class_ids)):
        root=6 if int(class_ids[item])==0 else 2
        for cej,bone,apex in ((0,1,root),(3,4,6 if int(class_ids[item])==0 else 5)):
            if bool(visible[item,cej]&visible[item,bone]&visible[item,apex]):
                axis=predicted[item,apex]-predicted[item,cej];fraction=((predicted[item,bone]-predicted[item,cej])*axis).sum()/axis.square().sum().clamp_min(1);order+=torch.relu(-fraction)+torch.relu(fraction-1.25);terms+=1
    order=order/max(1,terms);total=heatmap+.10*classification+.05*coordinate+auxiliary_scale*(.01*separation+.01*order)
    return total,{'heatmap':heatmap,'classification':classification,'coordinate':coordinate,'separation':separation,'anatomical_order':order,'visible':visible,'predicted':predicted,'foreground':detail['foreground'],'background':detail['background']}
