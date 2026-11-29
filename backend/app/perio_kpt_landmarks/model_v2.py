"""Class-aware Perio-KPT v2 model and anatomically informed objective."""
from __future__ import annotations
#model_v2.py
from pathlib import Path
import torch
from torch import nn
from torchvision.models import resnet18

from .model import ConvBlock, UpBlock, balanced_masked_heatmap_loss

CLASS_APPLICABILITY = torch.tensor([
    # CEJ-m BL-m RL-m CEJ-d BL-d RL-d RL-c FA FBL-m FBL-d ARR
    [1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0],  # single root
    [1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0],  # double root
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],  # triple root
], dtype=torch.bool)


class ClassAwarePerioLandmarkNet(nn.Module):
    def __init__(self, channels: int = 11, classes: int = 3):
        super().__init__(); encoder = resnet18(weights=None)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu); self.pool = encoder.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4
        self.up4 = UpBlock(512, 256, 256); self.up3 = UpBlock(256, 128, 128)
        self.up2 = UpBlock(128, 64, 64); self.up1 = UpBlock(64, 64, 48)
        self.shared = ConvBlock(48, 32)
        self.landmark_heads = nn.ModuleList(nn.Conv2d(32, channels, 1) for _ in range(classes))
        self.classifier = nn.Linear(512, classes)

    def load_encoder(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True); encoder = resnet18(weights=None); encoder.load_state_dict(state)
        self.stem.load_state_dict(nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu).state_dict())
        for target, source in ((self.layer1,encoder.layer1),(self.layer2,encoder.layer2),(self.layer3,encoder.layer3),(self.layer4,encoder.layer4)):
            target.load_state_dict(source.state_dict())

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stem=self.stem(image); one=self.layer1(self.pool(stem)); two=self.layer2(one); three=self.layer3(two); four=self.layer4(three)
        class_logits=self.classifier(nn.functional.adaptive_avg_pool2d(four,1).flatten(1))
        value=self.up4(four,three); value=self.up3(value,two); value=self.up2(value,one); value=self.up1(value,stem)
        value=self.shared(nn.functional.interpolate(value,scale_factor=2,mode="bilinear",align_corners=False))
        return torch.stack([head(value) for head in self.landmark_heads],dim=1), class_logits


def select_class_heatmaps(all_logits: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
    return all_logits[torch.arange(all_logits.shape[0],device=all_logits.device),class_ids]


def soft_coordinates(logits: torch.Tensor, valid_content: torch.Tensor, temperature: float=.1) -> torch.Tensor:
    b,c,h,w=logits.shape; mask=valid_content[:,None].bool()
    flat=(logits/temperature).masked_fill(~mask,-1e4).reshape(b,c,-1).softmax(-1)
    yy,xx=torch.meshgrid(torch.arange(h,device=logits.device,dtype=logits.dtype),torch.arange(w,device=logits.device,dtype=logits.dtype),indexing="ij")
    return torch.stack(((flat*xx.flatten()).sum(-1),(flat*yy.flatten()).sum(-1)),dim=-1)


def class_aware_loss(all_logits: torch.Tensor, class_logits: torch.Tensor, targets: torch.Tensor,
                     points: torch.Tensor, availability: torch.Tensor, valid_content: torch.Tensor,
                     class_ids: torch.Tensor) -> tuple[torch.Tensor,dict]:
    logits=select_class_heatmaps(all_logits,class_ids)
    applicable=CLASS_APPLICABILITY.to(class_ids.device)[class_ids]
    visible=availability.bool() & applicable & torch.isfinite(points).all(-1)
    heatmap,parts=balanced_masked_heatmap_loss(logits,targets,visible.float(),valid_content)
    classification=nn.functional.cross_entropy(class_logits,class_ids)
    # Coordinate geometry stays in float32 even under AMP. A 256x256 spatial
    # softmax in float16 produced non-finite backward values during the first
    # protected smoke attempt, which the finite-gradient guard correctly stopped.
    predicted=soft_coordinates(logits.float(),valid_content); scale=float(logits.shape[-1])
    coordinate=nn.functional.smooth_l1_loss(predicted[visible]/scale,points.float()[visible]/scale) if visible.any() else logits.sum()*0
    separation=logits.sum()*0
    for left,right in ((0,3),(1,4)):
        mask=visible[:,left]&visible[:,right]
        if mask.any(): separation=separation+torch.relu(.04-torch.linalg.vector_norm((predicted[:,left]-predicted[:,right])/scale,dim=-1)[mask]).mean()
    order=logits.sum()*0
    for item in range(logits.shape[0]):
        root=6 if int(class_ids[item])==0 else 2
        for cej,bone,apex in ((0,1,root),(3,4,6 if int(class_ids[item])==0 else 5)):
            if bool(visible[item,cej]&visible[item,bone]&visible[item,apex]):
                axis=predicted[item,apex]-predicted[item,cej]; denom=axis.square().sum().clamp_min(1)
                fraction=((predicted[item,bone]-predicted[item,cej])*axis).sum()/denom
                order=order+torch.relu(-fraction)+torch.relu(fraction-1.25)
    order=order/max(1,logits.shape[0])
    total=heatmap+.2*classification+.1*coordinate+.05*separation+.05*order
    return total,{"heatmap":heatmap,"classification":classification,"coordinate":coordinate,"separation":separation,"anatomical_order":order,"foreground":parts["foreground"],"background":parts["background"]}
