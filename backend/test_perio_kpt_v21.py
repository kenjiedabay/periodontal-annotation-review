from pathlib import Path
import torch
from app.perio_kpt_landmarks.model_v21 import SharedHeadPerioLandmarkNet,v21_loss

ROOT=Path(__file__).resolve().parents[1]
V1=ROOT/'artifacts/perio-kpt-landmarks/gate2/pilot_fold0_30epoch_resumable_v1/best.pt'

def test_v21_loads_all_v1_localization_weights_exactly():
    model=SharedHeadPerioLandmarkNet();info=model.load_v1(V1);source=torch.load(V1,map_location='cpu',weights_only=False)['model_state_dict']
    assert info['source_epoch']==12
    for name,value in source.items():assert torch.equal(model.state_dict()[name],value)

def test_v21_shared_output_and_classifier_shapes():
    model=SharedHeadPerioLandmarkNet().eval()
    with torch.inference_mode():heatmaps,classes=model(torch.zeros((2,3,64,64)))
    assert heatmaps.shape==(2,11,64,64);assert classes.shape==(2,3)

def test_v21_loss_finite_with_declared_weights():
    logits=torch.zeros((2,11,16,16),requires_grad=True);classes=torch.zeros((2,3),requires_grad=True);target=torch.zeros_like(logits);points=torch.full((2,11,2),float('nan'));available=torch.zeros((2,11));content=torch.ones((2,16,16));ids=torch.tensor([0,1])
    for i in (0,1,3,4):target[:,i,5+i,5]=1;points[:,i]=torch.tensor([5.,float(5+i)]);available[:,i]=1
    points[0,6]=torch.tensor([8.,14.]);available[0,6]=1;target[0,6,14,8]=1
    points[1,2]=torch.tensor([5.,14.]);points[1,5]=torch.tensor([10.,14.]);available[1,2]=available[1,5]=1;target[1,2,14,5]=target[1,5,14,10]=1
    loss,parts=v21_loss(logits,classes,target,points,available,content,ids,.5);assert torch.isfinite(loss);loss.backward();assert torch.isfinite(logits.grad).all();assert torch.isfinite(classes.grad).all();assert parts['visible'].any()
