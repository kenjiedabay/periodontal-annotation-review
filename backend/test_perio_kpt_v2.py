import torch
from app.perio_kpt_landmarks.model_v2 import (CLASS_APPLICABILITY,ClassAwarePerioLandmarkNet,
                                               class_aware_loss,select_class_heatmaps)


def test_v2_outputs_class_specific_heatmaps_and_root_class():
    model=ClassAwarePerioLandmarkNet().eval()
    with torch.inference_mode(): heatmaps,classes=model(torch.zeros((2,3,64,64)))
    assert heatmaps.shape==(2,3,11,64,64); assert classes.shape==(2,3)
    selected=select_class_heatmaps(heatmaps,torch.tensor([0,2])); assert selected.shape==(2,11,64,64)
    assert torch.isfinite(heatmaps).all() and torch.isfinite(classes).all()


def test_class_applicability_excludes_non_anatomical_channels():
    assert CLASS_APPLICABILITY[0].tolist()==[True,True,False,True,True,False,True,False,False,False,False]
    assert not bool(CLASS_APPLICABILITY[:,10].any())


def test_v2_composite_loss_is_finite_and_differentiable():
    all_logits=torch.zeros((2,3,11,16,16),requires_grad=True); class_logits=torch.zeros((2,3),requires_grad=True)
    target=torch.zeros((2,11,16,16)); target[:,0,5,5]=1; target[:,1,8,5]=1; target[:,3,5,10]=1; target[:,4,8,10]=1; target[:,6,14,8]=1
    points=torch.full((2,11,2),float('nan')); points[:,0]=torch.tensor([5.,5.]);points[:,1]=torch.tensor([5.,8.]);points[:,3]=torch.tensor([10.,5.]);points[:,4]=torch.tensor([10.,8.]);points[:,6]=torch.tensor([8.,14.])
    available=torch.isfinite(points).all(-1).float(); content=torch.ones((2,16,16)); classes=torch.tensor([0,0])
    loss,parts=class_aware_loss(all_logits,class_logits,target,points,available,content,classes)
    assert torch.isfinite(loss); assert set(('heatmap','classification','coordinate','separation','anatomical_order'))<=set(parts)
    loss.backward(); assert torch.isfinite(all_logits.grad).all(); assert torch.isfinite(class_logits.grad).all()
