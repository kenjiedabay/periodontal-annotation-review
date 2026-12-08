"""Synthetic-only follow-up image projection endpoint."""
from __future__ import annotations
import base64,io
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from fastapi import APIRouter,File,Form,HTTPException,UploadFile

router=APIRouter(prefix='/analysis',tags=['synthetic-followup'])
MODEL=Path(__file__).resolve().parents[2]/'artifacts/denpar-synthetic-followup-generator-v1/best.pt'
class Generator(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(3,32,5,2,2),nn.ReLU(),nn.Conv2d(32,64,3,2,1),nn.ReLU(),nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,1,4,2,1),nn.Sigmoid())
 def forward(self,x):return self.net(x)
@router.post('/synthetic-followup')
async def synthetic_followup(file:UploadFile=File(...),scenario:str=Form(...),change_amount:float=Form(...)):
 if scenario not in {'mild_to_moderate','moderate_to_severe'} or not 0<=change_amount<=260: raise HTTPException(422,'invalid synthetic scenario')
 if not MODEL.is_file():raise HTTPException(503,'synthetic follow-up generator unavailable')
 try:
  raw=await file.read();im=Image.open(io.BytesIO(raw)).convert('L').resize((64,64),Image.Resampling.BILINEAR);base=np.asarray(im,np.float32)/255
 except Exception as e:raise HTTPException(422,'invalid image') from e
 m=Generator();m.load_state_dict(torch.load(MODEL,map_location='cpu',weights_only=True)['state_dict']);m.eval()
 x=np.stack([base,np.full_like(base,change_amount/260),np.full_like(base,1. if scenario=='moderate_to_severe' else 0.)])[None]
 with torch.no_grad():out=m(torch.from_numpy(x)).numpy()[0,0]
 output=Image.fromarray(np.uint8(np.clip(out,0,1)*255)).resize(im.size,Image.Resampling.BILINEAR);buf=io.BytesIO();output.save(buf,format='PNG')
 return {'status':'SYNTHETIC_DEMONSTRATION_ONLY','image_data_url':'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode(),'disclaimer':'Projected synthetic scenario only; not a patient-specific forecast, prognosis, or treatment recommendation.'}
