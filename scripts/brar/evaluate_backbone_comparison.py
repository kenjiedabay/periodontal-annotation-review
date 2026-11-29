"""Paired OOF comparison of the BRAR ResNet-18 and EfficientNet-B0 runs."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score

def metrics(y, p):
    return {"accuracy": float(accuracy_score(y,p)), "macro_f1": float(f1_score(y,p,average="macro",labels=[1,2,3],zero_division=0)),
            "qwk": float(cohen_kappa_score(y,p,weights="quadratic",labels=[1,2,3])), "ordinal_mae": float(np.abs(y-p).mean()),
            "recall_per_level": recall_score(y,p,labels=[1,2,3],average=None,zero_division=0).tolist()}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--resnet",type=Path,default=Path("models/brar_cv_ordinal/oof_predictions.csv")); ap.add_argument("--efficientnet-root",type=Path,default=Path("artifacts/brar-efficientnet-development-2026-11-03/efficientnet_b0")); ap.add_argument("--output",type=Path,default=Path("artifacts/brar-efficientnet-development-2026-11-03/paired_comparison.json")); a=ap.parse_args()
    r=pd.read_csv(a.resnet); r["name"]=r.file_name.map(lambda x:Path(str(x)).name); r=r[["name","y_true","y_pred"]].rename(columns={"y_pred":"resnet18"})
    frames=[pd.read_csv(a.efficientnet_root/f"fold_{k}"/"predictions.csv") for k in range(1,6)]; e=pd.concat(frames); e["name"]=e.file_name.map(lambda x:Path(str(x)).name); e=e[["name","y_true","y_pred"]].rename(columns={"y_pred":"efficientnet_b0"})
    d=r.merge(e,on=["name","y_true"],validate="one_to_one"); assert len(d)==839
    y=d.y_true.to_numpy(); pr={n:d[n].to_numpy() for n in ["resnet18","efficientnet_b0"]}; point={n:metrics(y,p) for n,p in pr.items()}
    rng=np.random.default_rng(42); diffs=[]
    for _ in range(2000):
        i=rng.integers(0,len(y),len(y)); diffs.append(f1_score(y[i],pr["efficientnet_b0"][i],average="macro",labels=[1,2,3],zero_division=0)-f1_score(y[i],pr["resnet18"][i],average="macro",labels=[1,2,3],zero_division=0))
    out={"records":839,"test_evaluated":False,"patient_independence":"UNVERIFIED","point_metrics":point,"efficientnet_minus_resnet_macro_f1":{"point":point["efficientnet_b0"]["macro_f1"]-point["resnet18"]["macro_f1"],"bootstrap_95_percentile_ci":np.percentile(diffs,[2.5,97.5]).tolist(),"resamples":2000,"seed":42}}
    a.output.write_text(json.dumps(out,indent=2),encoding="utf-8"); print(json.dumps(out,indent=2))
if __name__=="__main__": main()
