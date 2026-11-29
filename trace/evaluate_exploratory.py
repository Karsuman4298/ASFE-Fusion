#!/usr/bin/env python3
"""Write exploratory predictor maps and validation baseline review curves."""
import argparse,csv,sys
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from trace.risk_model import SpatialFrequencyRisk
from trace.train_exploratory import Head,load_x

def rank_metrics(scores,y,valid,fraction):
 idx=np.flatnonzero(valid.ravel());order=idx[np.argsort(-scores.ravel()[idx],kind='stable')];n=max(1,int(np.ceil(fraction*len(idx))));pick=order[:n];pos=y.ravel()[idx]>0
 return float((y.ravel()[pick]>0).sum()/max(1,int(pos.sum()))),float(n/len(valid.ravel()))
def main():
 p=argparse.ArgumentParser();p.add_argument('--features',type=Path,default=Path('trace_outputs/features'));p.add_argument('--targets',type=Path,default=Path('trace_outputs/oracle'));p.add_argument('--checkpoint',type=Path,default=Path('trace_outputs/train_sfra/sfra_bce.pt'));p.add_argument('--out',type=Path,default=Path('trace_outputs/evaluation'));p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 dev=torch.device(a.device);ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);sfra=ck.get('architecture')=='SpatialFrequencyRisk';model=(SpatialFrequencyRisk() if sfra else Head(ck['input_channels'])).to(dev).eval();model.load_state_dict(ck['state_dict'],strict=True);rows=[];val=set(ck['validation_images'])
 for fp in sorted(a.features.glob('*.npz')):
  cid=fp.stem;d=np.load(fp)
  if sfra:
   fs={k:tuple(torch.from_numpy(d[f'{k}_{i}'][None].astype('float32')).to(dev) for i in range(4)) for k in ('modality_1','modality_2','spatial','frequency_modality_1','frequency_modality_2','fused_scales')}
   with torch.inference_mode(): pred=model(fs)
  for mod in ('CT','MRI'):
   tp=a.targets/f'{cid}_{mod}_target.npz'
   if not tp.exists():continue
   z=np.load(tp);y=z['target'].astype(bool);v=z['valid_mask'].astype(bool)
   if sfra: score=torch.sigmoid(pred['risk_logits_'+mod.lower()])[0,0].cpu().numpy()
   else:
    x=torch.from_numpy(load_x(fp,mod,ck['kind'])[None]).to(dev)
    with torch.inference_mode():score=torch.sigmoid(model(x))[0,0].cpu().numpy()
   np.savez_compressed(a.out/f'{cid}_{mod}_risk.npz',risk=score,target=y,valid_mask=v)
   if cid not in val:continue
   src=d['image_'+mod.lower()][0];f=d['fused'][0]
   # Grid-scale local contrast and gradient are ranking proxies, not validated anatomy.
   blur=cv2.GaussianBlur(src,(0,0),1.25);contrast=np.abs(src-blur);gx=cv2.Sobel(src,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(src,cv2.CV_32F,0,1,ksize=3);gradient=np.hypot(gx,gy);discrepancy=np.abs(src-f)
   rng=np.random.default_rng(2701+int(cid));methods={'learned':score,'local_contrast':contrast,'gradient':gradient,'source_fusion_discrepancy':discrepancy,'random':rng.random((16,16))}
   for name,s in methods.items():
    for frac in (.1,.25,.5,.75):
     recall,area=rank_metrics(s,y,v,frac);rows.append({'image_id':cid,'modality':mod,'method':name,'review_fraction_of_valid':frac,'review_area_fraction_of_full_grid':area,'failure_recall':recall,'valid_regions':int(v.sum()),'positive_regions':int((y&v).sum()),'negative_regions':int((~y&v).sum()),'split':'image-disjoint exploratory validation','AUPRC':'NA_single_class' if not np.any(y[v]) or np.all(y[v]) else ''})
 with (a.out/'validation_risk_review.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys() if rows else []);w.writeheader();w.writerows(rows)
 (a.out/'interpretation.txt').write_text('Validation targets are single-class in the pilot (all valid regions positive). Ranking AUPRC and comparative discrimination are not estimable. Failure recall at fixed review area is included descriptively and is not evidence of superiority because there are no valid negative target regions. Random ranks use fixed seeds.\n')
 print(f'wrote maps for {len(list(a.features.glob("*.npz")))} images; validation curve rows={len(rows)}; validation images={sorted(val)}')
if __name__=='__main__':main()
