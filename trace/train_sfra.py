#!/usr/bin/env python3
"""Exploratory BCE/dual fitting of the implemented SFRA risk model."""
import argparse,random,json,csv
from pathlib import Path
import sys
import numpy as np,torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from trace.risk_model import SpatialFrequencyRisk
from trace.losses import trace_objective
def make_features(npz,device):
 d=np.load(npz)
 keys=('modality_1','modality_2','spatial','frequency_modality_1','frequency_modality_2','fused_scales')
 return {k:tuple(torch.from_numpy(d[f'{k}_{i}'][None].astype('float32')).to(device) for i in range(4)) for k in keys}
def main():
 p=argparse.ArgumentParser();p.add_argument('--features',type=Path,default=Path('trace_outputs/features'));p.add_argument('--targets',type=Path,default=Path('trace_outputs/oracle'));p.add_argument('--out',type=Path,default=Path('trace_outputs/train_sfra'));p.add_argument('--epochs',type=int,default=20);p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 dev=torch.device(a.device);random.seed(2701);torch.manual_seed(2701);torch.set_num_threads(2)
 ids=sorted(z.stem for z in a.features.glob('*.npz'));random.Random(2701).shuffle(ids);val=set(ids[:4]);train=set(ids[4:]);features={i:make_features(a.features/f'{i}.npz',dev) for i in ids}
 targets={}
 for cid in ids:
  for mod in ('CT','MRI'):
   q=a.targets/f'{cid}_{mod}_target.npz'
   if q.exists():
    z=np.load(q);targets[(cid,mod)]=(torch.from_numpy(z['target'][None,None].astype('float32')).to(dev),torch.from_numpy(z['valid_mask'][None,None].astype(bool)).to(dev))
 history=[]
 for objective in ('bce','dual'):
  model=SpatialFrequencyRisk().to(dev);opt=torch.optim.Adam(model.parameters(),lr=1e-3)
  for ep in range(a.epochs):
   model.train();tl=[]
   for cid in sorted(train):
    for mod in ('CT','MRI'):
     if (cid,mod) not in targets:continue
     y,v=targets[(cid,mod)];out=model(features[cid]);log=out['risk_logits_ct' if mod=='CT' else 'risk_logits_mri']
     if not v.any():continue
     loss=F.binary_cross_entropy_with_logits(log[v],y[v]) if objective=='bce' else trace_objective(log,y,v,beta=.1,gamma=.1)['total']
     opt.zero_grad();loss.backward();opt.step();tl.append(float(loss.detach()))
   model.eval();vl=[]
   with torch.no_grad():
    for cid in sorted(val):
     for mod in ('CT','MRI'):
      if (cid,mod) not in targets:continue
      y,v=targets[(cid,mod)];o=model(features[cid]);log=o['risk_logits_ct' if mod=='CT' else 'risk_logits_mri']
      if v.any():vl.append(float(F.binary_cross_entropy_with_logits(log[v],y[v])))
   history.append({'objective':objective,'epoch':ep+1,'train_loss':float(np.mean(tl)) if tl else None,'validation_bce':float(np.mean(vl)) if vl else None})
  torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'objective':objective,'seed':2701,'train_images':sorted(train),'validation_images':sorted(val),'device_used':str(dev),'architecture':'SpatialFrequencyRisk','exploratory':True},a.out/f'sfra_{objective}.pt')
  labels=[];scores=[]
  with torch.no_grad():
   for cid in sorted(val):
    for mod in ('CT','MRI'):
     if (cid,mod) not in targets:continue
     yy,vv=targets[(cid,mod)];oo=model(features[cid]);pp=torch.sigmoid(oo['risk_logits_'+mod.lower()]);labels.extend(yy[vv].cpu().numpy().tolist());scores.extend(pp[vv].cpu().numpy().tolist())
  positives=sum(float(x) for x in labels);rec=float(np.mean([s>=.5 for y,s in zip(labels,scores) if y>0])) if positives else None
  (a.out/f'sfra_{objective}_metrics.json').write_text(json.dumps({'AUPRC':None if not labels or positives in (0,len(labels)) else 'calculate_with_mixed_labels','recall_at_0.5':rec,'n_valid_regions':len(labels),'positive_regions':int(positives),'negative_regions':int(len(labels)-positives),'train_images':sorted(train),'validation_images':sorted(val),'interpretation':'exploratory image-disjoint; no patient identifiers verified; single-class validation prevents discrimination estimates'},indent=2)+'\n')
  print(objective,'epochs',a.epochs,'train cases',len(train),'validation cases',len(val),'parameters',sum(p.numel() for p in model.parameters()),'device',dev)
 with (a.out/'training_history.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=history[0].keys());w.writeheader();w.writerows(history)
 (a.out/'split.json').write_text(json.dumps({'seed':2701,'train_images':sorted(train),'validation_images':sorted(val),'patient_identity_verified':False,'interpretation':'image-disjoint exploratory split only'},indent=2)+'\n')
if __name__=='__main__':main()
