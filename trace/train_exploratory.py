#!/usr/bin/env python3
"""Fit image-disjoint exploratory risk-head ablations on cached G0.2 targets.

This intentionally does not claim patient-disjoint evaluation. Requires outputs
from build_oracle_targets.py and cache_features.py.
"""
import argparse,csv,random,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
from trace.losses import trace_objective

def groups(x,n=8):return np.stack([a.mean(0) for a in np.array_split(x,n,axis=0)])
def load_x(p,mod,kind):
 d=p if hasattr(p,'__getitem__') and not isinstance(p,(str,Path)) else np.load(p);m=mod;i=1 if m=='CT' else 2
 if kind=='image':
  s=d['image_'+m.lower()][0];f=d['fused'][0];return np.stack([s,f,np.abs(s-f)])
 parts=[]
 for j in range(4):
  enc=groups(d[f'modality_{i}_{j}']);
  if kind in ('spatial','combined','full'):parts.extend([enc,groups(d[f'spatial_{j}'])])
  if kind in ('frequency','combined','full'):parts.extend([enc,groups(d[f'frequency_modality_{i}_{j}']),groups(d[f'frequency_modality_{3-i}_{j}']),groups(d[f'frequency_{j}'])])
  if kind=='full':parts.append(groups(d[f'fused_scales_{j}']))
 return np.concatenate(parts,axis=0).astype(np.float32)
class Head(nn.Module):
 def __init__(self,c):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(c,32,3,padding=1),nn.GELU(),nn.Conv2d(32,16,3,padding=1),nn.GELU(),nn.Conv2d(16,1,1))
 def forward(self,x):return self.net(x)
def average_precision(y,p):
 y=np.asarray(y).astype(bool);p=np.asarray(p)
 if not y.any() or y.all():return None
 order=np.argsort(-p,kind='stable');ys=y[order];rec=np.cumsum(ys)/ys.sum();prec=np.cumsum(ys)/(np.arange(len(ys))+1)
 return float((prec*ys).sum()/ys.sum())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--features',type=Path,default=Path('trace_outputs/features'));ap.add_argument('--targets',type=Path,default=Path('trace_outputs/oracle'));ap.add_argument('--out',type=Path,default=Path('trace_outputs/train'));ap.add_argument('--epochs',type=int,default=30);ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 device=torch.device(a.device)
 random.seed(2701);torch.manual_seed(2701);torch.set_num_threads(2)
 cases=sorted(p.stem for p in a.features.glob('*.npz'));random.Random(2701).shuffle(cases);val=set(cases[:4]);train=set(cases[4:])
 data=[]
 for cid in cases:
  for mod in ('CT','MRI'):
   tp=a.targets/f'{cid}_{mod}_target.npz'
   if not tp.exists():continue
   z=np.load(tp);data.append((cid,mod,z['target'].astype('float32')[None],z['valid_mask'].astype(bool)[None]))
 ablations=('image','spatial','frequency','combined','full');history=[]
 for kind in ablations:
  for objective in (('bce','dual') if kind=='full' else ('bce',)):
   feats={}
   for cid,mod,_,_ in data:feats[(cid,mod)]=load_x(a.features/f'{cid}.npz',mod,kind)
   nchan=next(iter(feats.values())).shape[0];model=Head(nchan).to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-3)
   for ep in range(a.epochs):
    model.train();losses=[]
    for cid,mod,y,v in data:
     if cid not in train or not v.any():continue
     x=torch.from_numpy(feats[(cid,mod)][None]).to(device);yt=torch.from_numpy(y[None]).to(device);vm=torch.from_numpy(v[None]).to(device);logit=model(x)
     loss=F.binary_cross_entropy_with_logits(logit[vm],yt[vm]) if objective=='bce' else trace_objective(logit,yt,vm,beta=.1,gamma=.1)['total']
     opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
    model.eval();vl=[]
    with torch.no_grad():
     for cid,mod,y,v in data:
      if cid not in val or not v.any():continue
      logit=model(torch.from_numpy(feats[(cid,mod)][None]).to(device));yt0=torch.from_numpy(y[None]).to(device);vm0=torch.from_numpy(v[None]).to(device)
      vl.append(float(F.binary_cross_entropy_with_logits(logit[vm0],yt0[vm0])))
    history.append({'kind':kind,'objective':objective,'epoch':ep+1,'train_loss':float(np.mean(losses)) if losses else float('nan'),'validation_bce':float(np.mean(vl)) if vl else float('nan')})
   model.eval();yp=[];yt=[];vm=[];valcases=[]
   with torch.no_grad():
    for cid,mod,y,v in data:
     if cid not in val or not v.any():continue
     pred=torch.sigmoid(model(torch.from_numpy(feats[(cid,mod)][None]).to(device))).cpu().numpy()[0]
     yp.extend(pred[v].tolist());yt.extend(y[v].tolist());vm.extend(v[v].tolist());valcases.append(cid)
   apv=average_precision(yt,yp)
   rec=float(np.mean((np.asarray(yp)>=.5)[np.asarray(yt)>0])) if any(yt) else None
   torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'kind':kind,'objective':objective,'input_channels':nchan,'seed':2701,'train_images':sorted(train),'validation_images':sorted(val),'device_used':str(device),'exploratory':True},a.out/f'{kind}_{objective}.pt')
   print(kind,objective,'channels',nchan,'val points',len(yt),'positive',sum(yt),'AUPRC',apv,'recall@.5',rec,'val cases',sorted(set(valcases)))
   (a.out/f'{kind}_{objective}_metrics.json').write_text(json.dumps({'AUPRC':apv,'recall_at_0.5':rec,'n_valid_regions':len(yt),'positive_regions':int(sum(yt)),'negative_regions':len(yt)-int(round(sum(yt))),'train_images':sorted(train),'validation_images':sorted(val),'interpretation':'exploratory image-disjoint only; not patient-disjoint; AUPRC unavailable for single-class validation targets'},indent=2)+'\n')
 with (a.out/'training_history.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=history[0].keys());w.writeheader();w.writerows(history)
if __name__=='__main__':main()
