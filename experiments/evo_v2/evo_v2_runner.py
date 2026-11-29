#!/usr/bin/env python3
"""Resumable, frozen-ASFE EVO v2 forward runner.

Development uses the 12 pre-inspected G0 pairs and Gaussian signals. Evaluation
cohort selection must be frozen before execution; use --exclude-ids to exclude
G0 IDs and --shape ellipse only for reserved-shape evaluation.
"""
import argparse,csv,hashlib,json,math,random,time,sys
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from network import ASFEFusion

PARAMS=[(.05,3),(.10,3),(.05,7),(.10,7)]
def checkpoint_state(path):
 s=torch.load(path,map_location='cpu',weights_only=True)
 for k in ('state_dict','model_state_dict','model'):
  if isinstance(s,dict) and isinstance(s.get(k),dict):s=s[k];break
 if isinstance(s,dict) and s and all(str(k).startswith('module.') for k in s):s={k[7:]:v for k,v in s.items()}
 return s
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read_img(p):
 a=cv2.imread(str(p),0)
 if a is None:raise FileNotFoundError(p)
 if a.shape!=(256,256):raise ValueError(f'{p}: expected 256x256, got {a.shape}')
 return a.astype(np.float32)/255.
def centers(img,n=16):
 # Fixed 4x4 spatial grid; move each point to the nearest non-background pixel
 # inside a bounded 9x9 window. Candidate locations depend on original CT only.
 h,w=img.shape;fg=img>0.02;out=[]
 for gy in range(4):
  for gx in range(4):
   x=int(round((gx+.5)*w/4));y=int(round((gy+.5)*h/4));ys,xs=np.where(fg[max(0,y-4):min(h,y+5),max(0,x-4):min(w,x+5)])
   if len(xs):
    ix=int(np.argmin((xs+x-4-x)**2+(ys+y-4-y)**2));x=int(xs[ix]+max(0,x-4));y=int(ys[ix]+max(0,y-4))
   out.append((x,y))
 return out
def make_signal(shape,center,amp,sigma,sign):
 h=w=256;y,x=np.mgrid[:h,:w];cx,cy=center
 if shape=='gaussian':q=((x-cx)**2+(y-cy)**2)/(2*sigma*sigma)
 else:q=((x-cx)**2/(2*(1.5*sigma)**2)+(y-cy)**2/(2*(.75*sigma)**2))
 support=q<=4.5 # predefined radius 3 sigma; elliptical q uses its standardized radius
 signal=np.zeros((h,w),dtype=np.float32)
 signal[support]=(1 if sign=='bright' else -1)*amp*np.exp(-q[support]).astype(np.float32)
 mask=np.zeros((h,w),dtype=np.float32);mask[support]=np.exp(-q[support]).astype(np.float32)
 return signal,mask
def obs_score(image,mask,pol):
 # Fixed high-pass, known-location non-prewhitening matched filter.
 g=mask.astype(np.float32);g=g-g.mean();hp=image-cv2.GaussianBlur(image,(0,0),sigmaX=4)
 return float(pol*np.sum(hp*g)/(np.linalg.norm(g)+1e-12))
def roi_annulus(image,mask,pol):
 support=mask>=np.exp(-.5);outer=cv2.dilate(support.astype(np.uint8),np.ones((25,25),np.uint8))>0;ann=outer&~support
 return float(pol*(image[support].mean()-image[ann].mean())) if ann.any() else float('nan')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',type=Path,required=True);ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--out',type=Path,default=Path('experiments/evo_v2/output'));ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');ap.add_argument('--split',choices=['development','evaluation'],default='development');ap.add_argument('--pilot-dir',type=Path);ap.add_argument('--exclude-ids',type=Path);ap.add_argument('--shape',choices=['gaussian','ellipse'],default='gaussian');ap.add_argument('--pairs',type=int,default=12);ap.add_argument('--batch-size',type=int,default=4);ap.add_argument('--max-interventions',type=int,default=0);ap.add_argument('--preflight-only',action='store_true');ap.add_argument('--seed',type=int,default=2701);a=ap.parse_args()
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 dev=torch.device(a.device)
 if dev.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable in this environment')
 state=checkpoint_state(a.checkpoint);model=ASFEFusion().to(dev).eval();load_result=model.load_state_dict(state,strict=True)
 ctroot=a.dataset/'test/CT';mrroot=a.dataset/'test/MRI';ex=set()
 if a.exclude_ids:
  ex={x.strip().split('.')[0] for x in a.exclude_ids.read_text().splitlines() if x.strip()}
 if a.pilot_dir:
  ex|={p.stem for p in (a.pilot_dir/'original/CT').glob('*.npy')}
 ids=sorted(p.stem for p in ctroot.glob('*.png') if (mrroot/f'{p.stem}.png').exists())
 if a.split=='evaluation':ids=[i for i in ids if i not in ex]
 elif a.pilot_dir:ids=sorted(p.stem for p in (a.pilot_dir/'original/CT').glob('*.npy') if (mrroot/f'{p.stem}.png').exists())
 ids=ids[:a.pairs]
 if not ids:raise RuntimeError('No paired images found for requested cohort')
 if a.preflight_only:
  from collections import defaultdict
  counts=defaultdict(lambda:[0,0])
  for cid in ids:
   ct=read_img(ctroot/f'{cid}.png');mr=read_img(mrroot/f'{cid}.png')
   for mod,img in [('CT',ct),('MRI',mr)]:
    for cx,cy in centers(ct):
     for amp,sigma in PARAMS:
      for sign in ('bright','dark'):
       delta,_=make_signal(a.shape,(cx,cy),amp,sigma,sign);valid=bool((img+delta).min()>=0 and (img+delta).max()<=1);z=counts[(mod,sign,str(amp),str(sigma))];z[1]+=1;z[0]+=int(valid)
  a.out.mkdir(parents=True,exist_ok=True)
  with (a.out/'preflight_validity.csv').open('w',newline='') as f:
   w=csv.writer(f);w.writerow(['modality','polarity','amplitude','sigma_px','valid','attempted','valid_rate'])
   for k,v in sorted(counts.items()):w.writerow([*k,v[0],v[1],v[0]/v[1]])
  print(f'Preflight only: {sum(v[0] for v in counts.values())}/{sum(v[1] for v in counts.values())} valid; no ASFE inference performed.')
  return
 a.out.mkdir(parents=True,exist_ok=True);(a.out/'original').mkdir(exist_ok=True);(a.out/'counterfactual').mkdir(exist_ok=True)
 config={'seed':a.seed,'split':a.split,'image_ids':ids,'excluded_development_ids':sorted(ex),'shape':a.shape,'design_parameters':PARAMS,'locations_per_modality_pair':16,'modalities':['CT','MRI'],'signs':['bright','dark'],'invalid_policy':'reject if any modified pixel outside [0,1]; no clipping/rescaling','grid':'systematic 4x4 CT foreground proxy; nearest nonzero center within 9x9','checkpoint':str(a.checkpoint.resolve()),'checkpoint_sha256':sha(a.checkpoint),'strict_load':'all keys matched','device':str(dev),'batch_size':a.batch_size,'fpr_points':[.05,.10,.20],'note':'observer fitting/thresholds require development split only; inference outputs are individual images'}
 (a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
 csvpath=a.out/'interventions.csv';fields=['pair','trial_id','split','signal_family','support_radius_sigma','modality','sign','amplitude','sigma_px','center_x','center_y','attempted','valid','invalid_reason','input_min','input_max','signal_min','signal_max','source_observer_present','source_observer_absent','average_observer_present','average_observer_absent','fused_observer_present','fused_observer_absent','npwmf_source_present','npwmf_source_absent','npwmf_average_present','npwmf_average_absent','npwmf_fused_present','npwmf_fused_absent','signal_transfer','source_delta_roi','fused_delta_roi','average_delta_roi','source_mae_delta','fused_mae_delta','runtime_s','gpu_peak_allocated_bytes','exploratory']
 existing=set();existing_valid=0
 if csvpath.exists():
  with csvpath.open() as f:
   oldrows=list(csv.DictReader(f));existing={r['trial_id'] for r in oldrows};existing_valid=sum(r['valid']=='1' for r in oldrows)
 newfile=not csvpath.exists();handle=csvpath.open('a',newline='');writer=csv.DictWriter(handle,fieldnames=fields)
 if newfile:writer.writeheader();handle.flush()
 for cid in ids:
  ct=read_img(ctroot/f'{cid}.png');mr=read_img(mrroot/f'{cid}.png');x=torch.from_numpy(ct[None,None]).to(dev);y=torch.from_numpy(mr[None,None]).to(dev)
  op=a.out/'original'/f'{cid}.npz'
  if op.exists():orig=np.load(op)['fused']
  else:
   with torch.inference_mode():orig=model(x,y).cpu().numpy()[0,0]
   np.savez_compressed(op,ct=ct,mri=mr,fused=orig)
  trials=[]
  for mod,img in [('CT',ct),('MRI',mr)]:
   for li,(cx,cy) in enumerate(centers(ct)):
    for amp,sigma in PARAMS:
     for sign in ('bright','dark'):
      tid=f'{cid}_{mod}_{li:02d}_{a.shape}_{sign}_a{amp:g}_s{sigma:g}'
      if tid in existing:continue
      delta,mask=make_signal(a.shape,(cx,cy),amp,sigma,sign);modified=img+delta;valid=bool(modified.min()>=0 and modified.max()<=1)
      reason='' if valid else 'out_of_range_no_clipping'
      record={'pair':cid,'trial_id':tid,'split':a.split,'signal_family':a.shape,'support_radius_sigma':3,'modality':mod,'sign':sign,'amplitude':amp,'sigma_px':sigma,'center_x':cx,'center_y':cy,'attempted':1,'valid':int(valid),'invalid_reason':reason,'input_min':float(modified.min()),'input_max':float(modified.max()),'signal_min':float(delta.min()),'signal_max':float(delta.max()),'source_observer_present':'','source_observer_absent':'','average_observer_present':'','average_observer_absent':'','fused_observer_present':'','fused_observer_absent':'','npwmf_source_present':'','npwmf_source_absent':'','npwmf_average_present':'','npwmf_average_absent':'','npwmf_fused_present':'','npwmf_fused_absent':'','signal_transfer':'','source_delta_roi':'','fused_delta_roi':'','average_delta_roi':'','source_mae_delta':'','fused_mae_delta':'','runtime_s':'','gpu_peak_allocated_bytes':'' ,'exploratory':True}
      if valid:
       a1=modified if mod=='CT' else ct;b1=modified if mod=='MRI' else mr;trials.append((record,a1,b1,modified,mask))
      else:
       writer.writerow(record);handle.flush();existing.add(tid)
  if a.max_interventions:trials=trials[:max(0,a.max_interventions-existing_valid)]
  for start in range(0,len(trials),a.batch_size):
   batch=trials[start:start+a.batch_size];aa=torch.from_numpy(np.stack([q[1] for q in batch])[:,None]).to(dev);bb=torch.from_numpy(np.stack([q[2] for q in batch])[:,None]).to(dev)
   if dev.type=='cuda':torch.cuda.reset_peak_memory_stats(dev)
   t0=time.perf_counter()
   with torch.inference_mode():out=model(aa,bb).cpu().numpy()[:,0]
   elapsed=time.perf_counter()-t0;peak=torch.cuda.max_memory_allocated(dev) if dev.type=='cuda' else 0
   for j,(rec,aa0,bb0,modified,mask) in enumerate(batch):
    fused=out[j];mod=rec['modality'];src=aa0 if mod=='CT' else bb0;origsrc=ct if mod=='CT' else mr;avg=(aa0+bb0)/2;roi=mask>=np.exp(-.5);dsrc=src-origsrc;df=fused-orig;davg=avg-(ct+mr)/2
    pol=1 if rec['sign']=='bright' else -1
    rec.update(source_observer_present=roi_annulus(src,mask,pol),source_observer_absent=roi_annulus(origsrc,mask,pol),average_observer_present=roi_annulus(avg,mask,pol),average_observer_absent=roi_annulus((ct+mr)/2,mask,pol),fused_observer_present=roi_annulus(fused,mask,pol),fused_observer_absent=roi_annulus(orig,mask,pol),npwmf_source_present=obs_score(src,mask,pol),npwmf_source_absent=obs_score(origsrc,mask,pol),npwmf_average_present=obs_score(avg,mask,pol),npwmf_average_absent=obs_score((ct+mr)/2,mask,pol),npwmf_fused_present=obs_score(fused,mask,pol),npwmf_fused_absent=obs_score(orig,mask,pol),signal_transfer=float(np.sum(df[roi]*davg[roi])/(np.sum(davg[roi]**2)+1e-12)),source_delta_roi=float(dsrc[roi].mean()),fused_delta_roi=float(df[roi].mean()),average_delta_roi=float(davg[roi].mean()),source_mae_delta=float(np.mean(np.abs(dsrc[roi]))),fused_mae_delta=float(np.mean(np.abs(df[roi]))),runtime_s=elapsed/len(batch),gpu_peak_allocated_bytes=peak)
    dest=a.out/'counterfactual'/f"{rec['trial_id']}.npz";np.savez_compressed(dest,source=src,fused=fused,average=avg,mask=mask,original_source=origsrc,original_fused=orig)
    writer.writerow(rec);handle.flush();existing.add(rec['trial_id']);existing_valid+=1
   print(f'{cid}: {min(start+len(batch),len(trials))}/{len(trials)} pending interventions; {elapsed:.2f}s batch',flush=True)
  print(f'finished pair {cid}; valid interventions processed={len(trials)}',flush=True)
 handle.close();print(f'Completed/resumable output: {a.out}; device={dev}; strict keys={len(state)}',flush=True)
if __name__=='__main__':main()
