#!/usr/bin/env python3
"""Run frozen ASFE and an exploratory trained regional predictor on a pair."""
import argparse,sys,time
from pathlib import Path
import cv2,numpy as np,torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from network import ASFEFusion
from trace.train_exploratory import Head,load_x
from trace.cache_features import load_state
from trace.risk_model import SpatialFrequencyRisk

def load_image(p):
 if p.suffix.lower()=='.npy': im=np.load(p).astype(np.float32); im=np.squeeze(im)
 else:
  im=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
  if im is None: raise FileNotFoundError(p)
  im=im.astype(np.float32)/255.
 if im.shape != (256,256): im=cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA)
 return im.astype(np.float32)[None,None]
def pooled(t): return F.adaptive_avg_pool2d(t.float(),(16,16)).squeeze(0).cpu().numpy()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--ct',type=Path,required=True);ap.add_argument('--mri',type=Path,required=True);ap.add_argument('--asfe-checkpoint',type=Path,required=True);ap.add_argument('--risk-checkpoint',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--threshold',type=float,default=.5);ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 d=torch.device(a.device);net=ASFEFusion().to(d).eval();net.load_state_dict(load_state(a.asfe_checkpoint),strict=True)
 rs=torch.load(a.risk_checkpoint,map_location='cpu',weights_only=True)
 is_sfra=rs.get('architecture')=='SpatialFrequencyRisk'
 risk=(SpatialFrequencyRisk() if is_sfra else Head(rs['input_channels'])).to(d).eval();risk.load_state_dict(rs['state_dict'],strict=True)
 x=torch.from_numpy(load_image(a.ct)).to(d);y=torch.from_numpy(load_image(a.mri)).to(d)
 start=time.perf_counter()
 with torch.inference_mode():
  original=net(x,y);features=net(x,y,return_features=True)
 if not torch.equal(original,features['fused_image']): raise RuntimeError('return_features altered frozen ASFE output')
 data={'image_ct':cv2.resize(x.cpu().numpy()[0,0],(16,16),interpolation=cv2.INTER_AREA)[None], 'image_mri':cv2.resize(y.cpu().numpy()[0,0],(16,16),interpolation=cv2.INTER_AREA)[None], 'fused':pooled(original)}
 for key in ('modality_1','modality_2','spatial','frequency','frequency_modality_1','frequency_modality_2','fused_scales'):
  for i,t in enumerate(features[key]): data[f'{key}_{i}']=pooled(t)
 # Reuse the exact feature layout used to fit this checkpoint.
 class DictNPZ:
  def __init__(self,d): self.d=d
  def __getitem__(self,k): return self.d[k]
 if is_sfra:
  with torch.inference_mode(): rso=risk(features)
  prob=torch.sigmoid(rso['risk_logits_ct'])[0,0].cpu().numpy();probm=torch.sigmoid(rso['risk_logits_mri'])[0,0].cpu().numpy();kind='sfra'
 else:
  kind=rs['kind'];xx=torch.from_numpy(load_x(DictNPZ(data),'CT',kind)[None]).to(d)
  with torch.inference_mode(): prob=torch.sigmoid(risk(xx))[0,0].cpu().numpy()
 elapsed=time.perf_counter()-start
 fused=original.cpu().numpy().squeeze();np.save(a.out/'asfe_fused.npy',fused);np.save(a.out/'risk_ct_16x16.npy',prob)
 mask=prob>=a.threshold;np.save(a.out/'review_ct_16x16.npy',mask)
 cv2.imwrite(str(a.out/'risk_ct_visualization.png'),np.uint8(np.clip(cv2.resize(prob,(256,256),interpolation=cv2.INTER_NEAREST),0,1)*255));cv2.imwrite(str(a.out/'review_ct_visualization.png'),cv2.resize(mask.astype(np.uint8)*255,(256,256),interpolation=cv2.INTER_NEAREST))
 # CT-head and MRI-head are separate training examples from the same Head weights;
 # use modality-specific feature layout for MRI.
 if not is_sfra:
  xm=torch.from_numpy(load_x(DictNPZ(data),'MRI',kind)[None]).to(d)
  with torch.inference_mode(): probm=torch.sigmoid(risk(xm))[0,0].cpu().numpy()
 maskm=probm>=a.threshold;np.save(a.out/'risk_mri_16x16.npy',probm);np.save(a.out/'review_mri_16x16.npy',maskm)
 for m,r,mm in [('mri',probm,maskm)]:
  cv2.imwrite(str(a.out/f'risk_{m}_visualization.png'),np.uint8(np.clip(cv2.resize(r,(256,256),interpolation=cv2.INTER_NEAREST),0,1)*255));cv2.imwrite(str(a.out/f'review_{m}_visualization.png'),cv2.resize(mm.astype(np.uint8)*255,(256,256),interpolation=cv2.INTER_NEAREST))
 lo,hi=fused.min(),fused.max();cv2.imwrite(str(a.out/'asfe_fused.png'),np.uint8(np.clip((fused-lo)/(hi-lo+1e-8),0,1)*255))
 (a.out/'inference.txt').write_text(f'device={d}\nseconds={elapsed:.6f}\nASFE path bitwise_equal=True\ncheckpoint={a.risk_checkpoint.name}; kind={kind}; objective={rs["objective"]}\nCT review area={mask.mean():.6f}\nMRI review area={maskm.mean():.6f}\nthreshold={a.threshold} exploratory_not_calibrated\n')
if __name__=='__main__':main()
