#!/usr/bin/env python3
"""Cache actual frozen ASFE features spatially pooled to the 16x16 target grid."""
import argparse
from pathlib import Path
import sys
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from network import ASFEFusion

def load_state(path):
 s=torch.load(path,map_location='cpu',weights_only=True)
 if isinstance(s,dict):
  for k in ('state_dict','model_state_dict','model'):
   if isinstance(s.get(k),dict):s=s[k];break
 if s and all(str(k).startswith('module.') for k in s):s={k[7:]:v for k,v in s.items()}
 return s

def pool(t,size=16):return torch.nn.functional.adaptive_avg_pool2d(t.float(),(size,size)).squeeze(0).cpu().numpy()
def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--g0',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('trace_outputs/features'));p.add_argument('--device',default='cpu');a=p.parse_args()
 dev=torch.device(a.device);net=ASFEFusion().to(dev).eval();net.load_state_dict(load_state(a.checkpoint),strict=True);a.out.mkdir(parents=True,exist_ok=True)
 for path in sorted((a.g0/'original/CT').glob('*.npy')):
  cid=path.stem;ct=np.load(path).astype(np.float32);mr=np.load(a.g0/'original/MRI'/path.name).astype(np.float32)
  x=torch.from_numpy(ct[None,None]).to(dev);y=torch.from_numpy(mr[None,None]).to(dev)
  with torch.inference_mode(): f=net(x,y,return_features=True)
  result={'image_ct':cv2.resize(ct,(16,16),interpolation=cv2.INTER_AREA)[None],
          'image_mri':cv2.resize(mr,(16,16),interpolation=cv2.INTER_AREA)[None],
          'fused':pool(f['fused_image'])}
  for key in ('modality_1','modality_2','spatial','frequency','frequency_modality_1','frequency_modality_2','fused_scales'):
   vals=f[key]
   for i,v in enumerate(vals):result[f'{key}_{i}']=pool(v)
  np.savez_compressed(a.out/f'{cid}.npz',**result)
  print(cid, 'encoder', [tuple(t.shape) for t in f['modality_1']], 'cached',len(result))
if __name__=='__main__':main()
