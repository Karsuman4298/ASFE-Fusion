#!/usr/bin/env python3
"""Run unchanged ASFE plus experimental risk maps and review masks on one pair."""
import argparse,sys,time
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from network import ASFEFusion
from trace.risk_model import SpatialFrequencyRisk

def load_image(p):return cv2.imread(str(p),0).astype(np.float32)[None,None]/255.
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--ct',type=Path,required=True);ap.add_argument('--mri',type=Path,required=True);ap.add_argument('--asfe-checkpoint',type=Path,required=True);ap.add_argument('--risk-checkpoint',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--threshold',type=float,default=.5);ap.add_argument('--device',default='cpu');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 d=torch.device(a.device);net=ASFEFusion().to(d).eval();s=torch.load(a.asfe_checkpoint,map_location='cpu',weights_only=True);net.load_state_dict(s,strict=True)
 risk=SpatialFrequencyRisk().to(d).eval();rs=torch.load(a.risk_checkpoint,map_location='cpu',weights_only=True);risk.load_state_dict(rs['state_dict'],strict=True)
 x=torch.from_numpy(load_image(a.ct)).to(d);y=torch.from_numpy(load_image(a.mri)).to(d)
 start=time.perf_counter()
 with torch.inference_mode():
  original=net(x,y);features=net(x,y,return_features=True);out=risk(features)
 elapsed=time.perf_counter()-start
 if not torch.equal(original,features['fused_image']):raise RuntimeError('Risk feature path changed original ASFE output')
 arrays={'asfe_fused':original.cpu().numpy().squeeze(),'risk_ct_16x16':out['risk_ct'].cpu().numpy().squeeze(),'risk_mri_16x16':out['risk_mri'].cpu().numpy().squeeze()}
 for k,v in arrays.items():np.save(a.out/f'{k}.npy',v)
 for m in ('ct','mri'):
  r=arrays[f'risk_{m}_16x16'];mask=r>=a.threshold;np.save(a.out/f'review_{m}_16x16.npy',mask)
  up=cv2.resize(r,(256,256),interpolation=cv2.INTER_NEAREST);cv2.imwrite(str(a.out/f'risk_{m}_visualization.png'),np.uint8(np.clip(up,0,1)*255));cv2.imwrite(str(a.out/f'review_{m}_visualization.png'),mask.repeat(16,0).repeat(16,1).astype(np.uint8)*255)
 y0=arrays['asfe_fused'];lo,hi=y0.min(),y0.max();vis=np.uint8(np.clip((y0-lo)/(hi-lo+1e-8),0,1)*255);cv2.imwrite(str(a.out/'asfe_fused.png'),vis)
 (a.out/'inference.txt').write_text(f'device={d}\nseconds={elapsed:.6f}\nASFE path bitwise_equal=True\nCT review area={float((arrays["risk_ct_16x16"]>=a.threshold).mean()):.6f}\nMRI review area={float((arrays["risk_mri_16x16"]>=a.threshold).mean()):.6f}\nthreshold={a.threshold} exploratory_not_calibrated\n')
if __name__=='__main__':main()
