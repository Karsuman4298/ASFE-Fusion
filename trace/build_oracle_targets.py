#!/usr/bin/env python3
"""Build sparse 16x16 exploratory targets from G0.2 individual-image scores."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--g0',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('trace_outputs/oracle'));p.add_argument('--fpr',type=float,default=.05);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 exp={r['trial']:r for r in csv.DictReader(open(a.g0/'experiment.csv')) if r['status']=='included'}
 scores=list(csv.DictReader(open('experiments/G0_2_verification/recomputed/matched_filter_scores.csv')))
 scoremap={(r['trial'],r['method'],r['condition']):float(r['score']) for r in scores}
 thresholds={}
 for mod,source in [('CT','identity_CT'),('MRI','identity_MRI')]:
  for method in (source,'ASFE'):
   absent=[r['score'] for r in scores if r['modality']==mod and r['method']==method and r['condition']=='absent']
   thresholds[(mod,method)]=float(np.quantile(absent,1-a.fpr,method='higher'))
 grouped={}
 for t,r in exp.items():
  mod=r['modality'];src='identity_'+mod
  ps=scoremap[(t,src,'present')];pf=scoremap[(t,'ASFE','present')]
  eligible=ps>=thresholds[(mod,src)];fail=bool(eligible and pf<thresholds[(mod,'ASFE')])
  mask=np.load(a.g0/'trials'/t/'mask.npy');roi=mask>=np.exp(-.5);grid=16;h,w=mask.shape;tested=np.zeros((grid,grid),np.float32)
  for gy in range(grid):
   for gx in range(grid): tested[gy,gx]=roi[gy*h//grid:(gy+1)*h//grid,gx*w//grid:(gx+1)*w//grid].any()
  key=(Path(r['pair']).stem,mod)
  if key not in grouped:grouped[key]=[np.zeros_like(tested),np.zeros_like(tested),np.zeros_like(tested)]
  n,k,v=grouped[key]
  if eligible:n+=tested;k+=tested*fail;v=np.maximum(v,tested)
  grouped[key]=[n,k,v]
  r.update(source_score=ps,fused_score=pf,source_threshold=thresholds[(mod,src)],fused_threshold=thresholds[(mod,'ASFE')],source_detected=eligible,evidence_failure=fail)
 with open(a.out/'trial_oracle.csv','w',newline='') as f:
  fields=list(next(iter(exp.values())).keys());w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(exp.values())
 summary=[]
 for (cid,mod),(n,k,v) in grouped.items():
  target=np.divide(k,n,out=np.zeros_like(k),where=n>0)
  np.savez_compressed(a.out/f'{cid}_{mod}_target.npz',target=target,eligible_count=n,failure_count=k,valid_mask=v.astype(bool))
  es=[x for x in exp.values() if Path(x['pair']).stem==cid and x['modality']==mod]
  summary.append({'pair':cid,'modality':mod,'eligible_trials':sum(bool(x['source_detected']) for x in es),'failure_trials':sum(bool(x['evidence_failure']) for x in es),'valid_grid_cells':int(v.sum()),'positive_cells':int(((target>0)&v.astype(bool)).sum())})
 with open(a.out/'case_target_summary.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
 (a.out/'config.json').write_text(json.dumps({'target':'source-detected at source absent-score FPR threshold, ASFE missed at ASFE absent-score FPR threshold','fpr':a.fpr,'grid':[16,16],'thresholds_fit_on':'same pilot; exploratory','unobserved':'valid_mask=false, excluded from loss','case_identifiers':'unverified'},indent=2)+'\n')
 print('pair-modality groups',len(grouped),'eligible trials',sum(x['eligible_trials'] for x in summary),'failures',sum(x['failure_trials'] for x in summary),'valid cells',sum(x['valid_grid_cells'] for x in summary))
if __name__=='__main__':main()
