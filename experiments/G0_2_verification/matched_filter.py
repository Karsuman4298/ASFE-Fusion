#!/usr/bin/env python3
"""Known-location matched-filter observer over individual G0 images.

No counterfactual difference maps are used as observer inputs. Thresholds are
estimated descriptively on pooled repeated trials; without verified cases the
results are exploratory and not independent-sample estimates.
"""
import argparse, csv
from pathlib import Path
import cv2
import numpy as np
from analyze_outputs import methods


def score(im, g, polarity):
    # Fixed linear matched filter after fixed Gaussian high-pass background removal.
    # It receives one image and the predeclared signal template/location only.
    support=g>0
    tmpl=g.copy()
    tmpl[support]-=tmpl[support].mean()
    hp=im-cv2.GaussianBlur(im,(0,0),sigmaX=4.0)
    return float(polarity*np.sum(hp*tmpl)/(np.linalg.norm(tmpl)+1e-12))


def auc(pos,neg):
    return float(np.mean([(x>y)+.5*(x==y) for x in pos for y in neg]))


def operating(pos,neg,fpr):
    threshold=float(np.quantile(neg,1-fpr,method='higher'))
    return threshold,float(np.mean(np.asarray(pos)>=threshold))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    trials=[r for r in csv.DictReader(open(a.input/'experiment.csv')) if r['status']=='included']
    scores=[]
    for r in trials:
        t=r['trial']; cid=Path(r['pair']).stem; base=a.input/'trials'/t
        ct0=np.load(a.input/'original/CT'/f'{cid}.npy').astype(np.float32)
        mr0=np.load(a.input/'original/MRI'/f'{cid}.npy').astype(np.float32)
        src=np.load(base/'source_modified.npy').astype(np.float32)
        ct=src if r['modality']=='CT' else ct0; mr=src if r['modality']=='MRI' else mr0
        ct_abs=ct0; mr_abs=mr0
        g=np.load(base/'mask.npy').astype(np.float32)
        pol=1 if r['sign']=='bright' else -1
        present_methods=methods(ct,mr)
        absent_methods=methods(ct_abs,mr_abs)
        present_methods['ASFE']=np.load(base/'fused_modified.npy').astype(np.float32)
        absent_methods['ASFE']=np.load(base/'fused_original.npy').astype(np.float32)
        # The two identity methods are source images and are not changed by a signal
        # in the opposite source modality. For a present identity control, use the
        # modified source image when it is that identity's modality.
        present_methods['identity_CT']=ct
        present_methods['identity_MRI']=mr
        for method in present_methods:
            scores.append({'pair':r['pair'],'trial':t,'modality':r['modality'],'sign':r['sign'],
                'sigma_px':r['sigma_px'],'amplitude':r['peak_amplitude_0to1'],'method':method,
                'condition':'present','score':score(present_methods[method],g,pol)})
            scores.append({'pair':r['pair'],'trial':t,'modality':r['modality'],'sign':r['sign'],
                'sigma_px':r['sigma_px'],'amplitude':r['peak_amplitude_0to1'],'method':method,
                'condition':'absent','score':score(absent_methods[method],g,pol)})
    with (a.output/'matched_filter_scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=scores[0].keys());w.writeheader();w.writerows(scores)
    summaries=[]
    for modality in ('CT','MRI'):
      for method in ('identity_CT','identity_MRI','ASFE','average','maximum','local_contrast_weighted','gradient_winner'):
        subset=[x for x in scores if x['modality']==modality and x['method']==method]
        pos=np.array([float(x['score']) for x in subset if x['condition']=='present']); neg=np.array([float(x['score']) for x in subset if x['condition']=='absent'])
        if not len(pos): continue
        dp=float((pos.mean()-neg.mean())/np.sqrt(.5*(pos.var()+neg.var())+1e-12))
        row={'modality':modality,'method':method,'n_present':len(pos),'n_absent':len(neg),'auc':auc(pos,neg),'detectability_dprime':dp}
        for fpr in (.01,.05,.10):
            th,se=operating(pos,neg,fpr);row[f'threshold_fpr_{fpr:.2f}']=th;row[f'sensitivity_fpr_{fpr:.2f}']=se
        summaries.append(row)
    with (a.output/'matched_filter_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summaries[0].keys());w.writeheader();w.writerows(summaries)
    print(f'Wrote {len(scores)} individual-image scores and {len(summaries)} modality/method summaries.')

if __name__=='__main__':main()
