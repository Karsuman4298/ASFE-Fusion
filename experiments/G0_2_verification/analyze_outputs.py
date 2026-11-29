#!/usr/bin/env python3
"""Recompute pixelwise fusion comparisons from an extracted G0 output ZIP.

Example: python experiments/G0_2_verification/analyze_outputs.py \
  --input /path/to/preliminary_observability_output \
  --output experiments/G0_2_verification/recomputed

Foreground is a documented nonzero-intensity heuristic, not an anatomical
segmentation. No patient-level statistics are calculated.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def load(p):
    return np.load(p).astype(np.float32)


def mi(a, b, bins=64):
    j, _, _ = np.histogram2d(np.clip(a.ravel(), 0, 1), np.clip(b.ravel(), 0, 1),
                              bins=bins, range=((0, 1), (0, 1)))
    p = j / max(j.sum(), 1)
    px, py = p.sum(1), p.sum(0)
    expected = px[:, None] * py[None, :]
    nz = p > 0
    return float(np.sum(p[nz] * np.log2(p[nz] / expected[nz])))


def pearson(a, b, mask):
    x, y = a[mask].ravel(), b[mask].ravel()
    if x.size < 2 or x.std() == 0 or y.std() == 0:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def local_std(x, k=9):
    m = cv2.blur(x, (k, k))
    m2 = cv2.blur(x*x, (k, k))
    return np.sqrt(np.maximum(m2-m*m, 1e-8))


def methods(ct, mri):
    avg = (ct+mri)/2
    mx = np.maximum(ct, mri)
    wc, wm = local_std(ct), local_std(mri)
    denom = wc+wm+1e-8
    local = (wc*ct+wm*mri)/denom
    gc = np.hypot(cv2.Sobel(ct,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(ct,cv2.CV_32F,0,1,ksize=3))
    gm = np.hypot(cv2.Sobel(mri,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(mri,cv2.CV_32F,0,1,ksize=3))
    grad = np.where(gc >= gm, ct, mri)
    return {'average':avg,'maximum':mx,'local_contrast_weighted':local,
            'gradient_winner':grad,'identity_CT':ct,'identity_MRI':mri}


def metric_row(pair, trial, method, image, ct, mri, roi, fg, region, sel):
    vals=[]
    for ref in (ct,mri):
        a,b=image[sel],ref[sel]
        vals.append((float(np.mean(a*b)-a.mean()*b.mean())/(float(a.std()*b.std())+1e-12),
                     float(np.mean((a-b)**2)),float(np.mean(np.abs(a-b)))))
    gx=np.gradient(image,axis=1); gy=np.gradient(image,axis=0)
    grad=np.hypot(gx,gy)
    ssim_ct_map=structural_similarity(image,ct,data_range=1.0,full=True)[1]
    ssim_mri_map=structural_similarity(image,mri,data_range=1.0,full=True)[1]
    return {'pair':pair,'trial':trial,'method':method,'region':region,
      'entropy_bits':float(-(lambda p:(p[p>0]*np.log2(p[p>0])).sum())(np.histogram(image[sel],bins=256,range=(0,1))[0]/max(sel.sum(),1))),
      'mi_ct_bits':mi(image[sel],ct[sel]),'mi_mri_bits':mi(image[sel],mri[sel]),
      'fmi_mi_sum_bits':mi(image[sel],ct[sel])+mi(image[sel],mri[sel]),
      'cc_ct':vals[0][0],'cc_mri':vals[1][0],
      'psnr_ct_db':float(10*np.log10(1/(vals[0][1]+1e-12))),'psnr_mri_db':float(10*np.log10(1/(vals[1][1]+1e-12))),
      'ssim_ct':float(ssim_ct_map[sel].mean()),'ssim_mri':float(ssim_mri_map[sel].mean()),
      'mae_ct':vals[0][2],'mae_mri':vals[1][2],
      'gradient_mean':float(grad[sel].mean()),
      'gradient_preservation_max_source':float(np.minimum(grad,np.maximum(np.hypot(*np.gradient(ct,axis=(0,1))),np.hypot(*np.gradient(mri,axis=(0,1)))))[sel].mean())}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.input/'experiment.csv').open() as f: trials=[r for r in csv.DictReader(f) if r['status']=='included']
    rows=[]; residuals=[]
    for r in trials:
        t=r['trial'];base=a.input/'trials'/t
        ct0=load(a.input/'original/CT'/f"{Path(r['pair']).stem}.npy");mri0=load(a.input/'original/MRI'/f"{Path(r['pair']).stem}.npy")
        src=load(base/'source_modified.npy'); mod=r['modality'];ct=src if mod=='CT' else ct0;mri=src if mod=='MRI' else mri0
        asfe=load(base/'fused_modified.npy');roi=load(base/'mask.npy')>=np.exp(-.5)
        # Only a nonzero support proxy is available; it is not a validated anatomy mask.
        fg=(ct0>0.02)|(mri0>0.02)
        mets=methods(ct,mri);mets['ASFE']=asfe
        for name,img in mets.items():
            for region,sel in [('full',np.ones(roi.shape,bool)),('foreground_proxy',fg),('signal_roi',roi)]:
                rows.append(metric_row(r['pair'],t,name,img,ct,mri,roi,fg,region,sel))
        avg=mets['average']; residuals.append((float(r['signal_transfer_ratio']),t,asfe-avg))
    # Also record one unmodified baseline metric row set per selected pair.
    seen=set()
    for r in trials:
        cid=Path(r['pair']).stem
        if cid in seen: continue
        seen.add(cid)
        ct=load(a.input/'original/CT'/f'{cid}.npy');mri=load(a.input/'original/MRI'/f'{cid}.npy')
        base=a.input/'trials'/r['trial'];g=load(base/'mask.npy');roi=g>=np.exp(-.5)
        fg=(ct>.02)|(mri>.02)
        mets=methods(ct,mri);mets['ASFE']=load(a.input/'original/fused_raw'/f'{cid}.npy')
        for name,img in mets.items():
            for region,sel in [('full',np.ones(roi.shape,bool)),('foreground_proxy',fg),('signal_roi',roi)]:
                row=metric_row(r['pair'],'original',name,img,ct,mri,roi,fg,region,sel)
                row['output_condition']='original'
                rows.append(row)
    for row in rows:
        row.setdefault('output_condition','modified')
    with (a.output/'per_output_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    residuals.sort(key=lambda x:x[0]);
    for label,item in [('low_transfer',residuals[0]),('median_transfer',residuals[len(residuals)//2]),('high_transfer',residuals[-1])]:
        np.save(a.output/f'residual_asfe_minus_average_{label}_{item[1]}.npy',item[2])
    print(f'Computed {len(rows)} per-method/per-region metric rows over {len(trials)} included trials.')

if __name__=='__main__':main()
