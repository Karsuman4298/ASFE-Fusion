#!/usr/bin/env python3
"""Create a no-inference inventory; filename prefixes are never promoted to IDs."""
import argparse, csv, hashlib
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',type=Path,default=Path('HMIFDatasets/CT-MRI'));ap.add_argument('--out',type=Path,default=Path('experiments/G0_2_verification/case_manifest.csv'));a=ap.parse_args()
    rows=[]
    for split in ('train','test'):
        croot=a.dataset/split/'CT';mroot=a.dataset/split/'MRI'
        cs={p.name:p for p in croot.glob('*.png')};ms={p.name:p for p in mroot.glob('*.png')}
        for name in sorted(set(cs)|set(ms)):
            cp,mp=cs.get(name),ms.get(name); stem=Path(name).stem
            rows.append({'pair_basename':name,'split':split,'ct_path':str(cp) if cp else '',
                'mri_path':str(mp) if mp else '', 'ct_sha256':sha(cp) if cp else '',
                'mri_sha256':sha(mp) if mp else '', 'numeric_stem':stem,
                'two_digit_prefix_candidate_only':stem[:2] if len(stem)>=2 else '',
                'verified_case_id':'','verified_slice_id':'','provenance_claim':'AANLIB per packaged dataset README; individual series mapping unavailable',
                'case_verification_status':'unverified_no_authoritative_filename_mapping',
                'pair_status':'exact_basename_pair' if cp and mp else 'unpaired'} )
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    tr={r['pair_basename'] for r in rows if r['split']=='train' and r['pair_status']=='exact_basename_pair'}
    te={r['pair_basename'] for r in rows if r['split']=='test' and r['pair_status']=='exact_basename_pair'}
    print(f"rows={len(rows)} train_pairs={len(tr)} test_pairs={len(te)} exact_basename_overlap={len(tr&te)}")
    print('candidate prefix intersection:',sorted({x[:2] for x in tr}&{x[:2] for x in te}))
if __name__=='__main__': main()
