#!/usr/bin/env python3
"""Render dependency-free SVG pilot figures from recorded CSV outputs."""
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'trace_outputs'/'figures';OUT.mkdir(parents=True,exist_ok=True)
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def svg_line(title,series,xlabel,ylabel,path):
 w,h=860,510;L,R,T,B=80,25,55,75;innerw=w-L-R;innerh=h-T-B
 vals=[v for pts in series.values() for _,v in pts if v is not None];lo=min(vals or [0]);hi=max(vals or [1]);hi=hi if hi>lo else lo+1
 colors=['#185abc','#b3261e','#137333','#9334e6','#e37400','#007c91'];parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">','<rect width="100%" height="100%" fill="white"/>',f'<text x="{w/2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="18">{title}</text>']
 for tick in range(5):
  yy=T+innerh*tick/4;v=hi-(hi-lo)*tick/4;parts += [f'<line x1="{L}" y1="{yy}" x2="{w-R}" y2="{yy}" stroke="#ddd"/>',f'<text x="{L-8}" y="{yy+4}" text-anchor="end" font-family="sans-serif" font-size="11">{v:.3g}</text>']
 parts += [f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T+innerh}" stroke="#333"/>',f'<line x1="{L}" y1="{T+innerh}" x2="{w-R}" y2="{T+innerh}" stroke="#333"/>',f'<text x="{w/2}" y="{h-18}" text-anchor="middle" font-family="sans-serif" font-size="13">{xlabel}</text>',f'<text transform="translate(18 {h/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">{ylabel}</text>']
 xmin=min((x for pts in series.values() for x,_ in pts),default=0);xmax=max((x for pts in series.values() for x,_ in pts),default=1);xmax=xmax if xmax>xmin else xmin+1
 for j,(label,pts) in enumerate(series.items()):
  xy=[(L+(x-xmin)/(xmax-xmin)*innerw,T+(hi-v)/(hi-lo)*innerh) for x,v in pts if v is not None];color=colors[j%len(colors)]
  if xy:parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="'+ ' '.join(f'{x:.1f},{y:.1f}' for x,y in xy)+'"/>')
  lx=L+10+(j%3)*260;ly= T+innerh+35+(j//3)*18;parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+20}" y2="{ly-4}" stroke="{color}" stroke-width="3"/><text x="{lx+26}" y="{ly}" font-family="sans-serif" font-size="11">{label}</text>')
 parts.append('</svg>');Path(path).write_text('\n'.join(parts))
for name,p in [('feature_ablation',ROOT/'trace_outputs/train/training_history.csv'),('sfra_loss',ROOT/'trace_outputs/train_sfra/training_history.csv')]:
 rr=rows(p);series={}
 for r in rr:
  label=f"{r.get('kind','SFRA')}-{r['objective']}";series.setdefault(label,[]).append((int(r['epoch']),float(r['validation_bce'])))
 svg_line(name.replace('_',' ').title(),series,'Epoch','Validation BCE',OUT/f'{name}_curves.svg')
rr=rows(ROOT/'trace_outputs/evaluation/validation_risk_review.csv');series={}
for method in sorted(set(r['method'] for r in rr)):
 vals=[]
 for f in sorted(set(float(r['review_fraction_of_valid']) for r in rr)):
  group=[float(r['failure_recall']) for r in rr if r['method']==method and float(r['review_fraction_of_valid'])==f];vals.append((f,sum(group)/len(group)))
 series[method]=vals
svg_line('Exploratory validation risk-review curves (single-class targets)',series,'Fraction of valid regions reviewed','Failure recall',OUT/'risk_review.svg')
labels=['CT + MRI inputs','Frozen ASFE','Measured scales','SFRA','CT/MRI ERPH','Review maps'];subs=['','encoder / CASF / AFF / SFEF','16×16 regional pool','scale projection + spatial/frequency discrepancy','regional risk maps','experimental threshold'];parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="390" viewBox="0 0 1200 390"><rect width="100%" height="100%" fill="white"/><text x="600" y="35" text-anchor="middle" font-family="sans-serif" font-size="20">TRACE engineering architecture</text>']
for i,(a,b) in enumerate(zip(labels,subs)):
 x=20+i*198;parts.append(f'<rect x="{x}" y="110" width="165" height="85" rx="12" fill="#e8f0fa" stroke="#345"/><text x="{x+82}" y="145" text-anchor="middle" font-family="sans-serif" font-weight="bold" font-size="14">{a}</text><text x="{x+82}" y="170" text-anchor="middle" font-family="sans-serif" font-size="11">{b}</text>')
 if i<5:parts.append(f'<path d="M{x+165} 152 H{x+192}" stroke="#345" stroke-width="2" marker-end="url(#arrow)"/>')
parts.append('<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#345"/></marker></defs><text x="600" y="270" text-anchor="middle" font-family="sans-serif" font-size="14">Target: source identity observer detects and ASFE observer misses; untested regions remain masked.</text></svg>');(OUT/'trace_architecture.svg').write_text('\n'.join(parts))
print('SVG figures written:',OUT)
