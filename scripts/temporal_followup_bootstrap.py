"""Paired bootstrap (B=1000, seed 0) of corpus ChrF++ differences: reported Temporal P2S cells vs the unoptimized prompt/seed scored by temporal_unoptimized_followup.py. Usage: .venv/bin/python scripts/temporal_followup_bootstrap.py"""
import json, random, sacrebleu
from pathlib import Path
R=Path('runs/temporal-unoptimized-followup'); S=Path('runs/automl-full-prompt2model-minlength-correction/cells/p2s/temporal')
S0=Path('runs/automl-full-prompt2model/cells/p2s/temporal')
def load(p): return json.loads(p.read_text())
base={k:load(R/k/'predictions.json') for k in ('prompt','seed')}
p2s={}
for s in ('s0-n1000','s1-n1000','s2-n1000'):
    p=(S/s/'predictions.json') if (S/s/'predictions.json').exists() else (S0/s/'predictions.json')
    p2s[s]=load(p)
gold=[r['reference'] for r in base['prompt']]
assert all([r['id'] for r in v]==[r['id'] for r in base['prompt']] for v in p2s.values())
chrf=sacrebleu.CHRF(word_order=2)
def c(preds, idx): return chrf.corpus_score([preds[i] for i in idx],[[gold[i] for i in idx]]).score
rng=random.Random(0); n=len(gold); B=1000
idxs=[[rng.randrange(n) for _ in range(n)] for _ in range(B)]
out={}
for s,v in p2s.items():
    pv=[r['prediction'] for r in v]
    em=sum(a.strip()==g.strip() for a,g in zip(pv,gold))/n
    for b in ('prompt','seed'):
        bv=[r['prediction'] for r in base[b]]
        d=sorted(c(pv,ix)-c(bv,ix) for ix in idxs)
        out[f'{s} vs {b}']={'diff':round(c(pv,range(n))-c(bv,range(n)),2),'ci95':[round(d[24],2),round(d[974],2)]}
    out[s+' em']=em
print(json.dumps(out,indent=1))
(R/'paired_bootstrap.json').write_text(json.dumps({'B':B,'seed':0,'metric':'corpus ChrF++ difference','results':out},indent=1))
