"""Check whether the first reliable inbound camera estimate can warn still earlier."""
from collections import Counter
import numpy as np
from . import tt302_original_stereo_replay as eyes, tt322_early_risk as risk
from .tt4_transfer_trial import _read, _write, _hash

def cues(tape):
    armed=True; prev=None; out=0
    for snap in tape['stereo_exposures']:
        t=snap['tick']; _,x,b,when=tape['public_estimate'][t]
        if x is None or snap['point'] is None or when is None or abs(when-t/60)>.002 or snap['reprojection_px']>1.8:
            prev=None;continue
        if x[4]>.8:
            out+=1
            if out>=2: armed=True
        else: out=0
        if not armed or not (-.35<x[1]<.65 and x[4]<-1.05):
            prev=None;continue
        h=np.array(x)
        if prev is not None and t-prev[0]==2 and np.linalg.norm(h[:3]-prev[1][:3]-prev[1][3:]*2/60)<.10:
            q=np.array(tape['encoder_blade'][t]); last=np.array(tape['encoder_blade'][t-2])
            yield t,np.r_[h,abs(h[0]),h[:3]-q[-3:],q[1:6],(q[1:6]-last[1:6])*30,(q[-3:]-last[-3:])*30]
            armed=False
        prev=t,h

def collect():
    train=[];raw={};missing=Counter();spurious=[]
    for file in sorted(eyes.ROOT.glob('tt*-live-*.json.gz')):
        data=_read(file); src=data['source']; key=src['source']; doc=raw.setdefault(key,None)
        if doc is None: raw[key]=doc=_read(eyes.SOURCES[key])
        row=doc['rows'][src['i']]; tags=list(cues(data));used=set(); offers=row['placements']['delivered']
        for i,o in enumerate(offers):
            t0=o['far_contact']['time'];contact=o['near_contact']
            end=contact['time'] if contact else offers[i+1]['far_contact']['time'] if i+1<len(offers) else row['events'][-1]['time']
            seen=[(t,h) for t,h in tags if t0<=t/60<end]
            kind='paid' if o['near_landed'] else 'touched_fault' if contact else 'untouched'
            if not seen: missing[kind]+=1;continue
            t,h=seen[0];used.add(t)
            first=next((q['tick'] for q in row['searches'] if t0<=q['tick']/60<end),None)
            train.append(dict(release=src['id'],leg=o['leg'],x=h,miss=int(not o['near_landed']),kind=kind,s_to_contact=(end-t/60) if contact else None,first=first,t=t))
        spurious.extend((src['id'],t) for t,h in tags if t not in used)
    return train,missing,spurious

def run():
    rows, missing, spurious = collect()
    ids = {r["release"] for r in rows}
    models = {i:risk.fit([r for r in rows if r["release"] != i]) for i in ids}
    scores = [risk.predict(models[r["release"]],r) for r in rows]
    cutoff = float(np.quantile([v for r,v in zip(rows,scores,strict=True) if r["miss"]],
                               1-risk.HISTORICAL_RECALL,method="lower"))
    decision = risk.summary(rows,scores,cutoff)
    leads = [(r["first"] - r["t"])/60 for r in rows if r["first"] is not None]
    d = dict(inputs={str(p):_hash(p) for p in sorted(eyes.ROOT.glob("tt*-live-*.json.gz"))},
             ids=sorted(ids), no_cue=missing, unmatched_cues=spurious, cutoff=cutoff,
             scored=decision, before_first_search_s_quantile_10_50_90=np.quantile(leads,[.1,.5,.9]).tolist())
    _write(risk.ROOT/"early-camera.json",d)


if __name__ == "__main__":
    run()
