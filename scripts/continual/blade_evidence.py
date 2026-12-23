"""CL742. Single-stream visual evidence and paired visibility on saved releases."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import first_repeat, joint_moments, action_memory, exposure_play as play

ROOT=Path('artifacts/cl742_blade_evidence')
LEVER=np.deg2rad([-.282784,-.309566,-.237982])*1000
STEP=360/4096
DEADLINES=(100,67,33,0)


def observe(reads,detections,age):
    """No exposure truth unless age is explicitly passed as an oracle comparison."""
    t,q=[],[]
    movement=None
    held=[]
    marks=[]
    flags={k:None for k in ('nominal','interval','known')}
    counts=dict.fromkeys(flags,0)
    index=0
    for read in reads:
        now=read['time']
        t.append(now)
        q.append(read['q']@LEVER)
        if movement is None and read['q'].any():
            movement=now
        while index<len(detections) and detections[index]['read']<=now:
            det=detections[index]
            index+=1
            stamp=det['stamp']
            assert stamp<=now and (index==1 or stamp>detections[index-2]['stamp'])
            face=det['face']
            if face is None:
                counts=dict.fromkeys(counts,0)
                continue
            if len(held)<5:
                if movement is None:
                    held.append(face)
                continue
            _,center,radius=np.median(held,axis=0)
            height=(center-face[1])*76/radius
            marks.append((now,stamp,height))
            if movement is None:
                continue
            for k,(lo,hi) in dict(nominal=(.04,.04),interval=(.03,.06),known=(age,age)).items():
                a,b=stamp-hi,stamp-lo
                z=[*np.interp([a,b],t,q),*(x for s,x in zip(t,q) if a<s<b)]
                counts[k]=counts[k]+1 if (height>max(z)+1 or height<min(z)-1) else 0
                if counts[k]>=2 and flags[k] is None:
                    flags[k]=now
    return dict(movement=movement,flags=flags,marks=marks)


def public(row):
    def read(r):
        q=np.floor(np.array(r['measured'][1:4])/STEP+.5)*STEP
        return dict(time=r['i']/30,q=q)
    return [read(r) for r in row['trace']],[dict(read=d['gate']['read'],stamp=d['gate']['stamp'],
                                                 face=d['face']) for d in row['detections']]


def pair(arm,f):
    assert not arm['flex'] and f['flex']
    assert all(arm[k]==f[k] for k in ('mode','role','sign','swap','seed'))
    a,b=[observe(*public(row),.060 if row['mode']=='slow' else .040) for row in (arm,f)]
    hit=[r['contacts'][1] for r in (arm,f)]
    first,last=sorted(h['time'] for h in hit)
    different=next((x['i']/30 for x,y in zip(arm['trace'],f['trace'],strict=True)
                    if x['issued']!=y['issued'] or x['measured']!=y['measured']),None)
    left={(now,stamp):h for now,stamp,h in a['marks']}
    gaps=[(now,abs(z-left[now,stamp])) for now,stamp,z in b['marks'] if (now,stamp) in left]
    def aligned(t):
        return different is None or t<different
    def seen(s,t):
        return s is not None and s<=t
    def check(ms):
        cut=first-ms/1000
        recent=[v for t,v in gaps if t<=cut]
        return dict(shared=aligned(cut),coverage=bool(recent),
                    moved=[seen(p['movement'],cut) for p in (a,b)],
                    gap=max(recent,default=None) if aligned(cut) else None,
                    flags={k:[seen(p['flags'][k],cut) for p in (a,b)] for k in a['flags']})
    return dict(seed=f['seed'],role=f['role'],mode=f['mode'],sign=f['sign'],
                active=[any(t['started'] for t in r['trace']) for r in (arm,f)],
                exact=aligned(last),gap_speed=1000*(hit[1]['speed']-hit[0]['speed']),
                first_mm=next((1000*(first-t) for t,x in gaps if aligned(t) and x>1),None),
                movement=[p['movement'] for p in (a,b)],flags=[p['flags'] for p in (a,b)],
                deadlines={str(ms):check(ms) for ms in DEADLINES})


def load():
    groups={}
    hashes={}
    for source,roles in [(first_repeat,['early']),(joint_moments,joint_moments.ROLES),
                         (action_memory,action_memory.ROLES)]:
        expected=json.loads((source.ROOT/'results.json').read_text())['hashes']
        for i in range(4):
            p=source.ROOT/f'part-{i}.json.gz'
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            assert hashes[str(p)]==expected[str(p)]
            rows=play.read(p)
            rigid={(r['seed'],r['sign'],r['role']):r for r in rows if not r['flex']}
            for r in rows:
                if r['role'] in roles and r['flex']:
                    group=source.ROOT.name[:5]+'_'+r['role']
                    a=rigid[r['seed'],r['sign'],r['role']]
                    groups.setdefault(group,[]).append(pair(a,r))
    assert sum(map(len,groups.values()))==80
    return groups,hashes


def summary(rows):
    exact=[r for r in rows if r['exact']]
    def median(a):
        return float(np.median(a)) if a else None
    def count(ms):
        reads=[r['deadlines'][str(ms)] for r in rows]
        gaps=[x['gap'] for x in reads if x['gap'] is not None]
        return dict(aligned=sum(x['shared'] for x in reads),coverage=sum(x['coverage'] for x in reads),
                    median_max=median(gaps),over_mm=int(sum(g>1 for g in gaps)),
                    moved=np.sum([x['moved'] for x in reads],axis=0).tolist(),
                    flags={k:np.sum([x['flags'][k] for x in reads],axis=0).tolist()
                           for k in ('nominal','interval','known')})
    first=[r['first_mm'] for r in rows if r['first_mm'] is not None]
    return dict(n=len(rows),miss=sum(not all(r['active']) for r in rows),exact=len(exact),
                abs_gap=median([abs(r['gap_speed']) for r in exact]),first_mm=median(first),
                separated=len(first),deadlines={str(ms):count(ms) for ms in DEADLINES})


def main():
    start=process_time()
    groups,hashes=load()
    rows=sum(groups.values(),[])
    scores={k:summary(g) for k,g in groups.items()}
    scores['all']=summary(rows)
    for key in ('mode','seed'):
        for name in sorted({r[key] for r in rows}):
            scores[str(name)]=summary([r for r in rows if r[key]==name])
    def qualifies(k):
        fp,tp=scores['all']['deadlines']['100']['flags'][k]
        windows=[scores[mode]['deadlines']['100']['flags'][k] for mode in ('slow','roll')]
        return fp<=.05*len(rows) and tp>=.70*len(rows) and all(y>x for x,y in windows)
    passed=any(qualifies(k) for k in ('nominal','interval'))
    for k in ('all','roll','slow','cl739_online'):
        print(k,scores[k])
    (ROOT/'results.json').write_text(json.dumps(dict(passed=passed,scores=scores,groups=groups,
                                                     hashes=hashes),allow_nan=False,indent=2)+'\n')
    print('CPU',process_time()-start)


if __name__=='__main__':
    main()
