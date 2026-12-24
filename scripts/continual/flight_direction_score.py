"""CL797. Check every use of the lateral estimate against the original receipts."""
from hashlib import sha256
import json
from math import degrees, isclose, sqrt
from time import process_time
from unittest.mock import patch
from . import flight_direction as study, early_revision_score as old

base,sim,audit=study.base,study.sim,old.audit


def aim(v):
    return max(-4,min(4,-degrees(v)/(2*sqrt(2*old.optical.G*.16))))


def validate(r):
    vz=None
    used=[]
    for t in r['trace']:
        for p in t['obs']['samples']:
            if p:
                vz=p['vz']
        a=t['readout']
        if not a:
            continue
        e=t['effect']
        shaft=t['obs']['shaft']
        stale=bool(e['n']==1 and e['cue'] and shaft and vz is not None and vz<0)
        original=aim(shaft['vy']) if shaft else a['pitch']
        if r['role']!='plain':
            assert a['stale']==stale and isclose(a['original'],original,abs_tol=1e-10)
        if stale:
            used.append(t['i']/30)
        target=original if not stale or r['role']=='plain' else 0 if r['role']=='zero' else aim(e['cue']['y'])
        assert isclose(a['aim'],target,abs_tol=1e-10)
    return used


def load():
    groups={k:[] for k in study.ROLES}
    waits={k:[] for k in groups}
    hashes={}
    baseline=json.loads((base.ROOT/'results.json').read_text())['hashes']
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(study.SCRIPT) as engine, \
            sim.play.engine(base.SCRIPT) as original:
        for group in range(4):
            for role in groups:
                path=study.path(role,group)
                hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
                rows=sim.play.read(path)
                if role=='plain':
                    assert hashes[str(path)]==baseline[str(path)]
                    original_rows=rows
                for r,b,(key,level,j) in zip(rows,original_rows,base.cases(group),strict=True):
                    assert all(r[k]==v for k,v in key.items()) and r['role']==role
                    assert (r['level'],r['offer'])==(level,j)
                    with patch.object(sim.play.desk,'World',base.law(level)):
                        audit.verify(r,base.exchange(original,None) if role=='plain' else engine)
                    used=validate(r)
                    if level is None:
                        waits[role].append(dict(seed=r['seed'],allowed=any(t['started'] for t in r['trace']),
                                           wrote=any(any(t['issued']) for t in r['trace'])))
                    else:
                        m=audit.metrics(r,b)
                        if m['difference']['write'] is not None:
                            assert used and m['difference']['write']>=used[0]
                        groups[role].append(dict(m,group=group,used=len(used),
                            same_second=r['contacts'][1]['time']==b['contacts'][1]['time'] and
                                r['contacts'][1]['outgoing']==b['contacts'][1]['outgoing']))
    return groups,waits,hashes


def summarize(g):
    s=audit.summarize(g)
    leads=[v for r in g if (v:=r['difference'].get('motion_lead_ms')) is not None]
    return dict(s,used=sum(r['used'] for r in g),eligible=sum(r['used']>0 for r in g),
                same_second=sum(r['same_second'] for r in g),moved=sum(x>0 for x in leads),
                lead=old.med(leads))


def grade(groups,waits):
    scores={k:summarize(g) for k,g in groups.items()}
    effects={}
    for k,ref in [('impulse','plain'),('zero','plain'),('impulse','zero')]:
        d=audit.paired.contrast(groups[k],groups[ref])
        d['streams']=[sum(r['triple'] for r,p in zip(d['records'],groups[k],strict=True)
                          if p['group']==j) for j in range(4)]
        a,b=scores[k],scores[ref]
        d['passed']=d['triple']>max(d['streams']) and (d['triple']>=2 if ref=='zero' else
            d['triple']>=3 and d['net']>=0 and audit.movement(a,b)
            and a['median_post_stop_deg']<=1.1*b['median_post_stop_deg']
            and not any(r['allowed'] or r['wrote'] for r in waits[k]))
        effects[k+'_'+ref]=d
    return dict(scores=scores,effects=effects,advance=effects['impulse_plain']['passed']
                and effects['impulse_zero']['passed'])


if __name__=='__main__':
    start=process_time()
    groups,waits,hashes=load()
    d=dict(grade(groups,waits),groups=groups,waits=waits,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for k,s in d['scores'].items():
        print(k,s['pair'],s['triple'],s['all_active'],s['used'],s['same_second'],s['moved'])
    print('Advance',d['advance'],'CPU',process_time()-start)
