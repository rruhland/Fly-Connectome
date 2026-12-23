"""CL736. Replication under whole-arm feedback, grouped by independent release."""
from hashlib import sha256
import json
from unittest.mock import patch

from . import first_repeat as study,first_flight_score as opening,exposure_score as base
from .rising_pair_score import change


def trial(row,ref):
    d=change(ref,row)
    cue=None
    for j,t in enumerate(row['trace']):
        if t['opening']:
            if cue is None:
                assert t['started'] and t['effect']['n']==0
                cue=t['opening']
                assert cue['at']==j/30 and cue['index']+1<=j
            assert cue==t['opening']
        if t['started'] and row['role']=='locked':
            assert t['lag']==[2,2,2]
    if row['role']=='early' and d['write'] is not None:
        assert cue and d['write']+.5+1e-8>=cue['at']
    s=base.evaluate(row)
    shaft=[1000*h['outgoing'][1] for h in row['contacts']]
    return dict(s,difference=d,opened=cue is not None,swap=row['swap'],sign=row['sign'],
                opening_lead_ms=1000*(row['contacts'][1]['time']+.5-cue['at'])
                if cue and len(row['contacts'])>1 else None,changed_early=s['contacts'][:2]!=opening.base_contacts(ref),
                bias_deg=[],shaft=shaft,impulse=[b-a for a,b in zip(shaft,shaft[1:])])


def load():
    groups={k:[] for k in study.ROLES}
    hashes={}
    with patch.object(study.play,'rig_for',study.rig_for),study.play.engine('first_repeat') as engine:
        for i in range(4):
            p=study.ROOT/f'part-{i}.json.gz'
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            rows=study.play.read(p)
            assert [(r['seed'],r['flex'],r['sign'],r['role']) for r in rows]==[
                (73601+n,f,s,k) for n in range(i,8,4) for f in (False,True)
                for s in study.SIGNS for k in study.ROLES]
            for r in rows:
                assert r['swap']==(i>=2) and r['mode']==('slow' if i%2 else 'roll')
                if r['role']=='lead':
                    ref=r
                base.check(r,study.exchange(engine,r['sign'],r['swap']),authorization='verified',
                           frequency=1.27 if r['swap'] else 1.)
                groups[r['role']].append(trial(r,ref))
    return groups,hashes


def compare(a,b):
    result=opening.contrast(a,b)
    for r,x,y in zip(result['records'],a,b,strict=True):
        assert x['flex']==y['flex'] and x['sign']==y['sign']
        r.update(flex=x['flex'],sign=x['sign'])
    def effects(key,values):
        return [sum(r['pair'] for r in result['records'] if r[key]==v) for v in values]
    result['blades']=effects('flex',[False,True])
    result['directions']=effects('sign',study.SIGNS)
    result['releases']=effects('seed',range(73601,73609))
    result['wins']=sum(r['pair']>0 for r in result['records'])
    result['losses']=sum(r['pair']<0 for r in result['records'])
    return result


def main():
    groups,hashes=load()
    scores={k:opening.summarize(g) for k,g in groups.items()}
    effects={k:compare(groups['early'],groups[k]) for k in ('lead','locked')}
    panels={str((f,s)):{k:opening.summarize([r for r in g if r['flex']==f and r['sign']==s])
                         for k,g in groups.items()} for f in (False,True) for s in study.SIGNS}
    a,b=scores['early'],scores['lead']
    e=effects['lead']
    replicate=(e['net']>=6 and min(e['blades'])>0 and min(e['by_view'])>0 and
               sum(v>0 for v in e['releases'])>=4 and e['pair_trim']>0
               and e['lost_second']<=2 and e['triple']>=2 and not a['early'])
    x,y=a['motion']['actual'],b['motion']['actual']
    motion=(x['reversals']<=y['reversals']+2 and x['jerk_per_speed']<=1.10*y['jerk_per_speed']
            and a['near_end']>b['near_end']-3 and a['radius4']<=1.1*b['radius4'])
    c=effects['locked']
    learn=(c['net']>=4 and c['triple']>=2 and c['pair_trim']>0 and c['triple_trim']>0 and min(c['blades'])>0)
    for k,s in scores.items():
        print(k,s['onsets'],s['active'],s['pair'],s['triple'],s['all_active'],s['fourth'],s['near_end'],
              s['radius4'],s['motion']['actual'])
    for k,t in effects.items():
        print(k,{a:b for a,b in t.items() if a!='records'})
    print(replicate,motion,learn)
    result=dict(replicate=replicate,motion=motion,learn=learn,scores=scores,panels=panels,
                effects=effects,groups=groups,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
