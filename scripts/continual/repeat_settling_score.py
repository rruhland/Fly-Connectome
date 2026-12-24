"""Verify CL753 receipts and matched counterfactuals at 12 seconds."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from statistics import median
from unittest.mock import patch

from . import repeat_settling as study, shaft_repeat_score as previous

motor=study.motor
base=previous.base


def prefix(a,b):
    """Repeated vs single. The new wave begins just after the triggering read."""
    prior=0
    j2=None
    for j,(x,y) in enumerate(zip(a['trace'],b['trace'],strict=True)):
        count=x['events']
        assert count in (prior,prior+1)
        prior=count
        if j2 is None:
            assert {k:v for k,v in x.items() if k!='events'}==y
            if count==2:
                j2=j
    at=None if j2 is None else (j2+.21-15)/30
    def early(row):
        return [dict(h,rise=None) for h in row['contacts'] if at is None or h['time']<=at]
    assert early(a)==early(b)
    if at is None or not a['sign']:
        assert a['contacts']==b['contacts'] and a['end']==b['end'] and a['detections']==b['detections']
    def diff(k):
        return next((x['i']/30 for x,y in zip(a['trace'],b['trace']) if x[k]!=y[k]),None)
    return dict(seed=a['seed'],flex=a['flex'],sign=a['sign'],events=prior,second_event_s=at,
                encoder=diff('measured'),obs=diff('obs'),command=diff('issued'))


def early_speed(rigid,flex):
    """Evaluation only. Hold commands and measured angles fixed through both second hits."""
    assert rigid['seed']==flex['seed']
    if min(len(rigid['contacts']),len(flex['contacts']))<2:
        return None
    a,b=rigid['contacts'][1],flex['contacts'][1]
    stop=max(a['time'],b['time'])
    reads=[(x,y) for x,y in zip(rigid['trace'],flex['trace']) if x['i']/30<stop]
    matched=all(x['measured']==y['measured'] and x['issued']==y['issued'] for x,y in reads)
    return dict(seed=rigid['seed'],identical=matched,speed_change=1000*(b['speed']-a['speed']),
                timing_change=1000*(b['time']-a['time']))


def part(i):
    path=study.ROOT/f'part-{i}.json.gz'
    ref=study.previous.ROOT/f'part-{i}.json.gz'
    expected=json.loads((study.previous.ROOT/'results.json').read_text())['hashes']
    assert sha256(ref.read_bytes()).hexdigest()==expected[str(ref)]
    by_seed={r['seed']:{('single',r['flex']):r} for r in motor.play.read(ref) if r['role']=='center'}
    for row,(key,kind) in zip(motor.play.read(path),study.plans(i),strict=True):
        assert row['role']=='center' and row['kind']==kind and all(row[k]==v for k,v in key.items())
        by_seed[row['seed']][kind,key['flex']]=row
    records,checks,matched=[],[],[]
    with ExitStack() as stack:
        stack.enter_context(patch.object(motor.long_offer,'LAST',study.LAST))
        engines={k:stack.enter_context(motor.play.engine(name)) for k,name in
                 [('single','shaft_control'),('repeat','repeat_settling')]}
        for n in range(i,24,4):
            key=study.previous.conditions(n)
            pairs=by_seed[key['seed']]
            for kind in engines:
                for flex in (False,True):
                    if kind=='repeat' and key['sign']==0:
                        # Reissue the other engine against these same observations.
                        # It must reproduce every output, including all collision steps.
                        row=pairs['single',flex]
                        run=motor.prior.exchange(engines[kind],0,key['swap'])
                        def step(role,obs):
                            out=run(role,obs)
                            del out['events']
                            return out
                        pairs[kind,flex]=row
                    else:
                        row=pairs[kind,flex]
                        step=motor.prior.exchange(engines[kind],key['sign'],key['swap'])
                    assert row['flex']==flex and row['role']=='center'
                    assert all(row[k]==v for k,v in key.items() if k!='flex')
                    assert list(motor.shaft_view.estimates(row))==[t['obs']['shaft'] for t in row['trace']]
                    base.verify(row,step)
                    if kind=='repeat' and key['sign']:
                        checks.append(prefix(row,pairs['single',flex]))
                    records.append(dict(base.metrics(row),kind=kind,sign=key['sign'],swap=key['swap']))
                e=early_speed(pairs[kind,False],pairs[kind,True])
                if e:
                    matched.append(dict(e,kind=kind))
    return records,checks,matched,str(path),sha256(path.read_bytes()).hexdigest()


def contrast(a,b):
    assert len(a)==len(b) and all((x['seed'],x['sign'])==(y['seed'],y['sign']) for x,y in zip(a,b))
    def moves(fn):
        changed=[(x['seed'],int(fn(x))-int(fn(y))) for x,y in zip(a,b)]
        return dict(gained=[i for i,d in changed if d>0],lost=[i for i,d in changed if d<0],
                    net=sum(d for i,d in changed),changed=sum(abs(d) for i,d in changed))
    return dict(second=moves(lambda r:r['active'][1:2]==[True]),pair=moves(lambda r:r['active'][1:3]==[True]*2),
                through_fourth=moves(lambda r:r['triple']),four=moves(lambda r:r['longest']>=4),
                eight=moves(lambda r:r['longest']>=8))


def main():
    records,checks,matched,hashes=[],[],[],{}
    with ProcessPoolExecutor(4) as pool:
        for rows,c,m,p,h in pool.map(part,range(4)):
            records.extend(rows)
            checks.extend(c)
            matched.extend(m)
            hashes[p]=h
    def group(kind,flex,nonzero=False):
        return sorted([r for r in records if r['kind']==kind and r['flex']==flex and
                       (not nonzero or r['sign'])],key=lambda r:r['seed'])
    scores,effects={},{}
    for k in ('single','repeat'):
        for flex,blade in [(False,'rigid'),(True,'flex')]:
            for nz in (False,True):
                g=group(k,flex,nz)
                label=k+'_'+blade+('_nonzero' if nz else '')
                assert len(g)==(16 if nz else 24)
                s=scores[label]=previous.summarize(g)
                print(label,s['active'][1],s['pair'],s['triple'],s['at_least'][3::4],s['all_active'],
                      s['median_run'],s['best'],s['immediate'],s['ends'],s['terminal_ready'],
                      round(s['reversals_per_s'],2),round(s['median_post_stop_deg'],2),s['motion']['actual'])
            effects[blade]=contrast(group('repeat',flex,True),group('single',flex,True))
        effects[k]=contrast(group(k,True),group(k,False))
        same=[m for m in matched if m['kind']==k and m['identical']]
        if same:
            print(k,len(same),'matched second speed change',median(m['speed_change'] for m in same),
                  'ms',median(m['timing_change'] for m in same))
    for k,v in effects.items():
        print(k,v)
    keep=any(effects[b][n]['changed']>=2 for b in ('rigid','flex') for n in ('four','eight'))
    early=any(effects[k]['pair']['net']<=-3 for k in ('single','repeat'))
    print('Retain stress',keep,'early timing',early)
    data=dict(keep=keep,early=early,scores=scores,effects=effects,matched=matched,checks=checks,
              hashes=hashes,records=records)
    (study.ROOT/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
