"""CL101. Check native trials and replay selectors from their own public inputs."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import grip_recall as job
from .grip_recall import ROOT,handle as h,_read,_write,digest

prior = h.prior
s = prior.s


def sequence():
    rng = np.random.default_rng(job.deck.SEED)
    return [(int(slot),i) for i in range(4) for slot in rng.permutation(4)]


def catalog(files):
    from scripts.experimental import tt2054_live_policy as F,tt1065_rotary_transfer as body,tt462_streak_match as match
    files.update([Path(match.__file__),Path(body.__file__),body.MODEL,F.BANK,s.base.deck.live_wing.w.m.cap.DATA])
    arm = body.Arm()
    with np.load(F.BANK) as f,np.load(s.base.deck.live_wing.w.m.cap.DATA) as l,np.load(s.sensor.entry.DATA) as v:
        bank,limits,shift = dict(f),l['limits'],v['shift']
    traces,frames,commands,cpu = {},{},0,0.
    for a in range(4):
        geometry = []
        for name in job.ROLES:
            path = job.folder(a,name)
            plan,meta,geo = [path/f for f in ('protocol.json','fixed.json','geometry.json')]
            files.update((plan,meta,geo))
            p,r = _read(plan),_read(meta)
            assert p==job.protocol(a,name)
            assert all(digest(k)==v for k,v in p['pins'].items())
            assert r['protocol']==digest(plan) and len(r['files'])==4
            geometry.append(_read(geo))
            cpu += r['cpu']
            for i,sig in enumerate(r['files']):
                f = path/f'fixed-{i:02}.json.gz'
                assert digest(f)==sig
                g = _read(f)
                assert g['protocol']==r['protocol'] and g['start']==g['end']==p['start'] and g['complete']
                assert match.verify_stream(g,p['deck'],i)==r['stats']['scores'][i]
                verify = 'reset' if name=='reset' else 'zero'
                check = s.replay(arm,shift,verify,g,job.earlier.FIXED.get(name,0.),F,bank,limits)
                commands += check['commands']
                rgb = prior.frame(path,i,g)
                if (a,i) in frames:
                    np.testing.assert_array_equal(rgb,frames[a,i])
                    s.audit.compare(traces[a,i,'reset'],g)
                else:
                    frames[a,i] = rgb
                traces[a,i,name] = g
        assert all(geo==geometry[0] for geo in geometry)
    return traces,frames,commands,cpu


def control(order,role,traces):
    rows = []
    value = None
    for a,i in order:
        if role=='diagnostic':
            name = 'positive' if job.ANGLES[a]>0 else 'negative'
        else:
            name = prior.BY_VALUE.get(value,'reset')
        g = traces[a,i,name]
        update = prior.evidence(g,role) if role=='last' else None
        rows.append(dict(slot=a,round=i,policy=name,score=g['returns'],opening=bool(g['returns']),write=update))
        if update:
            value = update['value']
    return rows


def history(role,order,x,bank,traces):
    if role in ('last','reset','diagnostic'):
        return control(order,role,traces)
    with patch.object(prior,'ORDER',order):
        return h.play(role,[x[u] for u in order],bank,traces)[0]


def evaluate(records,traces,order):
    games = {}
    stats = {}
    for name,rows in records.items():
        games[name] = {(r['slot'],r['round']):traces[r['slot'],r['round'],r['policy']] for r in rows}
        summary = s.audit.summarize([games[name][u] for u in prior.BLOCK])
        summary.update(first=sum(r['score'] for r in rows[:4]),first_openings=sum(r['opening'] for r in rows[:4]),
                       later=sum(r['score'] for r in rows[4:]),writes=sum(r['write'] is not None for r in rows),
                       observed=sum(r['write'] is not None and r['write']['legal'] for r in rows),
                       correct=sum(r['policy']==('positive' if job.ANGLES[r['slot']]>0 else 'negative') for r in rows))
        stats[name] = summary
    matched = {}
    for new,base in [('cold','reset'),('cold','wins'),('cold','faults'),('warm','cold'),('warm','frozen')]:
        before,now = games[base],games[new]
        rows = [s.compare(before[u],now[u]) for u in order]
        matched[new+'_'+base] = dict(rows=rows,gain=sum(r['after'] and not r['before'] for r in rows),
                                           loss=sum(r['before'] and not r['after'] for r in rows))
    return stats,matched


def gate(stats):
    warm,cold,frozen,reset = (stats[name] for name in ('warm','cold','frozen','reset'))
    return dict(cold=cold['zeros']<=reset['zeros']-2 and cold['total']>=reset['total']+2
                and cold['median']>=reset['median'],
                both=all(cold['zeros']<stats[k]['zeros'] and cold['total']>=stats[k]['total']+2
                         for k in ('wins','faults')),
                prior=all(warm[k]>cold[k] for k in ('first_openings','first','total')) and warm['zeros']<cold['zeros'],
                perfect=warm['correct']==16,added=warm['total']>frozen['total'])


def report():
    sys.setrecursionlimit(5000)
    files = {Path(__file__),h.ROOT/'results.json',Path(s.__file__),Path(s.audit.__file__),Path(job.__file__)}
    practice = _read(h.ROOT/'results.json')
    assert all(digest(k)==v for k,v in practice['pins'].items())
    bank = practice['samples']
    traces,frames,commands,cpu = catalog(files)
    x = {k:h.describe(rgb) for k,rgb in frames.items()}
    order = sequence()
    records = {name:history(name,order,x,bank,traces) for name in (*h.ROLES,'reset','diagnostic','last')}
    records['blocked'] = history('cold',prior.BLOCK,x,bank,traces)
    stats,matched = evaluate(records,traces,order)
    return dict(order=[list(k) for k in order],features=[x[k] for k in order],records=records,
                checks=gate(stats),stats=stats,matched=matched,commands=commands,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['checks'],d['cpu'],d['commands'])
    for k,v in d['stats'].items():
        print(k,*[v[key] for key in ('first','first_openings','later','total','median','zeros','correct','by_twist')])
