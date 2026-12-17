"""CL426. Public action audit and complete-game movement and timing results."""
from pathlib import Path
import numpy as np
from . import visual_sync_games as play,center_panel_score as base
from .visual_sync_games import ROOT,ROLES,SCHEDULE,allocation,digest,_read,_write


def assess(games):
    summary = base.statistics(games)
    summary['blocks'] = [sum(summary['scores'][i:i+4]) for i in range(0,16,4)]
    summary['ages'] = []
    summary['cues'] = []
    calls = []
    for i,g in enumerate(games):
        ages = [age for p in g['points'] for age in p['ages']]
        times = [v[1] for p in g['points'] for v in p['times']]
        delay = SCHEDULE[i//4]
        seen = []
        for r in g['requests']:
            j = r['tick']
            assert ages[j]==r['estimate'][0]
            seen.append(ages[j:j+17])
            calls.extend(times[j:j+17])
        summary['ages'].append(dict(actual=delay,observed=seen))
        summary['cues'].append(seen[0][0] if seen else None)
    if calls:
        summary['response'] = base.audit.timing.latency(calls)
        for t in (0,8,16):
            diff = [abs(z[t]-row['actual']) for row in summary['ages'] for z in row['observed'] if len(z)>t]
            summary[f'age{t}'] = dict(n=len(diff),correct=diff.count(0),mae=float(np.mean(diff)))
    return summary


def contrast(a,b):
    rows = []
    for i,(g,h) in enumerate(zip(a,b,strict=True)):
        p,q = g['points'][0],h['points'][0]
        assert p['card']==q['card'] and p['shot']==q['shot']
        j = base.earlier.first(g,h)
        rows.append(dict(i=i,id=p['card']['id'],first=j,delta=g['returns']-h['returns']))
    gains = [v['delta'] for v in rows]
    save = [v['id'] for v,g,h in zip(rows,a,b,strict=True) if g['returns'] and not h['returns']]
    lose = [v['id'] for v,g,h in zip(rows,a,b,strict=True) if not g['returns'] and h['returns']]
    return dict(delta=sum(gains),without_best=sum(gains)-max(0,max(gains)),saves=save,losses=lose,
            post_switch=sum(gains[::4]),subsequent=sum(gains)-sum(gains[::4]),rows=rows)


def report():
    from scripts.experimental import tt1188_switch_witness as w,tt1065_rotary_transfer as body
    files = {Path(m.__file__) for m in (play,base,base.audit,base.earlier,base.audit.timing,base.audit.audit)}
    files.add(Path(__file__))
    def load(p):
        files.add(p)
        d = _read(p)
        assert all(digest(k)==v for k,v in d['pins'].items())
        return d
    deck = load(allocation.ALLOCATION)['deck']
    allocation.check(deck,files)
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    series = {}
    cpu = 0.
    for slot,k in enumerate(ROLES):
        d = load(ROOT/k/f'live-{slot}.json.gz')
        proof = load(ROOT/k/f'replay-{slot}.json')
        assert d['role']==k
        play.check(body.Arm(),d,deck,ready)
        cpu += d['cpu']+proof['cpu']
        for g,cases in zip(d['games'],proof['proofs'],strict=True):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p,c in zip(g['points'],cases,strict=True):
                assert w.digest_json(p['events'])==c['events']
                assert w.digest_json(p['placements'])==c['placements']
                assert c['count']['closing']==p['closing_count']
            assert g['returns']==g['points'][-1]['closing_count']
        series[k] = d['games']
    stats = {k:assess(g) for k,g in series.items()}
    pairs = {a+'_'+b:contrast(series[a],series[b]) for a,b in
             [('carry','reset'),('carry','fixed'),('carry','latest'),('reset','fixed')]}
    def better(k):
        return pairs[k]['delta']>=4 and pairs[k]['without_best']>0
    reset = pairs['carry_reset']
    carry = better('carry_fixed') and better('carry_reset') and pairs['carry_latest']['delta']>0 and (
        len(reset['saves'])-len(reset['losses'])>=2)
    return dict(stats=stats,comparisons=pairs,cpu=cpu,carry=carry,within=better('reset_fixed'),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['stats'].items():
        print(k,v['scores'],v['total'],v['zeros'],v['median'],v['blocks'],v['age0'],v['age16'])
    for k,v in d['comparisons'].items():
        print(k,{j:u for j,u in v.items() if j!='rows'})
    print(d['cpu'],d['carry'],d['within'])
