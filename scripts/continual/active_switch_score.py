"""CL328. Verify complete starts and split the paired control histories by phase."""
from pathlib import Path
import numpy as np
from . import active_switch_replay as replay,unassisted_score as audit
from .active_switch_trials import ROOT,source,_read,_write,digest

PHASES = ('changed','ordinary','again')


def opening(g):
    return next(iter(audit.breakdown(g)))['legal']


def compare(primary,baseline):
    pairs = [(opening(a),opening(b)) for a,b in zip(primary,baseline,strict=True)]
    return dict(online=audit.summary(primary),frozen=audit.summary(baseline),
         gained=sum(int(a and not b) for a,b in pairs),lost=sum(int(b and not a) for a,b in pairs),
         wins=sum(a['returns']>b['returns'] for a,b in zip(primary,baseline,strict=True)),
         losses=sum(a['returns']<b['returns'] for a,b in zip(primary,baseline,strict=True)),
         weights=[g['requests'][0]['weight'] for g in primary])


def report():
    from scripts.experimental import tt1188_switch_witness as w,tt1065_rotary_transfer as body
    files = {Path(__file__),Path(replay.__file__),Path(audit.__file__),Path(audit.audit.__file__),
             Path(audit.timing.__file__)}
    games = []
    cpu = 0.
    for slot in range(4):
        path,proof = ROOT/f'live-{slot}.json.gz',ROOT/f'replay-{slot}.json'
        files.update([path,proof])
        d,j = _read(path),_read(proof)
        assert d['online']==(slot<2)
        for z in (d,j):
            assert all(digest(k)==v for k,v in z['pins'].items())
            cpu += z['cpu']
        replay.check(body.Arm(),d,slot%2,_read(source(slot%2))['deck'],_read(w.G.S.C.NEAR.source.PLAN)['ready'])
        for g,cases in zip(d['games'],j['proofs'],strict=True):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p,c in zip(g['points'],cases,strict=True):
                assert w.digest_json(p['events'])==c['events'] and w.digest_json(p['placements'])==c['placements']
                assert c['count']['closing']==p['closing_count']
        games.append(d['games'])
    assert len({g['points'][0]['card']['id'] for group in games[:2] for g in group})==32
    panels = []
    for i in range(2):
        a,b = games[i],games[i+2]
        for g,h in zip(a,b,strict=True):
            assert g['points'][0]['card']==h['points'][0]['card']
            t = g['requests'][0]['tick']
            assert t==h['requests'][0]['tick']
            assert g['points'][0]['obs'][:t+1]==h['points'][0]['obs'][:t+1]
        groups = [slice(8),slice(8,12),slice(12,16)]
        panels.append({k:compare(a[s],b[s]) for k,s in zip(PHASES,groups,strict=True)})
    pooled = compare(games[0]+games[1],games[2]+games[3])
    gain = lambda v:v['online']['total']-v['frozen']['total']
    passed = (all(gain(p['changed'])>=2 and p['changed']['gained']>p['changed']['lost'] for p in panels)
              and sum(p['ordinary']['lost'] for p in panels)<=1 and sum(gain(p['again']) for p in panels)>0)
    return dict(cpu=cpu,panels=panels,pooled=pooled,passed=passed,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'])
    for panel in r['panels']:
        for k,v in panel.items():
            print(k,v['online']['scores'],v['frozen']['scores'],v['gained'],v['lost'],np.round(v['weights'],3))
