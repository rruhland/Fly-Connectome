"""Reissue CL314 sessions, verify native counts and compare full trajectories."""
from pathlib import Path
import numpy as np
from . import reach_reserve as job,unassisted_score as audit
from .reach_reserve import game,replay,ROOT,ROLES,digest,_read,_write


def compare(treatment,baseline):
    diff = np.subtract(treatment['scores'],baseline['scores'])
    return dict(lengthened=int(sum(diff>0)),shortened=int(sum(diff<0)),delta=int(diff.sum()),
                without_largest=int(diff.sum()-max(diff.max(),0)))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    files = {Path(__file__),Path(job.__file__),Path(audit.__file__),Path(replay.__file__)}
    stats = {}
    cpu = 0.
    inputs = {}
    for role in ROLES:
        stats[role] = []
        for panel in range(2):
            src,proof = ROOT/role/f'live-{panel}.json.gz',ROOT/role/f'replay-{panel}.json'
            files.update([src,proof])
            data,checks = _read(src),_read(proof)
            for d in (data,checks):
                assert d['role']==role and all(digest(k)==v for k,v in d['pins'].items())
                cpu += d['cpu']
            assert data['online']
            deck = _read(job.source(panel))['deck']
            with job.context(role):
                replay.reissue(arm,data,deck,ready)
            for g,group in zip(data['games'],checks['proofs'],strict=True):
                for p,r in zip(g['points'],group,strict=True):
                    assert w.digest_json(p['events'])==r['events'] and w.digest_json(p['placements'])==r['placements']
                    assert r['count']['closing']==p['closing_count']
                p = g['points'][0]
                launch = p['card']['id']
                tick = g['requests'][0]['tick']
                first = p['obs'][:tick+1]
                assert inputs.setdefault(launch,first)==first
            stats[role].append(audit.summary(data['games']))
    previous = set()
    for panel in range(2):
        old = game.source(panel)
        files.add(old)
        previous.update(c['id'] for c in _read(old)['deck']['assessment'])
    assert len(inputs)==8 and not previous&set(inputs)
    changes = {role:[compare(a,b) for a,b in zip(stats['interval'],stats[role],strict=True)] for role in ROLES[1:]}
    def touch(role):
        n,h,_,_ = np.sum([s['later'] for s in stats[role]],axis=0)
        return float(h/max(1,n))
    advance = (all(x['complete']==4 for groups in stats.values() for x in groups)
               and all(c['delta']>=2 for c in changes['hold']) and all(c['delta']>=1 for c in changes['ready'])
               and touch('interval')>touch('hold') and all(a['zeros']<=b['zeros']
                   for a,b in zip(stats['interval'],stats['hold'],strict=True)))
    return dict(stats=stats,changes=changes,cpu=cpu,advance=advance,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['advance'],r['changes'])
    for k,panels in r['stats'].items():
        for p in panels:
            print(k,p['scores'],p['first'],p['later'],p['coverage'],p['histories'],p['policy']['late'])
