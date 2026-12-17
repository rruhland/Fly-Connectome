"""CL387. Score interventions conditional on each historical sequence of launches."""
from pathlib import Path
import numpy as np
from . import earned_replies as work, rally_losses as bands
from .earned_replies import ROOT,ROLES,live,cuts,digest,_read,_write


def summary(rows):
    def stats(k):
        def legal(r,h):
            return int(bool(r['result'][h]['side']))
        delta = [legal(r,'carry')-legal(r,k) for r in rows]
        launches = {r['id'] for r in rows}
        best = max([0]+[sum(v for r,v in zip(rows,delta) if r['id']==i) for i in launches])
        def cases(value):
            return [[r['id'],r['leg']] for r,v in zip(rows,delta) if v==value]
        return dict(n=len(rows),legal=sum(legal(r,k) for r in rows),
                    stable=sum(r['result'][k]['stable'] for r in rows),
                    saved=cases(1),lost=cases(-1),net=sum(delta),margin=sum(delta)-best)
    return {k:stats(k) for k in ROLES}


def assess(groups):
    def better(key):
        return all(g['later'][key]['net']>0 for g in groups)
    passed = all(g['later']['zero']['margin']>0 and all(
          g['later']['carry']['stable']>g['later'][k]['stable'] for k in ('zero','first')) for g in groups)
    return dict(accumulated=passed and better('first'),recent=better('omit'),persistent=better('reset'))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(bands.__file__),Path(bands.plane.__file__),
             Path(bands.audit.__file__),Path(bands.audit.audit.__file__)}
    arm = body.Arm()
    player,shift = work.job.motor.Motor(False),work.job.load_shift()
    groups = []
    cpu = capture = branches = 0
    for panel,source in enumerate(cuts.SOURCE):
        memory,writes = work.snapshots(panel,files)
        names = list(ROLES)
        if panel:
            names[:2] = names[1::-1]
        series = {}
        for slot in (2*panel,2*panel+1):
            path = ROOT/f'case-{slot}.json.gz'
            files.add(path)
            data = _read(path)
            assert all(digest(k)==v for k,v in data['pins'].items())
            cpu += data['cpu']
            capture += _read(ROOT/f'cuts-{slot}.json')['cpu']
            for row,(_,p,t,j,r,h) in zip(data['rows'],cuts.cases(slot,files),strict=True):
                key = row['id'],row['leg']
                assert key==(p['card']['id'],j) and key not in series
                assert row['sign']==r['sign']
                commands = dict(zip(names,row['u'],strict=True))
                for k in ROLES:
                    _,goals = live.ensemble.requests(player,arm,shift,h,dict(r,estimate=memory[key][k]))
                    expected = live.ensemble.commands(player,h,(None,goals))[5]
                    np.testing.assert_array_equal(expected,commands[k])
                result = dict(zip(names,row['outcomes'],strict=True))
                work.job.check(p,j,result[names[0]])
                assert all(not v['stable'] or v['side'] for v in result.values())
                branches += row['branches']
                d = p['placements']['delivered'][j]
                s = bands.audit.audit.separation(p,'table',d['near_bounce'])
                _,band = bands.projection(s)
                assert band!='missing'
                series[key] = dict(id=key[0],leg=j,low=band in ('both','low'),result=result)
        rows = [series[k] for k in memory]
        opening = [r for r in rows if not r['leg']]
        later = [r for r in rows if r['leg']]
        assert len(opening)==24 and len(later)==(57,46)[panel]
        assert sum(bool(r['result'][names[0]]['side']) for r in rows)==len(later)
        groups.append(dict(source=source,writes=writes,rows=rows,opening=summary(opening),
              later=summary(later),low=summary([r for r in later if r['low']]),
              other=summary([r for r in later if not r['low']])))
    return dict(groups=groups,passed=assess(groups),branches=branches,cpu=cpu,capture=capture,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json.gz',d)
    for g in d['groups']:
        for subset in ('opening','later','low','other'):
            print(g['source'],subset,g[subset]['carry']['n'],[(k,v['legal'],v['stable'],len(v['saved']),
                  len(v['lost']),v['margin']) for k,v in g[subset].items()])
    print(d['passed'],d['branches'],d['cpu'],d['capture'])
