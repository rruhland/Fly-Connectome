"""CL362. Check active play against prior controls and scalar uncertainty."""
from pathlib import Path
import numpy as np
from . import live_credit as job,live_warning_score as earlier
from .live_credit import ROOT,ROLES,digest,_read,_write,game,replay
from .live_warning_score import check


def surface_history(games):
    readings = [r['estimate'] for g in games for r in g['requests']]
    assert all(np.isfinite(v).all() for v in readings)
    return dict(p95=np.percentile(np.abs(readings),95,axis=0).tolist(),
          peak=np.max(np.abs(readings),axis=0).tolist(),
          first=[g['requests'][0]['estimate'] if g['requests'] else None for g in games])


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__)}
    files.update(Path(k.__file__) for k in (job,game,earlier,replay,replay.witness,check,check.audit,
        check.earlier,check.audit.timing,check.audit.audit))
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    deck = game.deck_for(files)
    game.allocation.check(deck,files)
    series,stats = {},{}
    cpu = 0.
    for i,role in enumerate(ROLES):
        paths = (ROOT/role/f'live-{i}.json.gz',ROOT/role/f'replay-{i}.json')
        files.update(paths)
        d,proof = map(_read,paths)
        assert d['role']==role
        for data in (d,proof):
            assert all(digest(k)==v for k,v in data['pins'].items())
            cpu += data['cpu']
        with job.context():
            replay.witness.check(arm,d,deck,ready)
        for g,checks in zip(d['games'],proof['proofs'],strict=True):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p,c in zip(g['points'],checks,strict=True):
                assert w.digest_json(p['events'])==c['events']
                assert w.digest_json(p['placements'])==c['placements']
                assert c['count']['closing']==p['closing_count']
            assert g['returns']==g['points'][-1]['closing_count']
        series[role] = d['games']
        stats[role] = check.statistics(d['games'])
        stats[role]['estimates'] = surface_history(d['games'])
        if role.endswith('carry'):
            stats[role]['update'] = earlier.learning(d['games'],'carry')
        histories = stats[role]['histories']
        assert min(np.diff(histories))>=0 and max(histories)>0
    comparisons = {}
    for motor,base,prior_roles in [('center',game.ROOT,('center','frozen')),
                                  ('carry',job.study.live.ROOT,job.study.live.ROLES)]:
        for i,name in enumerate(prior_roles):
            src = base/name/f'live-{i}.json.gz'
            files.add(src)
            d = _read(src)
            assert d['role']==name and all(digest(k)==v for k,v in d['pins'].items())
            key = motor+'_prior_'+name
            series[key] = d['games']
            stats[key] = check.statistics(series[key])
        contrast = {}
        for name in prior_roles:
            key = motor+'_prior_'+name
            contrast[name] = check.contrast(series[motor],series[key],True)
        scalar = 'robust_'+motor
        contrast['scalar'] = check.contrast(series[motor],series[scalar],True)
        passed = contrast[motor]['passed'] and contrast['frozen']['passed'] and contrast['scalar']['delta']>0
        comparisons[motor] = dict(passed=passed,contrast=contrast)
    return dict(cpu=cpu,stats=stats,comparisons=comparisons,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'])
    for role,v in d['stats'].items():
        print(role,v['total'],v['zeros'],v['median'],v['max'],v['blocks'])
    for k,v in d['comparisons'].items():
        print(k,v['passed'])
        for label,c in v['contrast'].items():
            print(label,{i:u for i,u in c.items() if i!='rows'})
