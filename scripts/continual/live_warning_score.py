"""CL359. Verify preserved feeds, credit, outcomes, memory and actions."""
from pathlib import Path
import numpy as np
from . import live_warning as job,live_warning_replay as replay,center_panel_score as check
from .live_warning import game,ROOT,ROLES,_read,_write,digest


def learning(games,role):
    model = job.Depth(role)
    lessons,issued = [],[]
    hits,nonhits = 0,0
    for g in games:
        requests = iter(g['requests'])
        offset = 0
        for p in g['points']:
            for i in range(p['offers']):
                req = next(requests)
                if 'alert' not in req:
                    continue
                issued.append(req['dose'])
                assert req['dose']==model.read() and model.count==req['prior']
                assert 0<=req['applied']<=req['dose']+1.e-12
                tick = req['alert']-offset
                event = p['placements']['delivered'][i]['near_contact']
                if event is not None:
                    assert event['step']>tick
                    hits += 1
                else:
                    nonhits += 1
                if 'written' in req:
                    idx = req['written']-offset-job.warning.AGE
                    packets = [v[1] for v in p['obs'][idx-2:idx+1]]
                    assert idx>=2 and all(x is not None and x[4]>.85 for x in packets)
                    assert req['written']>req['alert']
                    value = job.landing(packets[-1])
                    assert req['depth']==value
                    model.write(req['dose'],value)
                    assert model.read()==req['after']
                    lessons.append([req['dose'],value,req['after']])
            offset += len(p['obs'])
        assert next(requests,None) is None
    return dict(warnings=len(issued),hits=hits,misses=nonhits,visible=len(lessons),stored=model.count,
                range=np.percentile(issued,[0,25,50,75,100]).tolist(),last=model.read(),lessons=lessons)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__)}
    files.update(Path(k.__file__) for k in (job,game,replay,replay.witness,check,check.audit,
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
        stats[role]['update'] = learning(d['games'],role)
        histories = stats[role]['histories']
        assert min(np.diff(histories))>=0 and bool(max(histories))==(role!='frozen')
    for i,role in enumerate(('center','frozen')):
        src = game.ROOT/role/f'live-{i}.json.gz'
        files.add(src)
        series['old_'+role] = _read(src)['games']
        stats['old_'+role] = check.statistics(series['old_'+role])
    contrasts = {}
    for a,b in (('fixed','old_center'),('frozen','old_frozen'),('fixed','frozen'),
                ('carry','fixed'),('carry','latest'),('carry','frozen'),('latest','fixed')):
        contrasts[a+'_'+b] = check.contrast(series[a],series[b],False)
    keep = contrasts['fixed_old_center']['passed']
    learned = (all(contrasts[k]['passed'] for k in ('carry_fixed','carry_latest'))
               and contrasts['carry_frozen']['delta']>0)
    return dict(cpu=cpu,stats=stats,contrasts=contrasts,keep=keep,learned=learned,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['keep'],d['learned'])
    for role,v in d['stats'].items():
        print(role,v['scores'],v['total'],v['zeros'],v['median'],v['max'])
    for k,v in d['contrasts'].items():
        print(k,{i:u for i,u in v.items() if i!='rows'})
