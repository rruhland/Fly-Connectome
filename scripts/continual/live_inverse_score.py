"""CL368. Reissue the players and verify complete streaks and matched controls."""
from pathlib import Path
import numpy as np
from . import live_inverse as job,center_panel_score as check
from .live_inverse import game,ROOT,ROLES,_read,_write,digest,replay


def criteria(stats):
    a,b,c,d = [stats[k] for k in ROLES]
    return dict(imitation=c['total']>max(a['total'],b['total']) and
                c['median']>=max(a['median'],b['median']) and c['zeros']<=a['zeros'],
                online=d['total']>c['total'] and d['median']>=c['median'])


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__),job.BANK}
    files.update(Path(k.__file__) for k in (job,game,replay.witness,check,check.audit,
                                    check.earlier,check.audit.timing,check.audit.audit))
    assert job.demonstrations()==_read(job.BANK)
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
        histories = stats[role]['histories']
        assert min(np.diff(histories))>=0 and (max(histories)>0)==(role=='online')
    for i,role in enumerate(('center','frozen')):
        path = game.ROOT/role/f'live-{i}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        series['prior_'+role] = d['games']
        stats['prior_'+role] = check.statistics(d['games'])
    contrasts = {}
    for a,b in (('imitate','base'),('imitate','mean'),('online','imitate'),
                ('imitate','prior_frozen'),('online','prior_center')):
        contrasts[a+'_vs_'+b] = check.contrast(series[a],series[b],False)
    return dict(cpu=cpu,stats=stats,criteria=criteria(stats),contrasts=contrasts,
               pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['criteria'])
    for k,v in d['stats'].items():
        print(k,v['scores'],v['total'],v['median'],v['zeros'],v['max'],v['opponent_misses'],v['blocks'])
    for k,v in d['contrasts'].items():
        print(k,{a:b for a,b in v.items() if a!='rows'})
