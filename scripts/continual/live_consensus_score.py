"""CL384. Verify complete games, actions and matched history contrasts."""
from pathlib import Path
import numpy as np
from . import live_consensus as job,center_panel_score as check
from .live_consensus import ROOT,ROLES,replay,game,digest,_read,_write


def summarize(series):
    stats = {k:check.statistics(v) for k,v in series.items()}
    assert not any(stats['frozen']['histories'])
    for role in ('empirical','robust'):
        h = stats[role]['histories']
        assert h[-1]>0 and min(np.diff(h))>=0
    contrasts = {}
    for a,b in [('frozen','prior_frozen'),('empirical','frozen'),('robust','frozen'),
                ('empirical','prior_center'),('robust','prior_center')]:
        contrasts[a+'_'+b] = check.contrast(series[a],series[b],b=='frozen')
    return stats,contrasts


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__),Path(job.__file__),Path(replay.__file__),Path(check.__file__),
             Path(check.earlier.__file__),Path(check.audit.__file__),
             Path(check.audit.timing.__file__),Path(check.audit.audit.__file__)}
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    deck = game.deck_for(files)
    game.allocation.check(deck,files)
    def load(path):
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        return d
    series = {}
    cpu = 0.
    for i,role in enumerate(ROLES):
        d = load(ROOT/role/f'live-{i}.json.gz')
        proof = load(ROOT/role/f'replay-{i}.json')
        assert d['role']==role
        cpu += d['cpu']+proof['cpu']
        with job.context():
            replay.check(arm,d,deck,ready)
        for g,cases in zip(d['games'],proof['proofs'],strict=True):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p,c in zip(g['points'],cases,strict=True):
                assert w.digest_json(p['events'])==c['events']
                assert w.digest_json(p['placements'])==c['placements']
                assert c['count']['closing']==p['closing_count']
            assert g['returns']==g['points'][-1]['closing_count']
        series[role] = d['games']
    for i,role in enumerate(('center','frozen')):
        series['prior_'+role] = load(game.ROOT/role/f'live-{i}.json.gz')['games']
    stats,contrasts = summarize(series)
    return dict(cpu=cpu,stats=stats,contrasts=contrasts,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,g in d['stats'].items():
        print(k,*(g[j] for j in ('total','median','zeros','max','blocks','first','later')))
    for k,g in d['contrasts'].items():
        print(k,*(g[j] for j in ('delta','halves','without_best','saved','displaced','passed')))
    print(d['cpu'])
