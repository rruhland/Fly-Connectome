"""CL405. Audit the time of every write, joint commands and native streaks."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import experience_attention as live,rally_losses as bands,center_panel_score as check
from .experience_attention import ROOT,ROLES,game,replay,digest,_read,_write


def audit(arm,d,deck,ready):
    log,raw,planned = [],[],[]
    cue = live.Player.cue
    def read(self,h,sign):
        cue(self,h,sign)
        planned.append(self.commands.copy())
    original = live.Episodes.write
    def record(self,key,difference,won):
        n = self.n
        original(self,key,difference,won)
        if self.n!=n:
            raw.append(difference.copy())
            log.append(dict(win=won,max_difference=float(np.max(abs(difference))),key=key.tolist()))
    with live.context(),patch.object(live.Player,"cue",read),patch.object(live.Episodes,'write',record):
        replay.check(arm,d,deck,ready)
    i = 0
    wins = misses = missing = 0
    it = iter(planned)
    for g in d['games']:
        for j,r in enumerate(g['requests']):
            assert r['history']==i
            assert r['estimate']==[0.,0.]
            ticks = [v for p in g['points'] for v in p['obs']]
            actions = np.array([u for p in g['points'] for u in p['actions']])
            start = r['tick']
            stop = min(len(actions),r.get('recovery',start+46),start+46)
            n = stop-start
            assert n>0
            u = next(it)
            np.testing.assert_array_equal(actions[start:stop,:5],u[:n])
            local = ticks[r['tick']:r['tick']+46]
            sight = game.game.motor.cam.measurement([x[1] for x in local])
            missing += int(sight is None)
            if sight is None or d['role']=='fixed' or (g is d['games'][-1] and j==g['returns']):
                continue
            tick,label = sight
            delta = abs(np.clip(raw[i],-.24,.24))
            log[i].update(issued=n,measurement=tick,unused=float(delta[n:].sum()),
                          weight=float(delta.sum()),pre=float(delta[:tick].sum()))
            np.testing.assert_array_equal(np.r_[label,r['sign']],log[i]['key'])
            assert log[i]['win']==(j<g['returns'])
            wins += int(log[i]['win'])
            misses += int(not log[i]['win'])
            i += 1
        assert len(g['requests'])==1+g['returns']
    assert i==len(log) and next(it,None) is None
    return dict(wins=wins,faults=misses,missing=missing,log=log)


def assess(stats,contrasts):
    a,b = stats['signed'],stats['fixed']
    return dict(credit=contrasts['fixed']['passed'] and a['total']>max(stats[k]['total'] for k in ('blind','reverse')),
                reference=b['total']>=40 and b['median']>=2 and b['zeros']<=4)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__),*(Path(m.__file__) for m in (live,bands,bands.plane,replay,check,check.earlier,
        check.audit,check.audit.timing,check.audit.audit))}
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    deck = game.deck_for(files)
    game.allocation.check(deck,files)
    def load(path):
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        return d
    series,updates,stats = {},{},{}
    cpu = 0.
    for i,role in enumerate(ROLES):
        d = load(ROOT/role/f'live-{i}.json.gz')
        proof = load(ROOT/role/f'replay-{i}.json')
        assert d['role']==role
        cpu += d['cpu']+proof['cpu']
        updates[role] = audit(arm,d,deck,ready)
        for g,cases in zip(d['games'],proof['proofs'],strict=True):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p,c in zip(g['points'],cases,strict=True):
                assert w.digest_json(p['events'])==c['events']
                assert w.digest_json(p['placements'])==c['placements']
                assert c['count']['closing']==p['closing_count']
            assert g['returns']==g['points'][-1]['closing_count']
        series[role] = d['games']
        stats[role] = dict(check.statistics(d['games']),bands=bands.summarize(
            [r for g in d['games'] for r in bands.records(g)]))
    contrasts = {k:check.contrast(series['signed'],series[k],True) for k in ROLES[1:]}
    return dict(cpu=cpu,stats=stats,contrasts=contrasts,updates=updates,decision=assess(stats,contrasts),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,g in d['stats'].items():
        print(k,*(g[j] for j in ('total','median','zeros','max','blocks','first','later')))
    for k,g in d['contrasts'].items():
        print(k,*(g[j] for j in ('delta','halves','without_best','saved','displaced','passed')))
    print(d['cpu'],d['decision'])
