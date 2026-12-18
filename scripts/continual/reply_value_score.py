"""CL463. Verify learning across requests, actual motion and full games."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
from . import center_panel_score as check,reply_value as experiment
from .reply_value import ROOT,ROLES,ALLOCATION,base,digest,_read,_write


def audit(games,role,warm):
    online = role in ('online','immediate')
    memory = experiment.Ledger(role=='immediate')
    if role!='minus':
        for row in warm:
            memory.observe(*row)
    n = 0
    counts = Counter()
    for g in games:
        assert g['complete'] and len(g['requests'])==g['returns']+1
        for i,r in enumerate(g['requests']):
            d = r['choice']
            assert d['n']==r['history']==n
            prefs = memory.preference(np.asarray(d['f']))
            np.testing.assert_array_equal(prefs,d['scores'])
            assert d['key']==experiment.CHOICES[np.argmax(prefs)]
            counts[d['key']] += 1
            if online:
                memory.observe(d['f'],d['key'],i<g['returns'])
                n += 1
        assert g['history']==(n-1 if online else 0)
    s = check.statistics(games)
    s.update(selected=dict(counts),second=sum(v>=2 for v in s['scores']),
             halves=[sum(s['scores'][i:i+12]) for i in (0,12)])
    return s


def attribution(games,warm):
    """Same-input ablations. Never replace a factual game outcome with a prediction."""
    before = experiment.Ledger()
    for row in warm:
        before.observe(*row)
    memory = deepcopy(before)
    changes = []
    def choose(bank,f):
        return int(experiment.CHOICES[bank.preference(f).argmax()])
    for i,g in enumerate(games):
        local = deepcopy(before)
        for j,r in enumerate(g['requests']):
            entry = r['choice']
            f = np.asarray(entry['f'])
            k = entry['key']
            assert k==choose(memory,f)
            other = choose(before,f)
            reset = choose(local,f)
            if k!=other or k!=reset:
                row = dict(i=i,j=j,key=k,warm=other,local=reset)
                # Keep the factual credit of the last win so dropping the last
                # row here isolates a key-value entry, including its own reward.
                for label,mask in [('wins',np.asarray(memory.scores)>0),
                                   ('losses',np.asarray(memory.scores)==0)]:
                    filtered = deepcopy(memory)
                    remove = mask & (np.arange(len(mask))>=len(warm))
                    for name in ('keys','scores','actions'):
                        setattr(filtered,name,[v for v,drop in zip(getattr(memory,name),remove) if not drop])
                    row['omit_'+label] = choose(filtered,f)
                changes.append(row)
            for bank in (memory,local):
                bank.observe(f,k,j<g['returns'])
    return changes


def report():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w
    files = [Path(__file__),ALLOCATION,Path(experiment.__file__),Path(check.__file__),
             Path(check.earlier.__file__),Path(check.audit.__file__),Path(w.__file__)]
    warm = experiment.examples(base.game.game.motor.Motor(False).observer)
    results,games = {},{}
    cpu = 0.
    for i,role in enumerate(ROLES):
        paths = [ROOT/role/f'live-{i}.json.gz',ROOT/role/f'replay-{i}.json']
        files.extend(paths)
        data,witness = map(_read,paths)
        for record in data,witness:
            assert all(digest(k)==v for k,v in record['pins'].items())
            cpu += record['cpu']
        assert data['role']==role and len(data['games'])==24
        for g,proof in zip(data['games'],witness['proofs'],strict=True):
            for p,c in zip(g['points'],proof,strict=True):
                assert w.digest_json(p['events'])==c['events']
                assert w.digest_json(p['placements'])==c['placements']
                assert p['closing_count']==c['count']['closing']
            assert g['points'][-1]['reason']=='arm_fault' and g['returns']==p['closing_count']
        games[role] = data['games']
        s = results[role] = audit(games[role],role,warm)
        print(role,*(s[k] for k in ('total','median','zeros','max','second','halves','opponent_misses','selected')))
    contrasts = {k:check.contrast(games['online'],games[k],k=='frozen') for k in ROLES[1:]}
    for k,c in contrasts.items():
        print(k,c['delta'],c['without_best'],c['saved'],c['displaced'],sum(r['first'] is not None for r in c['rows']))
    ref = contrasts['frozen']
    passed = (results['online']['median']>2 and all(c['delta']>0 for c in contrasts.values())
              and ref['without_best']>0 and len(ref['displaced'])<=1)
    print('passed',passed,cpu)
    _write(ROOT/'results.json',dict(stats=results,contrasts=contrasts,changes=attribution(games["online"],warm),passed=passed,cpu=cpu,warm=len(warm),
           pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
