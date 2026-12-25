"""CL1053. Verify continuous labels through the switch and native replay proofs."""
from pathlib import Path
from unittest.mock import patch
import sys
from time import process_time
import numpy as np

from . import response_transfer as run,interleaved_play_score as earlier
from . import response_control as reference
from .response_transfer import ROOT,ROLES,PREFIX,worker,live,old
from .interleaved_play_score import digest,review,compare,count


def audit(data,proof,control):
    games = data['games']
    assert len(games)==len(control)
    for game,proofs in zip(games,proof['proofs'],strict=True):
        assert game['complete'] and game['points'][-1]['reason']=='arm_fault'
        assert game['returns']==game['points'][-1]['closing_count']==len(game['requests'])-1
        for p,z in zip(game['points'],proofs,strict=True):
            from scripts.experimental import tt1188_switch_witness as witness
            assert witness.digest_json(p['events'])==z['events']
            assert witness.digest_json(p['placements'])==z['placements']
            assert z['count']['closing']==p['closing_count']
    for g,h in zip(games,control,strict=True):
        assert g['points'][0]['card']==h['points'][0]['card']
    for g,h in zip(games[:PREFIX],control[:PREFIX],strict=True):
        assert review.checks.earlier.first(g,h) is None
        assert g['requests']==h['requests'] and g['history']==h['history']


def grade(stats,diffs):
    a,b = stats['transport'],stats['control']
    return dict(retain=a['median']>=b['median'] and a['total']>=b['total'] and a['zeros']<=b['zeros'],
                transfer=all(diffs[k]['delta']>0 for k in ROLES[1:]),
                omit=diffs['raw']['without_best']>0)


def main():
    from scripts.experimental import tt1188_switch_witness as witness
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',old.CONTROL,live.ROOT/'results.json',
             ROOT.parent/'cl1052_blade_sessions'/'results.json'}
    files.update(Path(m.__file__) for m in (run,earlier,earlier.controls,earlier.controls.audit,
        review,review.checks,review.checks.earlier,witness))
    files.add(Path(reference.__file__))
    base = worker._read(reference.CONTROL)['games']
    historical = worker._read(old.CONTROL)['games']
    assert [g['returns'] for g in base[:PREFIX]]==[g['returns'] for g in historical[:PREFIX]]
    prefix = [(np.array([v[2][1:4] for v in p['obs']]),np.array([v[3][1:4] for v in p['obs']]))
              for g in base[:PREFIX] for p in g['points']]
    with patch.object(old,'CONTROL',reference.CONTROL):
        bank = old.warm(files)
    seed = bank.prior
    suffix,info,cpu = {},{},0.
    for i,k in [(0,'carry'),*enumerate(ROLES)]:
        paths = [ROOT/k/f'live-{i}.json.gz',ROOT/k/f'replay-{i}.json']
        files.update(paths)
        d,proof = map(worker._read,paths)
        assert d['role']==k
        for obj in (d,proof):
            assert all(digest(f)==v for f,v in obj['pins'].items())
            cpu += obj['cpu']
            files.update(map(Path,obj['pins']))
        audit(d,proof,base)
        if k=='carry':
            count(d['games'],0)
            suffix['control'] = d['games'][PREFIX:]
            continue
        bank.prior = seed
        info[k] = run.transition(bank,prefix,k,files)
        count(d['games'][:PREFIX],0)
        suffix[k] = d['games'][PREFIX:]
        count(suffix[k],base[PREFIX-1]['history']+info[k]['n'])
    stats = {k:review.checks.statistics(v) for k,v in suffix.items()}
    for k,s in stats.items():
        s.pop('blocks')
        print(k,s['scores'],s['total'],s['median'],s['zeros'])
    diffs = {k:compare(suffix['transport'],v) for k,v in suffix.items() if k!='transport'}
    checks = grade(stats,diffs)
    result = dict(archive=[g['returns'] for g in historical],stats=stats,diffs=diffs,info=info,checks=checks,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    worker._write(ROOT/'results.json',result)
    print(checks,result['cpu'])


if __name__=='__main__':
    main()
