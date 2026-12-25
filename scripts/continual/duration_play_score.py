"""CL1043. Causal replay, independent pitch solve and timing on realized movements."""
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import numpy as np

from . import dual_clock_score as independent,mode_play_score as previous,duration_play as run
from .duration_play import ROOT,ROLES,duration
from .mode_play_score import score,full

ALL = (*ROLES,'startup')


def verify(g):
    with patch.multiple(independent,run=run,ROLES=ROLES):
        return independent.verify(g)


def audit(rows,original,g):
    prior = json.loads((duration.ROOT/'results.json').read_text())['slope']
    examples = []
    times = {}
    for r in rows:
        trace = r['trace']
        if r['role']=='relearn':
            if not r['offer']:
                assert all(r[k]==original[0][k] for k in ('prefix','calibration','warm','idle','lesson','contacts'))
                for t,u in zip(trace,original[0]['trace'],strict=True):
                    read = t['readout']
                    if read:
                        read = {k:v for k,v in read.items() if k!='corrected'}
                    assert dict(t,readout=read)==u
            if examples:
                x,y = np.asarray(examples).T
                expected = 1+x@y/(x@x)
            else:
                expected = 1.
            examples.extend(duration.lessons(trace,r['delay_ms']*.001,run.GRAVITY).values())
        else:
            expected = 1+prior
        assert abs(expected-r['duration'])<1.e-12
        for t in trace:
            a = t['readout']
            if a:
                assert abs(a['corrected']-a['h']*expected)<1.e-10
                duration.study.rates.inspect(dict(a,h=a['corrected']))
    for r in rows+original:
        if not r['level'] or not r['offer']:
            continue
        trace = r['trace']
        current = {}
        if len(r['contacts'])>=3:
            for j,k in duration.study.choices(trace).items():
                t = trace[j]
                a = t['readout']
                true = 30*r['contacts'][2]['time']-t['i']
                current[k] = {key:1000*(a.get(key,a['h'])-true)/30 for key in ('h','corrected')}
        times.setdefault(r['role'],{})[str(r['seed'])] = current
    return times


def timing(modes):
    records = {k:{seed:d for part in modes for seed,d in part[k].items()} for k in ALL}
    def grade(d):
        return dict(n=len(d),**{key:mean(abs(v[key]) for v in d) if d else None for key in ('h','corrected')})
    def summary(stage):
        common = set.intersection(*[{s for s,d in rows.items() if stage in d} for rows in records.values()])
        return {k:dict(all=grade([v[stage] for v in rows.values() if stage in v]),
                       common=grade([v[stage] for s,v in rows.items() if s in common])) for k,rows in records.items()}
    return {k:summary(k) for k in ('cue','confirmed')}


def grade(groups,waits,holds):
    result = score.contrast(groups,waits,holds,ALL)
    parts = result['parts']
    decisions = {}
    for role in ALL[1:]:
        v = parts['later']['changes'][role]
        counts = [v[k] for k in ('pair','triple')]
        decisions[role] = dict(gain=any(c['net']>=3 and c['drop_best_group']>0 for c in counts),
            retain=all(c['net']>=0 for c in counts),hits=v['active']['drop_best']>0,
            motion=result['checks'][role]['motion'],permission=result['checks'][role]['permission'],
            flags=len(result['prep']['transfer']['flags'])<=len(result['prep'][role]['flags']),
            first=all(parts['cold']['changes'][role][k]['net']>=0 for k in ('pair','triple')))
    cells = {f'{flex}_{level}':{k:full.summary([r for r in rows if r['offer'] and r['flex']==flex
             and r['level']==level]) for k,rows in groups.items()} for flex in (False,True) for level in (.74,.83)}
    return dict(result,decisions=decisions,cells=cells,passed=all(decisions['startup'].values()))


def main():
    original = score.save
    def save(root,files,result,*args):
        files.update({Path(__file__),Path(independent.__file__)})
        ref = previous.load(duration.ROOT/'results.json',files)
        files.update(map(Path,ref['pins']))
        result['time'] = timing(result['modes'])
        original(root,files,result,*args)
    with patch.multiple(previous,ROOT=ROOT,ROLES=ROLES,run=run,ALL=ALL,verify=verify,audit=audit,grade=grade),patch.object(score,'save',save):
        previous.main()


if __name__=='__main__':
    main()
