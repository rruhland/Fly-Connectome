"""CL1618. Matched return vs novel assignment and prequential prediction audit."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import motion_switch as job
from .motion_switch import trial, motor, run, src, ref, STEP, audit, ROOT, MODES, WINDOW


def matching(rows):
    """Hold current and intervening responses fixed, alter only the initial one."""
    index = {(r['group'],r['panel'],*r['layout']):r for r in rows}
    assert len(index)==216
    for row in rows:
        a,b,c = row['layout']
        if a==c and b!=c:
            other, = set(trial.ARMS) - {a,b}
            yield row, index[row['group'],row['panel'],other,b,c]


def compare(pairs):
    out = {}
    for j, name in enumerate(MODES):
        changes = []
        for a,b in pairs:
            for x,y in zip(a['events'][4:], b['events'][4:], strict=True):
                assert (x['seed'],x['offer'],x['start'])==(y['seed'],y['offer'],y['start'])
                if name in ('reset','fixed'):
                    assert x['tape'][j]==y['tape'][j] and x['scores'][j]==y['scores'][j]
                if x['scores'][j]!=y['scores'][j]:
                    changes.append(dict(seed=x['seed'], offer=x['offer'], group=a['group'],
                                        panel=a['panel'], layout=a['layout'], other=b['layout'][0],
                                        same=x['scores'][j], different=y['scores'][j]))
        out[name] = dict(changes=changes,
            gain=sum(max(0,x['same']-x['different']) for x in changes),
            loss=sum(max(0,x['different']-x['same']) for x in changes))
    return out


def check(row,history,shape,prior):
    """After selection, compare both predictors on full's same issued trajectory."""
    j = MODES.index('full')
    bank, arms = [], []
    for e, event in zip(history, row['events'], strict=True):
        assert (event['seed'],event['start'])==(e['r']['seed'],e['r']['start'])
        start = event['start']
        if start is None:
            continue
        arm = row['layout'][event['offer']//2]
        p = trial.response(e['r']['params'],shape,arm)
        u = e['tape'].copy()
        u[:,1:4] = event['tape'][j]
        q = STEP*np.floor(audit.archive.measured(p,u)[start:-1,1:4]/STEP + .5)
        du = np.diff(u[start-1:,1:4],axis=0)*STEP
        chosen = job.choose(bank,prior,q[:WINDOW+1],du[:WINDOW])
        assert chosen==event['choices'][1]
        if event['offer']>=4:
            def errors(index):
                active = e['stop']-start
                state = prior if index<0 else bank[index]
                _,err = trial.observe(state,q[:active],du[:active-1])
                return float(err[WINDOW:].mean())
            full, short = chosen['full'],chosen['short']
            yield dict(group=row['group'],seed=event['seed'],offer=event['offer'],panel=row['panel'],
                       layout=row['layout'],older=full!=short,
                       selected=arms[full] if full>=0 else None,
                       correct=full>=0 and arms[full]==arm,
                       full=errors(full),restricted=errors(short),recent=errors(len(bank)-1))
        bank.append(trial.observe(prior,q,du)[0])
        arms.append(arm)


def summary(records):
    assert records
    older = [r for r in records if r['older']]
    out = dict(n=len(records),older=len(older),correct=sum(x['correct'] for x in records),
               correct_older=sum(x['correct'] for x in older))
    for k in ('full','restricted','recent'):
        out[k] = float(np.mean([x[k] for x in records]))
    return out


def main():
    path = ROOT/'results.json.gz'
    data = json.loads(gzip.decompress(path.read_bytes()))
    files = list(map(Path, data['pins']))
    assert src.pins(files)==data['pins']
    files.extend([path,Path(__file__)])
    prior = run.start(1)[0]
    shape = np.asarray(json.loads((trial.shape.ROOT/'results.json').read_bytes())['fits']['shape'])
    histories = {(h[0]['r']['group'],h[0]['panel']):h for h in motor.histories(files,True)}
    out = {}
    for player in trial.PLAYERS:
        pairs = list(matching([r for r in data['rows'] if r['player']==player]))
        assert len(pairs)==48
        result = out[player] = dict(assignment=compare(pairs))
        for kind, subset in zip(('return','novel'),zip(*pairs), strict=True):
            records = [x for r in subset for x in check(r,histories[r['group'],r['panel']],shape,prior)]
            first = {}
            for x in records:
                first.setdefault((x['panel'],tuple(x['layout']),x['group']),x)
            assert len(first)==48
            result[kind] = dict(records=records,summary=summary(records),early=summary(list(first.values())))
            print(player,kind,result[kind]['summary'])
    with (ROOT/'audit.json').open('x') as f:
        json.dump(dict(players=out,pins=src.pins(files),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
