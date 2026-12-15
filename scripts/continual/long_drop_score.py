"""CL299. Audit paired controls and count uninterrupted verified flights."""
from pathlib import Path
import numpy as np
from . import long_drop as run,single_drop_score as score
from .long_drop import ROOT,IDS,ROLES,CAP,job,prior,digest,_read,_write


def summarize(rows):
    stats = {}
    for role in ROLES:
        samples = [r['trials'][role] for r in rows]
        good = [v['flights']>=30 for v in samples]
        online = [r['trials']['online']['flights']>=30 for r in rows]
        paired = list(zip(online,good,strict=True))
        errors = [abs(v['rise']-120.) for v in samples if v['rise'] is not None]
        stats[role] = dict(thirty=sum(good),alive=sum(v['alive'] for v in samples),
            gain=sum(a and not b for a,b in paired),loss=sum(b and not a for a,b in paired),
            awards=sum(v['awards'] for v in samples),ticks=sum(v['ticks'] for v in samples),
            first=len(errors),mae=float(np.mean(errors)) if errors else None,
            drift=float(np.median([v['drift'] for v in samples])))
    return stats


def gates(total,panels):
    def improves(role):
        return (total[role]['gain']-total[role]['loss']>=2 and
                all(p[role]['gain']>p[role]['loss'] for p in panels))
    a,b = total['table'],total['online']
    return dict(updates=improves('frozen'),lead=improves('zero_lead'),
                practice=all(improves(k) for k in ('one','absent','reversed')),
                timing=a['thirty']>b['thirty'] and a['alive']>=b['alive'] and
                a['mae'] is not None and b['mae'] is not None and a['mae']<b['mae'])


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(run.__file__),Path(score.__file__),body.MODEL,Path(body.__file__)}
    z,reader = job.load(files)
    rows = []
    cpu = 0.
    for idx in IDS:
        meta = ROOT/f'run-{idx}.json'
        files.add(meta)
        data = _read(meta)
        assert all(digest(p)==h for p,h in data['pins'].items())
        cpu += data['cpu']
        panel,pos,slot,profile = prior.setup(idx)
        bank = job.banks(z,panel,pos)
        np.testing.assert_array_equal(job.table_commands(bank,z['images'][panel,:,0]),data['table'])
        with np.load(prior.ROOT/f'first-{idx}.npz') as f:
            moves,aligned = job.moves(bank,reader,f['white'],np.nan)
        trials = {}
        source = _read(prior.ROOT/f'{idx}-six.json.gz')
        for role in ROLES:
            path = ROOT/f'{idx}-{role}.json.gz'
            assert data['pins'][str(path)]==digest(path)
            d = _read(path)
            assert d['aligned']==aligned and d['amount']==run.correction(moves,role)
            assert d['method']==role and d['act']==0
            assert d['role']==('frozen' if role=='frozen' else 'carry')
            t = d['trial']
            assert t['seed']==run.SEED+idx and t['view']=='wrist'
            assert t['physics']==source['trial']['physics']
            assert all(t['physics'][k]==v for k,v in profile.items())
            assert t['events'][0]==source['trial']['events'][0] and d['history'][0]==source['history'][0]
            assert len(t['actions'])==len(d['history'])==t['ticks']<=CAP
            assert t['ticks']==CAP or t['reason']
            assert d['raw']==[v[2] for v in d['history']]
            assert np.max(np.abs(t['actions']))<=.35 and not np.any(np.array(t['actions'])[:,5])
            if role=='frozen':
                run.prefix(d,source)
                assert d['final']==source['final']
            if role!='table':
                assert d['delay']==(0. if role=='zero_lead' else .05)
            trials[role] = dict(**score.metrics(d),ticks=t['ticks'],reason=t['reason'],
                awards=t['score'],updates=d['final']['trials'],lead_ms=1000*d['delay'])
        rows.append(dict(index=idx,panel=panel,history=job.history(panel,pos),profile=job.KEYS[pos][1],
                         twist=job.CATALOGS[panel].TOOLS[slot],trials=trials))
    panels = [summarize([r for r in rows if r['panel']==p]) for p in range(2)]
    total = summarize(rows)
    return dict(rows=rows,panels=panels,total=total,passed=gates(total,panels),cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    print(result['passed'],result['cpu'])
    for role,stats in result['total'].items():
        print(role,stats)
