"""CL284. Read ablations on identical factual histories. Slot partitions for diagnosis only."""
from pathlib import Path
from time import process_time
from . import wrist_switch_score as trial
from .wrist_switch_score import SHIFTS,player,digest,_read,_write

ROOT = Path('artifacts/cl284_wrist_writes')
ROLES = ('online','frozen','omit_win','omit_fault','omit_other','omit_same','omit_adjusted')


def use(role,same,action,award):
    return {'online':True,'frozen':False,'omit_win':not award,'omit_fault':bool(award),
            'omit_other':same,'omit_same':not same,'omit_adjusted':not action}[role]


def summarize(rows,role):
    changed = [r for r in rows if r['changed']]
    z = [r[role] for r in rows]
    diffs = [int(bool(v['award']))-int(bool(r['online']['award'])) for r,v in zip(rows,z,strict=True)]
    return dict(legal=sum(bool(v['award']) for v in z),stable=sum(v['stable'] for v in z),
          saved=diffs.count(1),lost=diffs.count(-1),correct=sum(r[role]['action']==r['target'] for r in rows),
          repaired=sum(r[role]['action']==r['target'] for r in changed),
          broken=sum(not r['changed'] and r[role]['action']!=r['target'] for r in rows),
          repaired_by_slot=[sum(r['slot']==s and r[role]['action']==r['target'] for r in changed) for s in range(3)])


def report():
    start = process_time()
    src = trial.ROOT/'results.json'
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(trial.__file__),Path(player.__file__),src}
    saved = _read(src)
    assert all(digest(k)==v for k,v in saved['pins'].items())
    practice,priors,ids,panels,images,_ = player.train(files)
    states = []
    for slot in range(3):
        f = trial.ROOT/f'slot-{slot}.json'
        files.add(f)
        states.append(_read(f)['rows'])
    rows = []
    index = {int(k):i for i,k in enumerate(ids)}
    histories = {}
    for v in saved['records']:
        if v['mode'] not in trial.ORDERS[:2]:
            continue
        panel,i,slot = v['panel'],v['i'],v['slot']
        history = histories.setdefault((panel,v['mode'],v['phase']),[])
        assert len(history)==i
        row = states[slot][str(panel)][i]
        assert row['launch']==v['launch']
        key = images[index[v['launch']],slot]
        stream = row['streams'][v['mode']]['keep']
        target = SHIFTS.index(-SHIFTS[slot])
        result = dict(panel=panel,launch=v['launch'],slot=slot,target=target,i=i,mode=v['mode'])
        for role in ROLES:
            m = player.Controller(practice,priors['online'],'online')
            for previous,image,f,a,award in history:
                if use(role,previous==slot,a,award):
                    m.write(image,f,a,award)
            choice = m.choose(key,stream['f'])
            result[role] = dict(action=choice,award=stream['award'][choice],stable=stream['stable'][choice])
            if role in ('online','frozen'):
                assert result[role]==v['entries'][role]
        result['changed'] = result['online']['action']!=target
        assert result['frozen']['action']==target
        history.append((slot,key,stream['f'],result['online']['action'],result['online']['award']))
        rows.append(result)
    assert len(rows)==240 and sum(r['changed'] for r in rows)==34
    by = [{k:summarize([r for r in rows if r['panel']==i],k) for k in ROLES} for i in range(3)]
    overall = {k:summarize(rows,k) for k in ROLES}
    return dict(panels=by,total=overall,rows=rows,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['total'].items():
        print(k,[g[k]['legal'] for g in d['panels']],v)
    print(d['cpu'])
