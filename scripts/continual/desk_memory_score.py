"""CL722. Replay every read through restarted controllers and each distinct arm."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import numpy as np
from . import desk_memory as study, exposure_score as base
from .rising_pair_score import change

ROLES, ROOT = study.ROLES, study.ROOT


def verify(index):
    path = ROOT/f'case-{index}.json.gz'
    rows = study.play.read(path)
    records = []
    assert len(rows)==4*len(ROLES)
    memory = {k:{} for k in ROLES}
    for slot,changed in enumerate((False,True,True,False)):
        group = rows[slot*len(ROLES):(slot+1)*len(ROLES)]
        assert tuple(r['role'] for r in group)==ROLES
        initial = group[ROLES.index('reset')]
        for row in group:
            k = row['role']
            assert row['mode']==('moved' if changed else 'fast')
            assert row['seed']==72201+4*index+slot and row['flex']
            assert ('timing' in row['memory'])==(k in ('carry','body'))
            assert ('response' in row['memory'])==(k in ('carry','effect'))
            with study.exchange(memory[k],changed) as (step,save):
                base.check(row,step,authorization='verified',frequency=1.27 if changed else 1.)
                memory[k] = save()
                assert memory[k]==row['memory']
            if slot==0 and k!='fixed':
                assert row['trace']==initial['trace'] and row['contacts']==initial['contacts']
            r = base.evaluate(row)
            r['history'],r['slot'] = index,slot
            r['updates'] = row['trace'][-1]['effect']['n']
            r['difference'] = change(row,initial)
            records.append(r)
    return records


def scores(records):
    def group(k,slot=None):
        return [r for r in records if r['role']==k and
                (r['slot']==slot if slot is not None else r['slot']>0)]
    def summarize(data):
        s = base.summarize(data)
        s['changed_vs_reset'] = sum(r['difference']['write'] is not None for r in data)
        s['motion_before_third'] = sum((r['difference'].get('motion_lead_ms') or 0)>0 for r in data)
        s['events'] = sum(r['updates'] for r in data)
        return s
    panel = {k:summarize(group(k)) for k in ROLES}
    curves = {k:[summarize(group(k,i)) for i in range(4)] for k in ROLES}
    pairs = {k:np.array([r['active'][1:3]==[True,True] for r in group(k)],int).reshape(4,3)
             for k in ROLES}
    effects = {}
    for k in ROLES[1:]:
        diff = pairs['carry']-pairs[k]
        without = int(diff.sum()-max(diff.sum(axis=1)))
        gain = int(diff.sum())
        back = int(diff[:,-1].sum())
        effects[k] = dict(gain=gain,return_gain=back,wins=int(sum((diff>0).flat)),
                          losses=int(sum((diff<0).flat)),by_history=diff.sum(axis=1).tolist(),
                          without_best=without,passed=(gain>=2 and without>0 and back>=0
                                                     and panel['carry']['early']<=panel[k]['early']))
    return dict(panel=panel,curves=curves,effects=effects,records=records,
                keep=all(effects[k]['passed'] for k in ('reset','fixed')))


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        records = [r for block in pool.map(verify,range(4)) for r in block]
    result = scores(records)
    result['hashes'] = {str(p):sha256(p.read_bytes()).hexdigest()
                        for p in (ROOT/f'case-{i}.json.gz' for i in range(4))}
    for k,r in result['panel'].items():
        print(k, 'opening',r['active'],'pairs by slot',[q['pair'] for q in result['curves'][k]],
              'total',r['all_active'],'miss',r['misses'],'changed',r['changed_vs_reset'],
              'motion before third',r['motion_before_third'])
    print(result['keep'],result['effects'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
