"""CL721. Audit eligibility and count every known and novel offer separately."""
from hashlib import sha256
import json
import numpy as np
from . import identity_gap as study

ROOT = study.ROOT


def report(rows, role):
    free = [r for r in rows if r['release'] is not None]
    held = [r for r in rows if r['release'] is None]
    fired = [r for r in held if r['times'][role] is not None]
    premature = [r for r in free if r['times'][role] is not None and r['times'][role]<r['release']]
    missed = [r for r in free if r['times'][role] is None]
    leads = [1000*(r['contact']-r['times'][role]) for r in free
             if r['times'][role] is not None and r['times'][role]>=r['release']]
    return dict(held=len(held), offers=len(free), false=len(fired)+len(premature),
                premature=len(premature),misses=len(missed),before=sum(t>0 for t in leads),
                median_ms=float(np.median(leads)) if leads else None,
                errors=[[r['seed'],r['kind'],r['times'][role]] for r in fired+premature+missed],
                times={k:[r['times'][role] for r in rows if r['kind']==k]
                       for k in sorted(set(r['kind'] for r in rows))})


def main():
    data, hashes = [], {}
    for seed in (71816,71817,*range(72101,72107)):
        path = ROOT/f'case-{seed}.json.gz'
        hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
        rows = study.play.read(path)
        cases = study.KNOWN if seed<72000 else study.NEGATIVE+study.panel.FREE
        assert [(r['mode'],r['kind']) for r in rows]==[(m,k) for m in ('fast','moved') for k in cases]
        for r in rows:
            assert r['seed']==seed
            for role in ('allowed','verified'):
                assert r['times'][role]==next((a['read'] for a in r['trace'] if a[role]),None)
            for a in r['trace']:
                assert a['stamp']+.009<=a['read']
                if a['wrist']:
                    assert a['wrist']['stamp']+.001<=a['read']
                if a['verified']:
                    assert a['allowed'] and all(not b['broken'] and b['began'] is not None
                                                 for b in a['continuity'])
                    assert abs(a['continuity'][1]['began']-a['continuity'][0]['began'])<=.060
        data.extend(rows)
    groups = {}
    for label in ('known','new'):
        for mode in ('fast','moved'):
            cases = [r for r in data if r['mode']==mode and (r['seed']<72000)==(label=='known')]
            groups[label,mode] = {k:report(cases,k) for k in ('allowed','verified')}
            for k,v in groups[label,mode].items():
                print(label,mode,k,{a:b for a,b in v.items() if a not in ('times','errors')})
    keep = (all(not g['verified']['false'] and g['verified']['before']>=.75*g['verified']['offers']
                for g in groups.values())
            and sum(g['verified']['misses']-g['allowed']['misses'] for g in groups.values())<=2)
    print('retain',keep)
    out = dict(groups={a+'_'+b:g for (a,b),g in groups.items()},keep=keep,hashes=hashes)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
