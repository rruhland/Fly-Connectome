"""CL1633. Complete matched development roster including all impostors."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from . import earlier_reference_score as ref, support_regression as sim, reacquire_drop_score as epoch

ROOT = sim.ROOT


def load():
    files = [Path(__file__),ROOT/'PROTOCOL.md',Path(ref.__file__),Path(epoch.__file__),
             Path(sim.timing.score.__file__)]
    cost, raw, combined = 0., {}, {}
    for base, module in ((162400,sim.panel),(162600,sim.fresh)):
        for g in range(8):
            f = module.ROOT/f'room-{g}.json.gz'
            files.append(f)
            for r in json.loads(gzip.decompress(f.read_bytes()))['rows']:
                if r['seed']!=base+g:
                    assert (base,g,r['seed'],r['kind'])==(162600,0,162407,'hidden')
                    continue
                key = (r['seed'],r['kind'])
                assert key not in raw
                raw[key] = r
    for root in (ref.ROOT,ROOT):
        for slot in range(4):
            f = root/f'block-{slot}.json.gz'
            files.append(f)
            block = json.loads(gzip.decompress(f.read_bytes()))
            if root==ROOT:
                cost += block['cpu']
            for case in block['rows']:
                p = case['previous']
                key = p['seed'],p['kind']
                assert key not in combined and (p['kind'] in ref.KINDS)==(root==ref.ROOT)
                r = raw[key]
                for a in case.values():
                    assert all(a[k]==r[k] for k in ('release','deadline','seed','kind'))
                    t = a['times']
                    assert all(t[k]==r[k] for k in ('research','ready'))
                    t['coincident'] = epoch.together(r,t['both'])
                    t['raw_coincident'] = epoch.together(r,t['ready'])
                combined[key] = case
    assert set(combined)==set(raw) and len(raw)==160
    return [combined[k] for k in sorted(raw)],files,cost


def score(rows):
    original = [r for r in rows if r['previous']['seed']<162600]
    new = [r for r in rows if r['previous']['seed']>=162600]
    groups = dict(all=rows,original=original,changed=new)
    groups.update({k:[r for r in rows if r['previous']['kind']==k] for k in sim.fresh.KINDS})
    modes = ('both','full','coincident','raw_coincident','research','ready','fixed')
    return {label:{mode:ref.compare(items,mode) for mode in modes} for label,items in groups.items()}


def main():
    rows,files,cost = load()
    stats = score(rows)
    for group,by_method in stats.items():
        for mode,d in by_method.items():
            if group=='all' or mode in ('both','coincident'):
                print(group,mode,d['previous']['n'],d['earlier']['n'],d['earlier']['remaining'])
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,cpu=cost+process_time(),pins={
            str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in files}),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
