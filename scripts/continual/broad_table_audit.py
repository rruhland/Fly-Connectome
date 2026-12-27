"""CL1769. Check restoration on identical opportunities without simulator imports."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path('artifacts/cl1769_broad_table')
DATA = ROOT/'challenge.json.gz'
REPORT = ROOT/'checks.json'
STOCK = ROOT.parent/'cl1609_split_pace/trials.json.gz'
PINS = {
    DATA: 'c46a25a5353726c557e25e5e5bf45d6c71cdc93172bf7106491c603f4d8dcf81',
    STOCK: 'a61341c71c3e5d907029d01b38ed94b375276fea48d3d5ec764a7df7262c3a2f',
    REPORT: 'a56b2701260356777463ef714f1ae852b2416a92e095bee79e7b8efea556a499',
    ROOT/'RETENTION.md': '1868784b544c060393be4ba48986874d81fb30fd2675edff1d792a9a57776394',
}


def compare(rows, stock, i, raw_id):
    gained, lost, rescued, displaced = [], [], [], []
    touched = hits = legal = stable = changed = 0
    for r, old in zip(rows, stock, strict=True):
        assert all(r[k] == old[k] for k in ('panel', 'id', 'leg', 'lead', 'game'))
        action = r['outcomes'][r['ids'][i]]
        changed += action['u'] != r['outcomes'][r['ids'][raw_id]]['u']
        ref = [w[2] for w in old['wins']]
        uid = [r['id'], r['leg']]
        hits += action['hit']
        legal += action['legal']
        robust = action['legal'] and all(action['shifts'])
        stable += robust
        if ref[0] != action['legal']:
            (lost if ref[0] else gained).append(uid)
            if not ref[0] and old['hit'][2]:
                touched += 1
        if all(ref) != robust:
            (displaced if all(ref) else rescued).append(uid)
    return dict(hit=hits, legal=legal, stable=stable, changed=changed, gained=gained,
                lost=lost, stable_gains=rescued, stable_losses=displaced,
                prior_contact_faults=touched, prior_misses=len(gained)-touched)


def main():
    assert all(sha256(path.read_bytes()).hexdigest() == h for path, h in PINS.items())
    with gzip.open(DATA) as f:
        trials = json.load(f)
    with gzip.open(STOCK) as f:
        stock = json.load(f)['rows']
    reference = json.loads(REPORT.read_bytes())
    raw = trials['roles'].index('raw')
    results = {}
    for mode in ('original', 'alternating'):
        rows = [r for r in trials['rows'] if r['group'] == mode]
        assert len(rows) == len(stock) == 228
        batch = {}
        for i, name in enumerate(trials['roles']):
            batch[name] = out = compare(rows, stock, i, raw)
            summary = reference[mode]['all']['roles'][name]
            assert all(out[k] == summary[k] for k in ('hit', 'legal', 'stable'))
            assert out['changed'] == summary['changes']
        results[mode] = batch
        print(mode, batch['raw'])
    code = Path(__file__).resolve().relative_to(Path.cwd())
    results['pins'] = {str(p): h for p, h in PINS.items()}
    results['pins'][str(code)] = sha256(code.read_bytes()).hexdigest()
    with (ROOT/'retention.json').open('x') as stream:
        json.dump(results, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
