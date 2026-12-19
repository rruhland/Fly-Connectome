"""CL615 exploratory appendix. Join native intervention coverage by original decision."""
from pathlib import Path
import json
from hashlib import sha256

ART = Path('artifacts')
ROOT = ART/'cl615_swing_sync'


def report():
    files = {Path(__file__)}
    def load(n):
        f, = ART.glob(f'cl{n}_*/results.json')
        files.add(f)
        d = json.loads(f.read_text())
        assert all(sha256(Path(k).read_bytes()).hexdigest()==v for k,v in d['pins'].items())
        return d['rows']
    losses = {(r['id'],r['leg']) for r in load(510) if not r['won']}
    assert len(losses)==len(set(i for i,_ in losses))==24
    def index(n):
        rows = load(n)
        assert len(rows)==93
        selected = {(r.get('id',r.get('launch')),r['leg']):r for r in rows}
        assert len(selected)==len(rows) and losses<=selected.keys()
        return selected
    motion = {k:index(n) for k,n in [('rebound',515),('omit',614),('timing',615)]}
    rotation = index(590)
    search = {r['id']:r for r in load(513)}
    disk = {r['id']:r['nominal'] for r in load(565)}
    disk.update({r['id']:r for r in load(566)})
    assert set(search)==set(disk)=={i for i,_ in losses}
    rows = []
    for key in sorted(losses):
        uid,leg = key
        hit = motion['rebound'][key]['contact']
        flags = {}
        def record(name,y,s):
            assert not s or y
            flags[name] = int(y)+int(s)
        for name,source in motion.items():
            r = source[key]
            assert not r['legal'][0]
            if 'hit' in r:
                assert r['hit'][0]==hit
            record(name,any(r['legal']),any(r['stable']))
        a = rotation[key]['award']
        assert not a[0][0]
        record('rotation',any(v[0] for v in a),any(all(v[:3]) for v in a))
        record('sampling',search[uid]['legal'][0]>0,search[uid]['common']>0)
        record('disk',disk[uid]['legal'][0]>0,disk[uid]['stable']>0)
        flags['simple'] = max(flags[k] for k in ('rebound','rotation','omit','timing'))
        flags['teacher'] = max(flags['sampling'],flags['disk'])
        flags['any'] = max(flags.values())
        rows.append(dict(id=uid,leg=leg,hit=hit,flags=flags))
    summary = {k:[sum(r['flags'][k]>=i for r in rows) for i in (1,2)] for k in flags}
    print(summary)
    for r in rows:
        if r['flags']['any']<2 or r['flags']['simple']>r['flags']['teacher']:
            print(r['id'],r['leg'],r['hit'],list(r['flags'].values()))
    data = dict(summary=summary,rows=rows,pins={str(p.resolve().relative_to(Path.cwd())):
                sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'coverage.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    report()
