"""CL872. Audit the fall veto from public marks independently for each strip model."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from . import local_contrast_panel as panel

ROOT = panel.ROOT
DATA = ROOT/'panel.json.gz'
METHODS = tuple(panel.study.METHODS)


def replay(row):
    motion = panel.study.release_identity
    for k,rec in row['roles'].items():
        locks = motion.Locks()
        actor = motion.Release()
        result = None
        for d in row['frames']:
            now,t = d['gate']['read'],d['gate']['stamp']
            assert t<=now
            lock = locks.observe(now,t,d['ball'],d['face'],d['wrist'])
            # A frame may be followed by another at the same control read.
            accepted = any(c['stamp']==t and c['verified'] for c in rec['candidates'])
            result = actor.observe(now,t,d['ball'],d['wrist'],lock,accepted)
            if accepted:
                break
        assert rec['first']==(result and result['original'])
        assert rec['checked']==(result and result['either'])
        assert all(c['allowed'] and c['clearance']>.1 and all(v is not None for v in c['shifts'])
                   for c in rec['candidates'] if c['verified'])
        if k=='original':
            assert rec['first']==next((d['gate']['read'] for d in row['frames'] if d['gate']['verified']),None)


def summary(rows,k,stage):
    def choice(r):
        return r['roles'][k][stage]
    def label(r):
        return f"{r['seed']}/{r['kind']}"
    yes = [r for r in rows if r['kind'] in panel.POS]
    no = [r for r in rows if r['kind'] in panel.NEG]
    false = [r for r in no if choice(r) is not None]
    timely = [label(r) for r in yes if choice(r) is not None and 0<=choice(r)<r['deadline']]
    return dict(positive=len(yes),negative=len(no),timely=timely,
                late=[label(r) for r in yes if choice(r) is not None and choice(r)>=r['deadline']],
                missed=[label(r) for r in yes if choice(r) is None],
                premature=[label(r) for r in yes if choice(r) is not None and choice(r)<0],
                false=[label(r) for r in false],categories=dict(Counter(r['kind'] for r in false)),
                twins=[label(r) for r in rows if r['kind']==panel.TWIN and choice(r) is not None])


def grade(data):
    for name,rows in data.items():
        for row in rows:
            replay(row)
    for seed in panel.SEEDS:
        block = {r['kind']:r for r in data['fresh'] if r['seed']==seed}
        assert set(block)==set((*panel.POS,*panel.NEG,panel.TWIN))
        a,b = block['drop'],block[panel.TWIN]
        assert all(a[k]==b[k] for k in ('digests','frames','roles'))
    scores = {name:{stage:{k:summary(rows,k,stage) for k in METHODS} for stage in ('first','checked')}
              for name,rows in data.items()}
    current = scores['fresh']['checked']
    candidate,ref = current['local'],current['original']
    new = sorted(set(candidate['false'])-set(ref['false']))
    lost = sorted(set(ref['timely'])-set(candidate['timely']))
    wins = sorted(set(candidate['timely'])-set(ref['timely']))
    restored = [r['seed'] for r in data['archive'] if r['seed'] in (86907,86914,86915,86928)
                and r['roles']['local']['checked'] is not None and r['roles']['local']['checked']<r['deadline']]
    passed = (bool(restored) and not new and not lost and not candidate['premature'] and
              all(len(candidate['timely'])>len(v['timely']) for k,v in current.items() if k!='local'))
    return dict(scores=scores,wins=wins,lost=lost,new=new,restored=restored,passed=passed)


def main():
    d = grade(panel.sim.play.read(DATA))
    for name,b in d['scores'].items():
        for stage,c in b.items():
            print(name,stage,{k:[len(v[t]) for t in ('timely','late','missed','false','twins')]
                              for k,v in c.items()})
    print({k:v for k,v in d.items() if k!='scores'})
    paths = [Path(__file__),Path(panel.__file__),Path(panel.study.__file__),DATA,ROOT/'PROTOCOL.md',panel.host.CAL,
             Path(panel.study.separation.__file__),Path(panel.study.release_identity.__file__),
             *[s.path(g) for s in (panel.prior,panel.prior.donor) for g in range(4)]]
    d['hashes'] = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
