"""Check and aggregate the independent TT957 and TT958 native reissues."""
from pathlib import Path
from shutil import copyfile
from . import tt935_mixed_transfer as U,tt958_live_edits as E
from .tt4_transfer_trial import _read,_write,_hash

F = E.B
ROOT = Path('artifacts/tt960_practice_audit')
RUNNER = Path(__file__).with_name('tt960_reissue.py')


def results(mod,role,collect=False):
    s = _read(mod.ROOT/f'{role}.json')
    files,proofs,earned = {},[],[]
    assert s['protocol']==_hash(mod.PLAN)
    for i,h in enumerate(s['files']):
        f = mod.ROOT/f'{role}-{i:02}.json.gz'
        assert h==_hash(f)
        g = _read(f)
        U.G.check_families(g)
        count = 0
        for j,pt in enumerate(g['points']):
            name = f'{role}-{i:02}-{j:02}.json.gz'
            fn = ROOT/name
            if collect and not fn.exists():
                copyfile(Path('/tmp/pre960')/name,fn)
            z = _read(fn)
            assert z['source']==h and z['runner']==_hash(RUNNER)
            files[name] = _hash(fn)
            v = z['native']
            count = U.A.witness.validate_record(v,pt,count)['closing']
            assert v['clearance']['clear'] and not v['clearance']['penetration_samples']
            proofs.append(v)
            for r,c in zip(z['receipts'],pt['credit'],strict=True):
                assert r['legal']==c['legal']
                if r['leg']:
                    earned.append(r)
        assert count==g['returns']
    total = sum(r['stats']['near'] for r in proofs)
    replies = sum(r['stats']['answered'] for r in proofs)
    assert total==s['stats']['total'] and replies==len(earned)==s['coverage']['answered']
    return dict(files=files,paid=total,replies=replies,
        high=sum(r['high_patch'] is not None for r in earned),
        high_paid=sum(r['high_patch'] is not None and r['legal'] for r in earned),
        distinct=len({tuple(c) for r in earned for c in r['independent_cells']}),
        samples=sum(r['clearance']['native_steps_and_final'] for r in proofs),
        nearest=min(r['clearance']['nearest']['signed_m'] for r in proofs),
        cpu=sum(r['court_reissue_cpu_s'] for r in proofs))


def compare():
    arrival = E.V.H.K.B.W.A.receipts.arrival
    cases = []
    for c in _read(E.ROOT/'summary.json')['changes']:
        i,j,k = c['i'],c['j'],c['k']
        match = []
        for mod,role in [(F,'early'),(E,'edit')]:
            pt = _read(mod.ROOT/f'{role}-{i:02}.json.gz')['points'][j]
            match.append(arrival(pt['events'],pt['placements']['delivered'][k]))
        assert match[0]==match[1]
        cases.append(dict(c=c,receipt=match[0]))
    return cases


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = dict(runner=_hash(RUNNER),auditor=_hash(Path(__file__)),paired=compare())
    for mod,role in [(F,'early'),(E,'edit')]:
        s[role] = results(mod,role,True)
        print(role,{k:v for k,v in s[role].items() if k!='files'})
    _write(ROOT/'summary.json',s)
