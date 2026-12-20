"""CL678. Compare each weighting against recorded practice and full history."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import practice_weight as job,game_transfer_score as proof
from .practice_weight import FIXTURES,ROOT,ROLES,worker,digest,prior,ARCHIVE
from .game_transfer_score import audit


def compare(rows,a,b):
    return proof.compare([dict(test=r[a],practice=r[b]) for r in rows],'test')


def summary(rows):
    scores = {k:[r[k]['flights'] for r in rows] for k in ('practice','full',*ROLES)}
    totals = {k:sum(v) for k,v in scores.items()}
    tests = {}
    for k in ('counted','equal'):
        gain = compare(rows,k,'full')
        tests[k] = dict(repair=gain['passed'] and totals[k]>=totals['practice'],
                        versus_full=gain,versus_practice=compare(rows,k,'practice'))
    tests.update(success=compare(rows,'success','miss'),miss=compare(rows,'miss','success'))
    return dict(scores=scores,totals=totals,tests=tests)


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(proof.__file__),Path(proof.proof.__file__),
             Path(proof.proof.proof.__file__),ARCHIVE/'results.json'}
    banks = job.checkpoints(files)
    history = worker._read(ARCHIVE/'results.json')
    assert all(digest(k)==v for k,v in history['pins'].items())
    cpu = 0.
    rows = []
    for name,fixture in FIXTURES.items():
        for i in range(4):
            saved = history['rows'][len(rows)]
            assert saved['camera']==name and saved['index']==i
            row = dict(camera=name,index=i,practice=saved['practice'],full=saved['full'])
            paths = [fixture.ROOT/f'aligned-{i}.json.gz',*[ARCHIVE/name/f'{k}-{i}.json.gz' for k in ('practice','full')]]
            files.update(paths)
            (aligned,_),(practice,p),(full,f) = map(audit.check.audit.load,paths)
            assert (p[0],f[0])==(row['practice']['flights'],row['full']['flights'])
            for role in ROLES:
                def build(bank,view,k,make,*args):
                    assert k==role
                    return prior.build(bank,view,'online',make,*args)
                with patch.object(audit,'ROOT',ROOT/name),patch.object(audit.job,'build',build),patch.object(
                        audit.check,'inspect',proof.proof.inspect):
                    _,v,d = audit.replay(i,role,banks[role],files)
                cpu += d['cpu']
                row[role] = v
                assert all(d[k]==practice[k] for k in ('profile_sha256','rig','case','twist','release_index',
                                                        'release','condition','survey'))
                for k,other in [('stationary',aligned),('practice',practice),('full',full)]:
                    audit.check.audit.inputs(other,d)
                    v['vs_'+k] = audit.grader.verify.contrast(d,other)
                if v['before_contact']:
                    a,b = audit.readings(d),audit.readings(aligned)
                    n = min(len(a),len(b))
                    first = next(e['time'] for e in aligned['record']['tape']['events'] if e['kind']=='contact')
                    contact = min(v['first_contact_s'],first)
                    v['timing'] = audit.margin.timing(a[:n],b[:n],audit.source.job.clock(v['motion']),int(contact*1.e9))
            rows.append(row)
    results = summary(rows)
    print(results)
    worker._write(ROOT/'results.json',dict(rows=rows,**results,cpu=cpu+process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
