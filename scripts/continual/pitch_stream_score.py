"""CL1390. Compare timestamped stream proposals with CL1389 physical receipts."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time,process_time_ns
from unittest.mock import patch
import numpy as np
from . import pitch_stream as stream, ready_feedback_score as export, local_pitch as play

ROOT = Path('artifacts/cl1390_pitch_stream')


def compare(r,row):
    first = next((t['obs']['now'] for t in r['trace'] if t['started']),None)
    proposal = {round(x['ms'],4):x for x in row['proposals']}
    targets = before = bounded = common = clipped = 0
    diff = []
    u = np.array(r['prefix']['origin'][1:4])/stream.STEP
    for t in r['trace']:
        issued = np.array(t['issued'][1:4])/stream.STEP
        n = t['choice']
        if n is not None:
            targets += 1
            x = proposal.get(round(1000*(t['obs']['now']-first),4))
            if x is not None:
                common += 1
                assert np.array_equal(issued-u,x['issued'])
                trial = u+x['delta']
                limit = np.clip(trial,-34,34)
                before += int(np.array_equal(trial,issued))
                bounded += int(np.array_equal(limit,issued))
                clipped += int(not np.array_equal(trial,limit))
                if not np.array_equal(limit,issued):
                    diff.append(dict(i=t['i'],h=x['h'],target=n['h'],estimate=x['ratio'],used=n['ratio']))
        u = issued
    return dict(seed=r['seed'],active=int(first is not None),targets=targets,proposed=len(proposal),
                common=common,exact=before,bounded=bounded,clipped=clipped,excluded=row.get('excluded',0),
                difference=diff)


def evaluate(source):
    output = {}
    for name in ('local','frozen'):
        detail,us = [],[]
        original = stream.Attempt.observe
        def timed(*args,**kwargs):
            t = process_time_ns()
            result = original(*args,**kwargs)
            elapsed = (process_time_ns()-t)/1000.
            if result is not None and result['state']=='proposal':
                us.append(elapsed)
            return result
        for g in range(4):
            with gzip.open(source/name/f'part-{g}.json.gz') as f:
                rows = json.load(f)
            records = [export.convert(r) for r in rows]
            session = stream.Session(learn=name=='local')
            restart = None
            for j,(r,data) in enumerate(zip(rows,records,strict=True)):
                if j==4:
                    restart = stream.Session(json.loads(json.dumps(session.arm.save())),learn=name=='local')
                with patch.object(stream.Attempt,'observe',timed):
                    row = session.replay(data)
                if restart:
                    assert restart.replay(data)==row and restart.arm.save()==session.arm.save()
                if j==8:
                    assert row['state']=='inactive'
                detail.append(compare(r,row))
        totals = {k:sum(r[k] for r in detail) for k in detail[0] if k not in ('seed','difference')}
        output[name] = dict(rows=detail,totals=totals,proposal_us=np.percentile(us,[50,95,99]).tolist())
        print(name,totals,output[name]['proposal_us'])
    return output


def main():
    t = process_time()
    source = play.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(stream.__file__),source,
             *map(Path,json.loads(source.read_text())['pins'])}
    out = evaluate(play.ROOT)
    result = dict(results=out,cpu=process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
