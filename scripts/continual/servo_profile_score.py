"""CL1314. Validate saved motion memory and test the cost of a changed body."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import numpy as np

from . import servo_profile as tool,ready_feedback_score as records
from . import servo_state,feedback_motion,cross_axis

ROOT = Path('artifacts/cl1314_servo_profile')


def bundle(raw):
    desk = tool.Profile()
    for _,tape in list(tool.logs.read(StringIO(raw)))[:10]:
        desk.replay(tape)
    saved = json.dumps(desk.save(),allow_nan=False).encode()
    target = ROOT/'motion-profile.zip'
    later = '\n'.join(row for row in raw.splitlines() if row.startswith('id,') or int(row.split(',')[0])>=51)+'\n'
    files = {'desk-early.json':saved,'later.csv':later.encode(),'motion/__init__.py':b'',
             'START.md':(ROOT/'START.md').read_bytes(),'motion/table.json':tool.PRIOR.read_bytes()}
    for m in (tool,servo_state,feedback_motion,cross_axis,tool.logs):
        p = Path(m.__file__)
        files['motion/'+p.name] = p.read_bytes()
    with ZipFile(target,'w') as z:
        for name,content in files.items():
            entry = ZipInfo('motion-profile/'+name)
            entry.external_attr = 0o100644 << 16
            z.writestr(entry,content,compress_type=ZIP_DEFLATED)
    return target,desk,saved,later


def score(rows):
    return {k:{label:float(np.vstack([r[k] for r in group]).mean()) for label,group in
            dict(first=rows[:1],later=rows[1:],restored=rows[-2:],all=rows).items()}
            for k in ('desk','table','reset')}


def main():
    start = process_time()
    raw = tool.logs.recorded()
    target,session,saved,later = bundle(raw)
    desk = tool.Profile(json.loads(saved))
    table = tool.Profile()
    measured = []
    for key,tape in tool.logs.read(StringIO(later)):
        p,y = desk.replay(tape)
        np.testing.assert_array_equal(p,session.replay(tape)[0])
        measured.append(dict(key=key,desk=abs(y-p),table=abs(y-table.replay(tape)[0]),
                             reset=abs(y-tool.Profile().replay(tape)[0])))
    assert session.save()==desk.save()
    src = ROOT.parent/'cl1313_servo_state/results.json'
    previous = json.loads(src.read_text())
    actual = score(measured)
    assert abs(actual['desk']['all']-previous['results']['desk']['scores']['adaptive']['all']['mae'])<1.e-12
    print(actual)
    pinned = ROOT.parent/'cl1306_ready_history/results.json'
    files = {src,pinned,Path(__file__),ROOT/'START.md',ROOT/'PROTOCOL.md',target,tool.PRIOR,Path(tool.__file__),
             *map(Path,previous['pins']),*map(Path,json.loads(pinned.read_text())['pins'])}
    sessions = []
    for g in range(4):
        f = ROOT.parent/f'cl1310_soft_turn/part-{g}.json.gz'
        files.add(f)
        with gzip.open(f) as stream:
            rows = [r for r in json.load(stream) if r['role']=='online' and r['level']]
        data = []
        desk = tool.Profile(json.loads(saved))
        table = tool.Profile()
        for r in rows:
            tape = tool.native(records.convert(r))
            if not tape:
                continue
            y = np.diff([t[2] for t in tape],axis=0)
            data.append(dict(key=r['seed'],desk=abs(y-desk.replay(tape)[0]),
                             table=abs(y-table.replay(tape)[0]),reset=abs(y-tool.Profile().replay(tape)[0])))
        sessions.append(data)
    result = [score(rows) for rows in sessions]
    for k in actual:
        print(k,{a:round(float(np.mean([r[k][a] for r in result])),5) for a in actual[k]})
    d = dict(actual=actual,sim=result,digest=sha256(raw.encode()).hexdigest(),cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
