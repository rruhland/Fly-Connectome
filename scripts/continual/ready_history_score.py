"""CL1306. Compare archived and revised readers, including large camera delays."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

from . import lens_memory as trial,ready_history as updated,ready_feedback_score as check
from .lens_memory_score import sim

ROOT = Path('artifacts/cl1306_ready_history')


def package():
    old = check.ROOT
    parts = {'ready_feedback.py':Path(check.core.__file__),'ready_history.py':Path(updated.__file__),
             'model.json':check.core.MODEL,'START.md':ROOT/'START.md',
             **{f'example/{p.name}':p for p in sorted((old/'example').glob('*.json'))}}
    target = ROOT/'ready-history.zip'
    with ZipFile(target,'w') as z:
        for name,p in parts.items():
            entry = ZipInfo('ready-history/'+name)
            entry.external_attr = 0o100644 << 16
            z.writestr(entry,p.read_bytes(),compress_type=ZIP_DEFLATED)
    return [target,*parts.values()]


def evaluate(rows,reader,supplied):
    out = []
    for r in rows:
        if not r['offer']:
            session = reader.Replay()
        if supplied:
            session.delay = r['delay_ms']*.001
        result = session.drop(check.convert(r))
        out.append(dict(check.compare(r,result),skipped=result.get('skipped')))
    return dict(summary=check.summarize(out),rows=out)


def main():
    start = process_time()
    src = trial.ROOT/'results.json'
    files = {Path(__file__),src,ROOT/'PROTOCOL.md',*package(),*map(Path,json.loads(src.read_text())['pins'])}
    stats = {}
    for mode,paths in [('CL1296',[trial.prior.path(g) for g in range(4)]),
                       ('CL1305-online',[trial.path(i) for i in range(4)]),
                       ('CL1305-startup',[trial.path(i) for i in range(4,8)])]:
        rows = [r for p in paths for r in sim.play.read(p) if r['role']=='online' and r['level']]
        assert len(rows)==32
        stats[mode] = {}
        for label,reader in [('old',check.core),('revised',updated)]:
            for name in ('supplied','fixed'):
                test = evaluate(rows,reader,name=='supplied')
                stats[mode][label+'-'+name] = test
                v = test['summary']
                print(mode,label,name,v['matches'],v['full'],v['absent'],v['extra'],v['timing'],v['mae'],v['impact'])
    d = dict(stats=stats,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
