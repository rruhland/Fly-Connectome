"""CL1348. Compare retrospective public height estimates and displaced wins."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time
from . import arc_crossing as arc, observed_power_score as old
from .observed_power_score import prior,report

ROOT = Path('artifacts/cl1348_arc_crossing')


def main():
    start = process_time()
    src = old.ROOT/'results.json'
    archive = json.loads(src.read_text())
    files = {Path(__file__),Path(arc.__file__),ROOT/'PROTOCOL.md',src,*map(Path,archive['pins'])}
    blobs = [subprocess.check_output(['git','show',p]) for p in (report.optics.DESK,report.arm.logs.SOURCE)]
    assert list(archive['blobs'].values())==[sha256(b).hexdigest() for b in blobs]
    real = list(arc.review(report.paired(*(StringIO(b.decode('utf-8-sig')) for b in blobs))))
    rows,stats = {},{}
    for name,folder in old.PANELS.items():
        obs = {}
        for g in range(4):
            with gzip.open(ROOT.parent/folder/'initial'/f'part-{g}.json.gz') as f:
                obs.update({r['seed']:arc.native(prior.simulated(r)) for r in json.load(f) if r['level'] is not None})
        rows[name] = [dict(r,view=obs[r['seed']]) for r in archive['rows'][name]]
        stats[name] = {d:old.metrics(rows[name],d,'rise_mm') for d in ('10','40','70','absolute')}
        print(name,stats[name]['40'],stats[name]['absolute'])
    contrasts = {}
    for label,delay in [('center','40'),('absolute','absolute')]:
        def compare(a,b):
            def convert(k):
                return [dict(r,view={'40':r['view'][delay]}) for r in rows[k]]
            return old.contrast(convert(a),convert(b))
        contrasts[label] = {k:compare(k,k+'_view') for k in ('old','new')}
        contrasts[label].update(motor=compare('new','old'),motor_view=compare('new_view','old_view'))
    result = dict(rows=rows,desk=real,stats=stats,contrasts=contrasts,blobs=archive['blobs'],
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(contrasts,result['cpu'])


if __name__=='__main__':
    main()
