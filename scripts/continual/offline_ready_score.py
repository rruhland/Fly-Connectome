"""CL1218. Verify resumed optical and motion diagnostics on published logs."""
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import process_time

from . import offline_ready as app

ROOT = Path('artifacts/cl1218_offline_ready')


def segment(raw,low,high):
    reader = csv.DictReader(StringIO(raw))
    out = StringIO()
    writer = csv.DictWriter(out,reader.fieldnames)
    writer.writeheader()
    writer.writerows(r for r in reader if low<=int(r['id'])<=high)
    return out.getvalue()


def main():
    start = process_time()
    baseline = ROOT.parent/'cl1203_setup_review/results.json'
    clock = json.loads(app.PRIOR.read_text())
    files = {Path(__file__),Path(app.__file__),app.PRIOR,ROOT/'PROTOCOL.md',baseline,
             *map(Path,clock['pins']),*map(Path,json.loads(baseline.read_text())['pins'])}
    camera = subprocess.check_output(['git','show',app.eye.return_track.DESK],text=True)
    motor = app.setup.tool.logs.recorded()
    for source,raw in [(app.eye.return_track.DESK,camera),(app.setup.tool.logs.SOURCE,motor)]:
        assert sha256(raw.encode()).hexdigest()==clock['inputs'][source]
    with TemporaryDirectory() as temp:
        root = Path(temp)
        def take(lo,hi,before,after,new=False):
            (root/'readings.csv').write_text(segment(motor,lo,hi))
            if hi>=51:
                (root/'optical.csv').write_text(segment(camera,lo,hi))
            return app.review(root,root/before if before else None,root/after,new)
        take(41,50,None,'initial')
        full = take(51,58,'initial','full')
        a = take(51,54,'initial','half')
        b = take(55,58,'half','split')
        reset = take(55,58,'half','changed',True)
        for k in ('camera','motion'):
            assert a[k]['rows']+b[k]['rows']==full[k]['rows']
        assert (root/'full').read_bytes()==(root/'split').read_bytes()
        assert reset['motion']==b['motion']
        first = reset['camera']['rows'][0]
        assert first['prior']==first['rise_prior']==0 and first['early']==first['frozen']
        assert reset['camera']['lessons']==4
        for r,ref in zip(full['camera']['rows'],clock['panels']['desk-0']['records'],strict=True):
            assert ref['seed']==r['id'] and r['observed']==ref['second']
            for field,model in [('early','response'),('frozen','frozen')]:
                assert abs(r[field]-ref['issued']['values'][model]['second'])<1e-9
            assert abs(r['revised']-ref['rise'])<1e-9
        grade = full['motion']['corrected']['all']
        assert abs(grade['mae']-.07079)<.000005 and grade['correct']==2 and grade['false']==1
        result = dict(camera=full['camera'],motion=grade,restarted=True,changed=reset['camera']['errors'],
                      inputs=clock['inputs'],cpu=process_time()-start,
                      pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
        (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
        print(full['camera']['errors'],grade['mae'],result['cpu'])


if __name__=='__main__':
    main()
