"""CL1415. Paired scoring of the information preserved in Ready exports."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import tilt_record as reader, fixed_handle as fixed, flight_persistence_score as ref
from . import ready_feedback_score as export

ROOT = Path('artifacts/cl1415_tilt_record')
WIDTHS = (.032,.056,.080)


def compare(path):
    model = json.loads(ref.player.play.pivot.SOURCE.read_text())['model']
    rows = ref.previous.score.verify.sim.play.read(path)[:8]
    seen = []
    session = reader.Session()
    full,initial = reader.memory.Memory(),reader.memory.Memory()
    for j,r in enumerate(rows):
        d = export.convert(r)
        base = ref.views.forecast(rows[:j],dict(r,role='anchor'),model)['estimate'] if j else r['estimate']
        cold = rows[0]['estimate']
        value = full.read(base)[0]
        once = initial.read(cold)[0]
        before = session.memory.read(0.)[0]-(session.home or 0.)
        replay = session.replay(d)
        estimates = [value,once,before]
        q = r['observed_pitch']
        o = sum(r['prefix']['origin'])
        true = r['lesson']['adjusted']
        target = None if true is None else true-(o if q is None else q)
        out = dict(seed=r['seed'],j=j,pose=q,expected=true,estimates=estimates,original=r['estimate'],
                   target=target,replay=replay)
        if d['active'] is not None:
            widths = [reader.observe(d,w) for w in WIDTHS]
            item = widths[1]
            assert abs(item['origin']-o)<1.e-7
            full.learn(base,item,item['pose'],[o])
            initial.learn(cold,item,item['pose'],[o])
            if item['adjusted'] is not None:
                label = item['adjusted']-(o if item['pose'] is None else item['pose'])
                assert abs(replay['observed']-session.home-label)<1.e-8
                out['recovered'] = label
            out['fit'] = item
            out['widths'] = [a['adjusted'] for a in widths]
        seen.append(out)
    return seen


def metrics(rows):
    def diff(a,b):
        z = np.abs(np.subtract(a,b))
        return dict(n=len(z),mean=z.mean(0).tolist(),maximum=z.max(0).tolist(),
                    exact=(z<1.e-6).sum(0).tolist())
    known = [x for x in rows if 'fit' in x]
    arc = [x for x in known if 'recovered' in x and x['target'] is not None]
    pose = [x for x in known if x['fit']['pose'] is not None and x['pose'] is not None]
    later = [x for x in rows if x['j']>0 and x['replay']['state']!='inactive']
    return dict(active=len(known),lessons=len(arc),full=sum(x['fit']['full'] for x in arc),
                missed=[x['seed'] for x in rows if x['target'] is not None and 'recovered' not in x],
                extra=[x['seed'] for x in rows if x['target'] is None and 'recovered' in x],
                pose=diff([x['pose'] for x in pose],[x['fit']['pose'] for x in pose]),
                widths=diff([[x['expected']] for x in arc],[x['widths'] for x in arc]),
                correction=diff([x['target'] for x in arc],[x['recovered'] for x in arc]),
                missing_pose=sum(x['fit']['pose'] is None for x in arc),
                preparation=diff([[x['original']] for x in later],[x['estimates'] for x in later]))


def main():
    t = process_time()
    src = fixed.learner.ROOT/'results.json'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),reader.SLOPE,reader.stream.base.MODEL,
             *(Path(m.__file__) for m in (reader,reader.stream,reader.report,reader.memory,reader.report.optics,
               reader.report.future,reader.stream.base,fixed,ref,export,export.source,export.source.source)),
             *map(Path,json.loads(src.read_text())['pins'])}
    data = {}
    for k,path in [('earlier',fixed.learner.ROOT),('new',fixed.ROOT)]:
        paths = [path/p/'local'/f'part-{g}.json.gz' for p in
                 (fixed.learner.PANELS if k=='earlier' else ['posterior']) for g in range(4)]
        files.update(paths)
        rows = sum(map(compare,paths),[])
        data[k] = dict(rows=rows,metrics=metrics(rows))
        print(k,data[k]['metrics'])
    result = dict(data=data,widths=WIDTHS,cpu=process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
