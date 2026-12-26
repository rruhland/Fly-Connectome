"""CL1475. Post hoc public command check on delayed losses, no new simulation."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import intercept_memory as decoder, queued_motion as motion, queued_motion_trials as trial


def audit(doc):
    root = trial.ROOT.parent
    limits_path = root/'cl242_recall_games/motor.npz'
    assert trial.digest(limits_path) == 'ff4ed5f68adbe43845c30b1aa7c7c8a18c15aeee90ec2e0f5995b3d6f8793b6b'
    for k, v in doc['pins'].items():
        assert trial.digest(k) == v
    with np.load(limits_path) as store:
        limits = store['limits'][:, :5]
    prior = root/'cl908_intercept_memory'
    examples, old = [], {}
    for j in range(4):
        with np.load(prior/f'train-{j}.npz') as store:
            examples.append((store['keys'],store['coordinates']))
        with gzip.open(prior/f'case-{j}.json.gz') as file:
            old.update({(r['id'],r['leg']):r['integrated'] for r in json.load(file)['rows']})
    keys, codes = map(np.vstack,zip(*examples,strict=True))
    with gzip.open(root/'cl486_live_revision/online/live-0.json.gz') as file:
        games = json.load(file)['games']
    outcomes = []
    for row in doc['rows']['2']:
        g = games[row['game']]
        r = g['requests'][row['leg']]
        p, = g['points']
        assert p['card']['id'] == row['id']
        ref = np.array(p['obs'][r['tick']][3])
        forecast = np.array(r['choice']['f'])
        idx, weight = decoder.address(keys,forecast)
        code = weight@codes[idx]
        rates = decoder.decode(code,r['clock'],ref,limits)
        previous = old[row['id'],row['leg']]
        native, catch = row['arms']['native'], row['arms']['catch']
        assert trial.sha256(rates.tobytes()).hexdigest() == previous['stamp']
        target = motion.references(ref,rates,limits)
        controller = trial.Policy('catch',2,None,limits,r['clock'],ref,rates)
        # The direct catch-up rule does not read the encoder. Reconstruct only
        # within exchanges actually run. There is no extrapolated movement.
        actual = [ref]
        for t in range(catch['steps']):
            applied = controller(t,None,actual[-1])
            actual.append(np.clip(actual[-1]+limits[0]*applied,limits[1],limits[2]))
        assert trial.sha256(np.array(controller.issued).tobytes()).hexdigest()==catch['sent']
        mismatch = np.flatnonzero(np.max(abs(target[:len(actual)]-actual),axis=1)>1.e-10)
        restored = int(mismatch[-1]+1) if len(mismatch) else 0
        deadline = max(7.,float(r['clock']+code[10]))
        outcomes.append(dict(id=row['id'],leg=row['leg'],lost=bool(native['legal'] and not catch['legal']),
                             hit=catch['contact'],before_all_heights=all(previous['wins']),
                             restored=restored if restored<len(actual) else None,deadline=deadline))
    return outcomes, limits_path


def main():
    start = process_time()
    path = trial.ROOT/'results.json'
    doc = json.loads(path.read_text())
    outcomes, limits = audit(doc)
    doc['reference_audit'] = outcomes
    for f in (limits,Path(__file__),Path(decoder.__file__),Path(decoder.align.__code__.co_filename),
              Path(decoder.ramp.__code__.co_filename)):
        doc['pins'][str(f.resolve().relative_to(Path.cwd()))] = trial.digest(f)
    doc['audit_cpu'] = process_time()-start
    path.write_text(json.dumps(doc,allow_nan=False,separators=(',',':'))+'\n')
    for group in [outcomes, [r for r in outcomes if r['lost']]]:
        completed = [r for r in group if r['restored'] is not None]
        print('total, restored, contacts, prior five-height', len(group),len(completed),
              sum(r['hit'] for r in group),sum(r['before_all_heights'] for r in group))
        print('ticks to restore',np.percentile([r['restored'] for r in completed],[0,50,100]))
        print('lead',np.percentile([r['deadline']-r['restored'] for r in completed],[0,50,100]))
    print('audit CPU',doc['audit_cpu'])


if __name__=='__main__':
    main()
