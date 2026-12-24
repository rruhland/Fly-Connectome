"""CL929. Recheck baseline at every perturbation and grade command smoothness."""
from pathlib import Path
from time import process_time
import numpy as np

from . import first_move_score as compare, joint_pace_trials as job
from .joint_pace_trials import ROOT, load, ROLES
from .first_move_score import digest, worker


def grade(rows):
    result = compare.grade(rows)
    valid = [r for r in rows if r['match']]
    motion = {}
    for i, name in enumerate(ROLES):
        motion[name] = dict(peak=float(np.mean([r['peak'][i] for r in valid])),
                            energy=float(np.mean([r['energy'][i] for r in valid])))
    result['motion'] = motion
    result['direct'] &= motion['carry']['energy'] <= 1.1*motion['original']['energy']
    result['teacher'] = result['summary']['active']['teacher']['stable_saved'] >= 3
    return result


def read(files):
    cost = 0.
    rows = []
    for i in range(4):
        data = load(ROOT/f'case-{i}.json.gz', files)
        earlier = load(compare.ROOT/f'case-{i}.json.gz', files)
        for a, b in zip(data['rows'], earlier['rows'], strict=True):
            assert all(a[k] == b[k] for k in ('id', 'leg', 'lead', 'match', 'active', 'offset'))
            for k in ('wins', 'contacts'):
                assert [x[0] for x in a[k]] == [x[0] for x in b[k]]
        cost += data['cpu']
        rows.extend(data['rows'])
    assert len(rows) == len({(r['id'], r['leg']) for r in rows}) == 113
    return rows, cost


def main():
    start = process_time()
    files = {Path(__file__), Path(job.__file__), Path(compare.__file__)}
    rows, cost = read(files)
    result = grade(rows)
    for name in ROLES:
        print(name, result['summary']['all'][name], result['motion'][name])
    print('active teacher', result['summary']['active']['teacher'])
    worker._write(ROOT/'results.json', dict(**result, cpu=cost+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
