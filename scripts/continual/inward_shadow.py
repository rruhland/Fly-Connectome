"""CL1102 post hoc. Distinguish forecast accuracy and changed rally histories."""
from pathlib import Path
from time import process_time

from . import inward_play_score as score
from .inward_play_score import fit,ROOT,ROLES,digest,_read,_write


def main():
    t = process_time()
    path = ROOT/'results.json'
    data = _read(path)
    files = {Path(__file__),path,Path(score.__file__),Path(fit.__file__),Path(fit.cam.__file__)}
    prior = fit.read(909,'carry',files)
    initial = fit.roll(prior,[fit.Online(),fit.Online()])[1]
    stats = {}
    for k,a in zip(ROLES,('logged','inward','inward_fixed','inward_cold'),strict=True):
        games = fit.read(1102,k,files)
        rows,_ = fit.roll(games,initial)
        names = ('logged','inward','inward_fixed','inward_cold')
        stats[k] = {name:fit.compare(rows,name) for name in names}
        assert abs(data['updates'][k]['after']['mae']-stats[k][a]['all']['mae'])<1.e-9
        print(k,[round(stats[k][name]['all']['mae'],4) for name in names])
    checks = {k:fit.screen(stats,'inward',k) for k in names if k!='inward'}
    d = dict(stats=stats,checks=checks,cpu=process_time()-t,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    _write(ROOT/'matched.json',d)
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
