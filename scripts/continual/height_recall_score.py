"""CL403. Report gains and displacements for a changed stand separately."""
from pathlib import Path
import numpy as np
from . import height_recall as study,rally_losses as bands,reach_window_capture as low
from .height_recall import ROOT,ROLES,cuts,job,digest,_read,_write


def summarize(rows):
    def describe(k):
        results = [r[k] for r in rows]
        def contrast(name):
            delta = [int(bool(v['side']))-int(bool(r[name]['side'])) for r,v in zip(rows,results,strict=True)]
            def ids(sign):
                return [[r['id'],r['leg']] for r,a in zip(rows,delta,strict=True) if a==sign]
            return dict(saved=ids(1),lost=ids(-1))
        return dict(n=len(rows),legal=sum(bool(v['side']) for v in results),
                   stable=sum(v['stable'] for v in results),hit=sum(v['hit'] for v in results),
                   original=contrast('original'),raw=contrast('raw'))
    return {k:describe(k) for k in ('original',*ROLES)}


def assess(groups,common):
    def test(k):
        return all(g['later'][k]['legal']>g['later']['original']['legal'] and
             g['later'][k]['stable']>g['later']['original']['stable'] and
             len(g['opening'][k]['original']['lost'])<=1 for g in groups)
    def adapts(k):
        return common[k]['stable']>=2 and all(
             g['all'][k]['legal']>=g['all']['raw']['legal']+5 for g in groups)
    return dict(play=[k for k in ('raw','full','half') if test(k)],adapt=[k for k in ('full','half') if adapts(k)])


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(study.__file__),Path(bands.__file__),Path(bands.audit.audit.__file__),
             Path(bands.plane.__file__),Path(low.__file__),low.ROOT/'results.json'}
    shared = {r['id'] for r in _read(low.ROOT/'results.json')['rows'] if r['leg']==1}
    assert len(shared)==4
    player,shift,arm = job.motor.Motor(False),job.load_shift(),body.Arm()
    groups = []
    gaps = []
    cpu = branches = 0
    for panel in (0,1):
        rows = []
        for slot in (2*panel,2*panel+1):
            path = ROOT/f'case-{slot}.json.gz'
            files.add(path)
            d = _read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            cpu += d['cpu']
            gaps.append(d['gap'])
            for r,(_,p,t,j,req,h) in zip(d['rows'],cuts.cases(slot,files),strict=True):
                assert (r['id'],r['leg'])==(p['card']['id'],j)
                np.testing.assert_array_equal(study.issue(player,arm,shift,h,req),r['issued'])
                job.check(p,j,r['original'])
                sep = bands.audit.audit.separation(p,'table',p['placements']['delivered'][j]['near_bounce'])
                _,band = bands.projection(sep)
                rows.append(dict(id=r['id'],leg=j,low=band in ('low','both'),
                   original=r['original'],**dict(zip(ROLES,r['outcomes'],strict=True))))
                branches += r['branches']
        assert len(rows)==(81,70)[panel]
        groups.append(dict(all=summarize(rows),opening=summarize([r for r in rows if not r['leg']]),
            later=summarize([r for r in rows if r['leg']]),low=summarize([r for r in rows if r['leg'] and r['low']])))
    four = [r for r in rows if r['leg']==1 and r['id'] in shared]
    assert len(four)==4 and all(r['low'] for r in four)
    common = summarize(four)
    return dict(groups=groups,common=common,cpu=cpu,branches=branches,decision=assess(groups,common),
       gap=min(gaps),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print('original',*ROLES)
    for g in d['groups']:
        for k,v in g.items():
            print(k,[(u['legal'],u['stable'],u['hit'],len(u['original']['lost'])) for u in v.values()])
    print('common',[(u['legal'],u['stable'],u['hit']) for u in d['common'].values()])
    print(d['decision'],d['gap'],d['cpu'],d['branches'])
