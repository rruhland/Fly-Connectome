"""Measure deep receipts missed by the fixed receive-line diversity audit."""
from pathlib import Path
from math import degrees,atan2,dist
import sys
from . import tt1185_switch_audit as M, tt1543_late_response as F
from .tt4_transfer_trial import _read,_write,_hash
ROOT = Path('artifacts/tt1544_bounce_pressure')
PLAN = ROOT/'protocol.json'
SOURCES = {905:'tt905_confirmation',1366:'tt1366_spin_games',1451:'tt1451_sweep_games',
           1502:'tt1502_spinning_transfer',1507:'tt1507_new_target/target',1543:F.ROOT.name}
SCALES = dict(x=.24,depth=.25,pace=.90,angle=15.,rise=1.0)


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(M.__file__)]
    for src in SOURCES.values():
        paths.append(ROOT.parent/src/'protocol.json')
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        scales=SCALES,method='Compare successive actual bounces on each point, including '
        'those beyond the normal y=-1.10 receive line. Use lateral position and depth '
        'at near bounce, then forward speed, horizontal angle and upward velocity at '
        'first table separation. Retain original line audit separately. Report spin '
        'changes >=20 rad/s in vector norm and contact timing. Compare TT905 with '
        'five TT1366 prior panels, never pool modified games. Check the hypothesis '
        'suggested by TT1507 that deep receipts fail disproportionately. Show TT1543 '
        'separately. Descriptive, no causal claim.'))


def offers(p):
    last = None
    for d,r in zip(p['placements']['delivered'],M.offers(p),strict=True):
        b = d['near_bounce']
        s = next(e for e in p['events'] if e['time']>=b['time'] and e.get('collider')=='table'
                 and e['kind']=='separation')
        assert b['time']<=s['time']<=b['time']+.05
        vx,vy,vz = s['velocity']
        v = dict(x=b['ball'][0],depth=-b['ball'][1],pace=-vy,angle=degrees(atan2(vx,-vy)),rise=vz)
        row = dict(v=v,spin=s['spin'],paid=r['paid'],touch=r['touched'],line=r['v'] is not None,
                   timing=r['after_bounce'],multiple=False)
        if last:
            change = {k:abs(v[k]-last['v'][k]) for k in v}
            row.update(change=change,spin_change=dist(s['spin'],last['spin']),
                       multiple=sum(change[k]>=x for k,x in SCALES.items())>=2,
                       previous_multiple=last['multiple'])
            yield row
        last = row


def stats(rows):
    def grade(test):
        return M.grade([r for r in rows if test(r)])
    deep = [r for r in rows if r['v']['depth']>=1.1]
    return dict(earned=M.grade(rows),deep=M.grade(deep),deep_touches=sum(r['touch'] for r in deep),
        deep_timing=M.quant([r['timing'] for r in deep]),
        shallow=grade(lambda r:r['v']['depth']<1.1),no_line=grade(lambda r:not r['line']),
        multi=grade(lambda r:r['multiple']),repeated=grade(lambda r:r['multiple'] and r['previous_multiple']),
        changes={k:grade(lambda r:r['change'][k]>=v) for k,v in SCALES.items()},
        spin=grade(lambda r:r['spin_change']>=20),joint=grade(lambda r:r['spin_change']>=20 and r['multiple']),
        repeats=grade(lambda r:all(r['change'][k]<v for k,v in SCALES.items())),
        almost_same=grade(lambda r:all(r['change'][k]<v/4 for k,v in SCALES.items())),
        ranges={k:M.quant([r['v'][k] for r in rows]) for k in SCALES})


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    panels,files,total = {},{},[]
    for name,src in SOURCES.items():
        folder = ROOT.parent/src
        f = folder/('audit-carry.json' if name==905 else 'prior.json')
        s = _read(f)
        hashes = (s['result'] if name==905 else s)['files']
        files[str(f)] = _hash(f)
        rows = []
        for i,h in enumerate(hashes):
            path = folder/(('carry' if name==905 else 'prior')+f'-{i:02}.json.gz')
            assert _hash(path)==h
            g = _read(path)
            assert g['complete']
            for j,p in enumerate(g['points']):
                for k,r in enumerate(offers(p),1):
                    rows.append(dict(r,source=name,i=i,j=j,k=k))
        panels[str(name)] = stats(rows)
        if name!=905:
            total.extend(rows)
    assert len(total)==len({(r['source'],r['i'],r['j'],r['k']) for r in total})
    out = ROOT/'rapid.json.gz'
    _write(out,total)
    panels['rapid'] = stats(total)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,panels=panels,rapid=_hash(out)))
    for k,v in panels.items():
        print(k,v['earned'],v['deep'],v['no_line'],v['multi'],v['repeated'],v['spin'])


if __name__=='__main__':
    globals()[sys.argv[1]]()
