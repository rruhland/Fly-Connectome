"""Historical paired starts with public player regeneration and native replay."""
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == '__main__':
    sys.setrecursionlimit(4000)

from . import tt1850_net_fallback as partner, tt1745_live_impulses as I
from . import tt1543_late_response as Q, tt1703_live_elbow as J
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1851_net_games')
L, H, W = Q.L, Q.H, partner.D.W
CASES = [(I.ROOT/'prior', 'prior', 3, I), (Q.ROOT, 'fixed', 7, Q),
         (I.ROOT/'prior', 'prior', 9, I), (J.ROOT, 'fixed', 9, J),
         (I.ROOT/'prior', 'prior', 8, I)]


def cases():
    for src, role, index, experiment in CASES:
        file = src / f'{role}-{index:02}.json.gz'
        yield file, role, index, experiment, ROOT / str(_read(file)['points'][0]['card']['id'])


def design():
    ROOT.mkdir()
    for src, role, index, experiment, folder in cases():
        g = _read(src)
        source = src.parent/'protocol.json'
        assert _hash(src) == _read(src.parent/f'{role}.json')['files'][index]
        assert g['protocol'] == _hash(source) and g['complete']
        p = _read(source)
        files = [Path(m.__file__) for m in (partner, partner.D, experiment, L, H, W)]
        files += [Path(__file__), source, src, src.parent/f'{role}.json']
        p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
        assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
        p.update(indices=[index], roles=[role], start=g['start'], source=str(src),
                 method='One complete historical development game from the recorded starting '
                 'memory. Same opening and direct player with online learning, replacing only '
                 'the physical partner by TT1850. First two cases are TT1810 design misses, '
                 'next two are answered net clips, last is a five-return ordinary control. '
                 'Require exact native and public command replay, both new legal replies '
                 'with timed support, preservation of earlier awards, unchanged control '
                 'events, commands and placements. No reliability or qualification claim.',
                 gate='Both matched recoveries, all protected games unchanged.')
        folder.mkdir()
        _write(folder/'protocol.json',p)


def run(slot):
    C = H.G.S.C
    C.worker([int(slot)])
    for src, role, index, experiment, folder in cases():
        print(folder, flush=True)
        with (patch.object(C, 'worker', lambda slots: None),
              patch.object(H.H, 'S', partner),
              patch.multiple(H, ROOT=folder, PLAN=folder/'protocol.json', INDICES=[index],
                             Select=experiment.Select),
              patch.multiple(L.Y, Player=L.Player, verify=L.verify) if role=='fixed' else nullcontext()):
            H.run(role, int(slot))


def replay():
    C = H.G.S.C
    ready = _read(C.NEAR.source.PLAN)['ready']
    rows = []
    with (C.speed.fast_court(), W.W.court(ready) as (a,_), H.T.course(a),
          partner.enabled(a), C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        for src,role,index,experiment,folder in cases():
            f = folder/src.name
            print(folder, flush=True)
            assert _hash(f) == _read(folder/f'{role}.json')['files'][0]
            g = _read(f)
            assert g['protocol'] == _hash(folder/'protocol.json')
            partner.check_game(g)
            count = 0
            for pt in g['points']:
                record = W.replay(a, pt, count)
                count = record['count']['closing']
                rows.append(dict(source=_hash(f), **record))
                _write(folder/'replay.json',rows[-len(g['points']):])
            assert count == g['returns'] and rows[-1]['count']['reason']=='arm_fault'


if __name__ == '__main__':
    for command in sys.argv[1:]:
        if command == 'run':
            run(1)
        else:
            globals()[command]()
