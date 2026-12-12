"""Six measured TT478 assignments for the two shared-mount hybrid players."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from . import tt1170_shared_streaks as T, tt1171_shared_witness as W
from . import tt1265_oblique as optics, tt1266_oblique_pilot as pilot
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1290_oblique_streaks')
PLAN = ROOT/'protocol.json'
LATEST = Path('artifacts/tt1255_early_transfer/protocol.json')
N, SEED = 6, 12901212
PLAYERS = {'oblique':optics.CameraPlayer, 'common134':T.shared.api.CameraPlayer}


def gate():
    s = _read(pilot.ROOT/'summary.json')
    assert s['protocol'] == _hash(pilot.PLAN)
    assert s['matched_sha256'] == _hash(pilot.ROOT/'matched.json.gz')
    data = {}
    for role in PLAYERS:
        scores = s['live']['scores'][role]
        assert scores == s['records'][role]['scores']
        data[role] = dict(position_mm=s['replay'][role]['position_mm'][0], total=sum(scores))
    assert data['oblique']['position_mm'] < data['common134']['position_mm']
    assert data['oblique']['total'] > data['common134']['total']
    return data


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    data = gate()
    base = T.checked()
    pins = dict(base['pins'])
    pins.update(_read(pilot.PLAN)['pins'])
    files = [Path(__file__), T.PLAN, pilot.PLAN, pilot.ROOT/'summary.json',
             pilot.ROOT/'matched.json.gz', LATEST, ROOT/'sources.json.gz']
    files += [Path(m.__file__) for m in (pilot,optics,W,W.witness,W.witness.old,
              W.review,W.W,W.J.audit,W.witness.old.local,T.shared.U,T.shared.D)]
    files += [Path('scripts/experimental')/name for name in (
        'tt1061_wrist_bounce.py','tt37_rebound.py','tt37_visual_inertia.py')]
    assert all(_hash(Path(f))==h for f,h in pins.items())
    with patch.multiple(T.allocator,ROOT=ROOT,SEED=SEED,N=N):
        deck,count,registry = T.allocator.allocate()
    _write(ROOT/'sources.json.gz',registry)
    hashes = set(deck['fingerprints'].values())
    assert len(hashes)==N+16 and len(deck['assessment'])==N
    for f in (T.PLAN, T.allocator.PLAN, T.race.PLAN, T.C.source.PLAN, LATEST):
        assert registry[str(f)]==_hash(f)
        assert hashes.isdisjoint(_read(f)['deck']['fingerprints'].values())
    assert all(a['exposure']==('compact' if i%2==0 else 'lateral')
               for i,a in enumerate(deck['assessment']))
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(deck=deck,allocator_files=count,seed=SEED,pins=pins,
        feed_sha256=base['feed_sha256'],roles=list(PLAYERS),prior_check=data,
        method='Prospective TT478 shared 134 degree wrist and left RGB, 30 Hz. '
        'Compare TT1265 oblique and TT1150 common134 on identical measured starts. '
        'Same TT1170 hardware, fixed orientation and motor, independent online '
        'memory through complete games. Public 60 Hz encoders, references and '
        'legal and fault events only. No serve credit or cap, preserve score '
        'through partner misses, terminate on received arm failure. TT1171 '
        'independent physical replay throughout, CAD and blade-assembly clearance '
        'on longest streak per player with first tie. No qualifications.',
        stop='For each player separately play six unless three or more zeros or '
        'median below two on first four. No changes between assignments.',
        comparison='Compare total, median, zeros and partner answers on common '
        'assignments and report every completed score. Seek both higher median '
        'and higher total with no extra zeros on the paired subset, full replay '
        'and no early stop for oblique. No further enrollment in this pilot.'))
    print('sealed',count,data,_hash(PLAN),flush=True)


@contextmanager
def course():
    with patch.multiple(T,ROOT=ROOT,PLAN=PLAN,N=N,VIEWS=tuple(PLAYERS)):
        yield


def run(core):
    with course():
        p = T.checked()
        assert p['prior_check']==gate()
        with (T.J.G.longer_neck(),patch.object(T.B.board,'drawing',T.H.B.drawing),
              T.B.env(core) as (venue,hardware),T.B.board.builder(T.B.SPEC)):
            assert hardware==_read(T.H.pilot.ROOT/'summary.json')['hardware']
            venue[0].max_steps = 1000000
            rig = venue[3]
            for role in p['roles']:
                w = T.shared.D.make_world('geared',view='hybrid')
                try:
                    T.shared.U.configure(w,venue)
                    def make(checkpoint=None):
                        return PLAYERS[role](T.H.initial(rig.wrist),w.limits,T.W.CENTER,
                            T.W.RISE,left=rig.fixed['left'],checkpoint=checkpoint)
                    T.play(role,venue,make(),make,p['deck'])
                finally:
                    w.close()


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('actions',nargs='+',choices=('design','run'))
    parser.add_argument('--core',type=int,default=2)
    args = parser.parse_args()
    for action in args.actions:
        run(args.core) if action=='run' else design()
