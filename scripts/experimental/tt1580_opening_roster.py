"""Commit to historical series before reading player activations or opening outcomes."""
from pathlib import Path

from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1580_opening_roster')
PLAN = ROOT/'protocol.json'
SETS = [
    ('rapid','tt1366_spin_games',0,12),
    ('rapid','tt1451_sweep_games',0,8),
    ('rapid','tt1255_early_transfer',0,12),
    ('standard','tt872_fresh_competence',0,24),
    ('standard','tt892_fresh_adjustment',0,24),
    ('practice','tt1301_left_practice',0,12),
    ('practice','tt1395_block_games',12,20),
    ('reference','tt994_mixed_reflex',0,24),
]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    cases = []
    files = [Path(__file__),ROOT.parent/'tt1502_spinning_transfer/protocol.json',
             ROOT.parent/'tt994_mixed_reflex/prior-23.json.gz',
             ROOT.parent/'tt1001_exit_reflex/reflex.npz',
             ROOT.parent/'tt1014_gate/gate.json',ROOT.parent/'tt1014_gate/optical.npy']
    for group, source, start, stop in SETS:
        role = 'carry' if group=='standard' else 'prior'
        folder = ROOT.parent/source
        files.append(folder/'protocol.json')
        audit = folder/('audit-carry.json' if role=='carry' else 'prior.json')
        files.append(audit)
        hashes = _read(audit)
        if group=='standard':
            hashes = hashes['result']
        for i,h in zip(range(start,stop),hashes['files'],strict=True):
            f = folder/f'{role}-{i:02}.json.gz'
            assert _hash(f)==h
            files.append(f)
            cases.append(dict(group=group,panel=int(source[2:6].rstrip('_')),slot=i,f=str(f)))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=cases,method='First playable opening from each preassigned historical game. '
        'Exclude TT1502 launch IDs or fingerprints. Keep the first instance of a repeated '
        'physical opening. Primary rapid mixed rosters TT1366, TT1451, TT1255. Separate '
        'TT478 retention with TT872 and TT892, outside TT905 support calibration. '
        'Separate descriptive TT957 practice deck reuse and previously tested TT994. '
        'Use exact TT994 unusual rule at +10 with existing TT1014 threshold (>1) and '
        'TT1001 offer. No tuning or updates. Prior uses archived game memory. In standard '
        'games complete missing right and risk fields from TT994 endpoint. Verify prior '
        'action equality, reissue changed baselines and every activation natively with '
        'live optics. All other shots unchanged. No continuation or qualification.',
        gate='Seek two net saved openings on rapid rosters, no displaced wins on rapid '
        'or standard and at least one activated standard comparison. Otherwise no advance. '
        'Preassigned historical panel, some aggregate and earlier results public. '
        'No filtering on arm results or activations.'))


if __name__=='__main__':
    design()
