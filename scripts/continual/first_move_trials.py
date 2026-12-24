"""CL928. Native matched trials from the first inward observation."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import first_states as states, first_move as move, reverse_reach as teacher
from .first_states import ROOT, vision
from .stroke_attribution import prior, replay, engine, worker, digest, load, memory
from . import stroke_attribution as original

ROLES = ('original', 'join', *vision.ROLES, 'teacher', 'late_teacher')


def proposals(arm, shift, bank, limits, ref, cap, request, record):
    f = np.array(request['choice']['f'])
    clock = 60*f[2]
    rev = request['revision']
    idx, w = memory.address(bank[0], f)
    code = w@bank[1][idx]
    distance, delta = move.correction(arm, shift, ref, code, f)
    active = distance > .055 and rev['length'] > 4
    baseline = replay(bank, f, ref, limits, rev)
    lead = record['lead']
    batch, displacements = [], []
    for role in ROLES:
        name = dict(original='still', join='carry', teacher='carry', late_teacher='still').get(role, role)
        early, q = move.prefix(record['pred'][name], lead, ref, limits)
        if not active or role in ('original', 'join'):
            later = move.bridge(baseline, q-ref, clock+code[10], limits[0, :5])
        elif role in ('teacher', 'late_teacher'):
            options = teacher.solve(arm, shift, q, cap, f, limits[:, :5])
            choice = min(options, key=lambda x: x['cost'])
            later = memory.decode(np.array(choice['code']), clock, q, limits)
        else:
            later = move.adjust(code, delta, ref, q, cap, clock, limits)
        displacements.append((q-ref).tolist())
        batch.append(np.vstack((early, later)))
    return np.stack(batch), dict(offset=distance, active=active, delta=delta.tolist(),
                                 displacements=displacements)


def inputs(files):
    d = load(vision.ROOT/'results.json.gz', files)['result']['0']['rows']
    index = {(r['id'], r['leg']): r for r in d if r['panel']}
    assert len(index) == 113
    bank, excluded, _ = prior.training(files)
    cap = np.array(load(teacher.ROOT/'results.json', files)['cap'])
    return index, bank, excluded, cap


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP, body.MODEL, engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (move, teacher, teacher.fit, teacher.geometry, memory, prior,
        original, states, states.capture, states.states.source.revise, engine, worker, engine.access,
        engine.access.stand, engine.native, advance, advance.a, t, t.A, long, long.C, long.C.B, long.C.L.F,
        long.P.cache, long.P.E, body))
    index, bank, excluded, cap = inputs(files)
    arm, shift = body.Arm(), engine.load_shift()
    a, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
            for s, p, tick, j, r, h in states.cases(slot, files):
                uid = p['card']['id']
                record = index[uid, j]
                lead = r['tick']-tick
                assert lead == record['lead'] and uid not in excluded
                np.testing.assert_array_equal(record['key'], np.array(h['x'])/vision.SCALE)
                engine.access.relocate(a, s, hand, long, np.zeros(3))
                assert not guard.violations(a.data, update=False) and not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                ref = np.array(h['ref'][:5])
                batch, meta = proposals(arm, shift, bank, hand.limits, ref, cap, r, record)
                n = min(lead+46, len(p['actions'])-tick, r.get('recovery', tick+lead+46)-tick)
                assert n > lead and abs(batch).max() <= .8
                np.testing.assert_array_equal(batch[0, :n], np.asarray(p['actions'][tick:tick+n])[:, :5])
                # Do not simulate a duplicate for the controls that issue identical commands.
                unique, reverse = np.unique(batch, axis=0, return_inverse=True)
                reverse = reverse.ravel()
                wins, contacts = [], []
                with engine.native.source.surface(a, sim, engine.LEVELS['regular']), \
                        patch.object(advance, 'LEAD', 14+lead):
                    for dz in (0., -.001, .001):
                        case = t.A.shifted(a, cut, dz) if dz else cut
                        out, _ = advance.extended(a, sim, case, False, unique)
                        wins.append(out['legal'][reverse].astype(bool).tolist())
                        contacts.append((out['approach'][reverse, 18] == 1).tolist())
                shot = p['placements']['delivered'][j]
                expected = [shot['near_landed'], shot['near_contact'] is not None]
                match = [wins[0][0], contacts[0][0]] == expected
                variation = abs(np.diff(batch, axis=1, prepend=0., append=0.)).sum((1, 2))
                rows.append(dict(id=uid, leg=j, game=int(s['index'][0]), lead=lead, opened=record['opened'],
                    strong=abs(record['rate'][0]) > .01, expected=expected, match=match, wins=wins,
                    contacts=contacts, variation=variation.tolist(), stamp=prior.stamp(batch), **meta))
                print(slot, uid, j, lead, match, meta['active'], wins[0], flush=True)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
