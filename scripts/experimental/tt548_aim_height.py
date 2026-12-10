"""Learn where to query the retained camera-to-joint movement field from ordinary scores."""
from argparse import ArgumentParser
from bisect import bisect_right
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt537_dense_streaks as court
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT = Path('artifacts/tt548_aim_height')
PLAN = ROOT / 'protocol.json'
PRACTICE = Path('artifacts/tt528_next_receipt/protocol.json')
HELD = Path('artifacts/tt530_role_crossover/fresh/protocol.json')
OFFSETS = np.array([0.0, -.020, .020])
DIRECT = court.C.servo.phase.Player


def seal():
    if PLAN.exists():
        doc = _read(PLAN)
        if any(_hash(Path(path)) != value for path, value in doc['pins'].items()):
            raise ValueError('Changed registered course')
        return doc
    practice = _read(PRACTICE)['decks']['practice']
    held = _read(HELD)
    def ids(deck):
        return set(deck['continuation_ids']) | {c['id'] for c in deck['assessment']}
    if ids(practice) & ids(held):
        raise ValueError('Overlapping source releases')
    doc = dict(
        method='Original 30 Hz stereo and physically reactive TT478. Shift the queried ball height by 0 or ±20 mm only inside the inherited DeepField joint target readout during the observed inward approach. The optical tracker, the seven-frame prior, and the timing of every phase receive the original packet. The downstream residual sees the resulting changed baseline reference. No native position or timing in near action or pay.',
        training='Use all prior TT528 practice starts in original order with entirely new actions, carry and physical replies. At each recognized inward approach choose an offset. Initial exploration uniform until all three have at least five actual outcomes. Thereafter 50% uniform exploration and 50% empirical best. At point end learn only from the actually scored or missed current return. Store propensity-adjusted reward estimates and counts. Equal initial prior; exact ties favor stock. No rewinds or post-hoc settings.',
        evaluation='If a nonzero setting has at least eight scored receipts and its stabilized legal rate is at least .03 above stock, freeze for all 24 source-disjoint historical TT530 complete streaks. Compare exact stored stock and the opposite offset on the same starts; native sentinel first. Historical retention/generality, not fresh milestone qualification. Report all gains, losses, median, zeros and next return. Prior to calling progress require median and immediate faults at least as good as stock, larger total, and better totals than opposite-sign control.',
        offsets_m=OFFSETS.tolist(), practice_count=len(practice['assessment']), test_count=len(held['assessment']),
        pins={str(f):_hash(f) for f in (Path(__file__),PRACTICE,HELD,Path(court.__file__),court.C.servo.phase.WEIGHTS)})
    _write(PLAN, doc)
    return doc


class Credit:
    def __init__(self):
        self.n = np.zeros(3, dtype=int)
        self.pay = np.zeros(3)
        self.exposure = np.zeros(3)

    def rates(self):
        return (3. + self.pay) / (4. + self.exposure)

    def distribution(self):
        probs = np.full(3, 1./3.)
        if min(self.n) >= 5:
            probs *= .5
            probs[np.argmax(self.rates())] += .5
        return probs

    def settle(self, rows):
        for row in rows:
            if row['reward'] is None:
                continue
            j = row['choice']
            # Scale stabilized inverse weights to a uniform three-arm experiment.
            weight = (1./3.) / row['propensity']
            self.pay[j] += weight * row['reward']
            self.exposure[j] += weight
            self.n[j] += 1

    def state(self):
        return dict(n=self.n.tolist(), weighted_pay=self.pay.tolist(), weighted_n=self.exposure.tolist(),
                    legal_rate=self.rates().tolist())


class Aim:
    def __init__(self, credit, rng, frozen):
        self.arm = DIRECT('phased')
        self.base = self.arm.observed.base
        self.arm.observed.base = self.aimed_base
        self.credit = credit
        self.rng = rng
        self.frozen = frozen
        self.choice = None
        self.tick = 0
        self.windows = []

    def aimed_base(self, x, q):
        if self.choice and x is not None and x[4] < -.90:
            motor_x = x.copy()
            motor_x[2] += OFFSETS[self.choice]
            self.windows[-1]['query_clocks'] += 1
            return self.base(motor_x, q)
        return self.base(x, q)

    def command(self, x, q, ref, stride, lo, hi):
        if x is not None:
            if x[4] > .9:
                self.choice = None
            if self.choice is None and x[4] < -1.1 and -1.49 < x[1] < .30:
                probs = self.credit.distribution()
                self.choice = int(self.rng.choice(3,p=probs)) if self.frozen is None else self.frozen
                self.windows.append(dict(t=self.tick, x=x.tolist(), choice=self.choice, query_clocks=0,
                                         propensity=float(probs[self.choice]) if self.frozen is None else 1.))
        self.tick += 1
        return self.arm.command(x,q,ref,stride,lo,hi)


def assign(point, windows):
    offers = rally_outcomes(point['events'])
    near_landings = [e['time'] for e in point['events'] if e['kind']=='legal_return' and e['side']==1]
    seen = set()
    for window in windows:
        now = window['t']/60.
        index = bisect_right(near_landings, now+1.e-9)-1
        window.update(offer=None, reward=None, next_legal=None)
        if index < 0 or index >= len(offers):
            continue
        delivered = point['placements']['delivered'][index]
        contact = delivered['near_contact']
        if delivered['far_contact']['time'] > now or contact and contact['time'] <= now:
            raise ValueError('Public score attachment failed the separate physical alignment check')
        if index in seen:
            raise ValueError('Duplicate decision on a physical delivery')
        seen.add(index)
        window.update(offer=index,reward=offers[index]['reward'],
                      next_legal=offers[index+1]['legal'] if index+1<len(offers) else None)
    return windows


def stream(deck, i, role, credit, frozen=None):
    path = ROOT/f'{role}-{i:02d}.json.gz'
    tape = _read(path) if path.exists() else dict(plan=_hash(PLAN),returns=0,points=[],complete=False)
    if tape['plan'] != _hash(PLAN):
        raise ValueError('Foreign point tape')
    court.match.verify_stream(tape,deck,i)
    for point in tape['points']:
        if role=='practice':
            if point['prior'] != credit.state():
                raise ValueError('Lost chronological checkpoint')
            credit.settle(point['windows'])
    while not tape['complete']:
        j = len(tape['points'])
        card,shot = court.match.serve(deck,i,j)
        rng = np.random.default_rng([5481210,i,j])
        actor = Aim(credit,rng,frozen)
        with patch.object(court.C.servo.phase, 'Player', lambda _: actor):
            point = court.point('stock',card,shot,j,tape['returns'])
        point['windows'] = assign(point,actor.windows)
        point['prior'] = credit.state()
        if role=='practice':
            credit.settle(point['windows'])
        point['after'] = credit.state()
        tape['points'].append(point)
        tape.update(complete=point['reason']=='arm_fault',returns=point['closing_count'])
        court.match.verify_stream(tape,deck,i)
        _write(path,tape)
    print(role, i, tape['returns'], credit.state()['n'],flush=True)
    return tape


def practice():
    credit = Credit()
    deck = _read(PRACTICE)['decks']['practice']
    for i in range(len(deck['assessment'])):
        stream(deck,i,'practice',credit)
    best = int(np.argmax(credit.rates()))
    admitted = bool(best and credit.n[best]>=8 and credit.rates()[best]-credit.rates()[0]>=.03)
    _write(ROOT/'checkpoint.json',dict(plan=_hash(PLAN),best=best,admitted=admitted,**credit.state()))


def test(part,parts):
    model = _read(ROOT/'checkpoint.json')
    if model['plan'] != _hash(PLAN) or not model['admitted']:
        return
    deck = _read(HELD)
    if part==0:
        ordinary = stream(deck,0,'sentinel',Credit(),0)
        original = _read(HELD.parent/'streak-00-stock.json.gz')
        if [[digest_json(p[k]) for k in ('actions','events','placements')] for p in ordinary['points']] != [
            [digest_json(p[k]) for k in ('actions','events','placements')] for p in original['points']]:
            raise ValueError('Disabled motor differs from archived stock')
    for i in range(part,len(deck['assessment']),parts):
        for role,k in [('learned',model['best']),('opposite',3-model['best'])]:
            stream(deck,i,role,Credit(),k)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['seal','practice','test']); cli.add_argument('--core',type=int,default=4)
    cli.add_argument('--part',type=int,default=0); cli.add_argument('--parts',type=int,default=1)
    args=cli.parse_args(); seal()
    if args.stage!='seal':
        court.C.worker([args.core])
        if args.stage=='practice':practice()
        else:test(args.part,args.parts)
