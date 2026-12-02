"""An online, stereo-gated joint preparation pilot on the unchanged reactive opponent."""

from argparse import ArgumentParser, Namespace
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt264_reactive_games as original
from .tt19_view_full_game import digest_json
from .tt38_joint_mpc import LEASE
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import ContinuePlayer

ROOT = Path('artifacts/tt265_wing_preparation')
PLAN = ROOT / 'protocol.json'
ENTRY = original.ROOT / 'entry.json.gz'
GAME = original.core.game
ATTAINED = original.core.SOURCE
PRACTICE = (8599, 15541)
HELD = (6928, 11023, 9508)
PLANE = -1.48
WING_X = .315


def public_wing(x):
    """The linear lateral estimate is just a public preparation cue, not an aim."""
    if x is None or x[4] >= -1.35 or not -.85 < x[1] < .50:
        return None
    eta = (PLANE - x[1]) / x[4]
    lateral = float(x[0] + eta*x[3])
    if not .135 <= eta <= .62 or not WING_X <= abs(lateral) <= .68:
        return None
    if not .77 < x[2] < 1.49:
        return None
    return (1 if lateral > 0 else -1), lateral


def displacement(j, n, side):
    """Generate an early, bounded sideways shift with a gently inward blade face."""
    mat = np.vstack((j/.20, .48*n))
    objective = np.array([.31*side,0.,0.,-.15*side,0.,0.])
    raw = np.linalg.solve(mat.T@mat+.115*np.eye(5),mat.T@objective)
    return np.clip(raw,-.27,.27)


class Credit:
    """Two independent sides. Real legal/missed outcomes decide reuse after exploration."""

    def __init__(self, data=None):
        self.outcomes = {k:{'stock':[], 'prep':[]} for k in ('left','right')}
        if data:
            for k, row in data.items():
                self.outcomes[k] = {name:[int(x) for x in v] for name,v in row.items()}

    def choose(self, side, live):
        row = self.outcomes['right' if side > 0 else 'left']
        keep, prep = row['stock'], row['prep']
        # Small fixed exploratory dose for each optical side. Terminal full
        # learning receipts must contain a real offered and attempted ball.
        if live and not prep:
            return 'prep'
        if live and not keep:
            return 'stock'
        baseline = (1.+sum(keep))/(2.+len(keep))
        boosted = (1.+sum(prep))/(2.+len(prep))
        return 'prep' if sum(prep) >= 1 and boosted > baseline + .08 else 'stock'

    def update(self, side, mode, paid):
        self.outcomes['right' if side > 0 else 'left'][mode].append(int(paid))


class Wing(ContinuePlayer):
    def __init__(self, *args, credit, learning, **kwargs):
        super().__init__(*args, **kwargs)
        self.credit, self.learning = credit, learning

    def begin(self):
        super().begin()
        self.current = None
        self.choices = []
        self.last_certified = -100

    def search(self, tick, x, q, reference, base):
        count = len(self.notes)
        super().search(tick,x,q,reference,base)
        if len(self.notes) != count and self.notes[-1]['chosen'] is not None:
            self.last_certified = tick

    def step(self, tick, eye, x, q, reference, base):
        ordinary = super().step(tick,eye,x,q,reference,base)
        cue = public_wing(x)
        if cue is None or 0 <= tick-self.last_certified < LEASE:
            return ordinary
        side, lateral = cue
        if self.current is None:
            self.current = dict(tick=tick, sign=side, first_seen_wing_x=lateral, mode=self.credit.choose(side,self.learning),
                                public_state=x.tolist(), entered=0, actual_signed_ticks=0, completed=None)
            self.choices.append(self.current)
        r = self.current
        if side != r['sign'] or tick-r['tick'] >= 19:
            return ordinary
        r['entered'] += 1
        if r['mode'] == 'stock':
            return ordinary
        _, _, j, n = self.geometry.pose(q[:5],jacobian=True)
        shift = displacement(j,n,side)
        sustain = min(1., (tick-r['tick']+1.)/5., np.clip((x[1]+.85)/.21,0.,1.))
        goal = ordinary.copy()
        goal[:5] = np.clip(goal[:5]+sustain*shift,self.geometry.low,self.geometry.high)
        stride = self.engine.twin._joint_increments[self.engine.actuators][:5] * self.engine.predict.micro
        old = np.clip((ordinary[:5]-reference[:5])/stride,-.8,.8)
        new = np.clip((goal[:5]-reference[:5])/stride,-.8,.8)
        r['actual_signed_ticks'] += int(np.max(np.abs(new-old)) > 1.e-9)
        return goal

    def feedback(self, paid):
        r, self.current = self.current, None
        if r is None or not r['entered']:
            return
        r['completed'] = bool(paid)
        if self.learning and (r['mode'] == 'stock' or r['actual_signed_ticks'] >= 3):
            self.credit.update(r['sign'],r['mode'],paid)


def seal():
    d = _read(ENTRY)
    if len(d['rows']) != len(d['cards']) or len(d['rows']) != 12:
        raise ValueError('Only completed TT264 genuine reactive games can be assigned')
    cards = {c['id']:c for c in d['cards']}
    assert d['carry_sha256'] == _hash(ATTAINED)
    plan = dict(schema='tt265-public-early-wing-online-choice', practice=[cards[i] for i in PRACTICE],
                assessment=[cards[i] for i in HELD], source=_hash(ENTRY), carry=_hash(ATTAINED),
                code=_hash(Path(__file__)), opponent=_hash(Path(original.opponent.__file__)),
                body_change='One bounded encoder-local lateral displacement with inward face orientation while the public wing forecast is early. No stroke or target identity is passed to the learner. Stop on a certified ordinary legal plan; the published stock hardware commands, camera, rate limits, opponent portfolios and referee remain.',
                schedule='Two preassigned complete TT264 games (right terminal redirect failure with routine opening, then left opening no touch). These are deliberately diagnostic redisplays of the recorded physical draws from one initial stock memory. New execution is online, uses all true risk/reward and never rolls a point back. Reward vote starts empty and uses only real post-outcome scored or missed booleans. Do not label opponent faults as a miss.',
                gate='Continue to the three preassigned streams only if the pilot converts an identical native wing arrival to a real legal landing without losing an earlier paid common offer and actually records a useful signed action. A separate release may have routine and wing balls. Its actor is frozen before scoring and receives no deployment guidance from native receive labels. Otherwise record the negative outcome and stop.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError('Different predeclared TT265 pilot')
    if not PLAN.exists():
        _write(PLAN,plan)
    return plan


def physical_signature(o):
    return digest_json([o['far_contact'],o['near_bounce']])


def inspect(role, out):
    b = _read(ENTRY)
    a0 = {c['id']:r for c,r in zip(b['cards'],b['rows'],strict=True)}
    rows = []
    for c, a in zip(out['cards'],out['rows'],strict=True):
        stock = a0[c['id']]
        existing = {physical_signature(o): o for o in stock['placements']['delivered']}
        intervention = []
        for o in a['placements']['delivered']:
            code = physical_signature(o)
            if code in existing:
                before = existing[code]
                intervention.append(dict(sector=o['selected_sector'], leg=o['leg'], stock=bool(before['near_landed']),
                                         active=bool(o['near_landed']), stock_touch=bool(before['near_contact']),
                                         active_touch=bool(o['near_contact'])))
        rows.append(dict(id=c['id'], stock=stock['score']['learner'], active=a['score']['learner'],
                         far=[stock['score']['opponent'],a['score']['opponent']], matches=intervention,
                         first_changed_tick=next((i for i,(u,v) in enumerate(zip(stock['actions'],a['actions'])) if u!=v),None),
                         decisions=a['tt265']['decisions'], credit_after=a['tt265']['after']))
    converted = [v for r in rows for v in r['matches'] if v['sector'] in ('left','right') and not v['stock'] and v['active']]
    losses = [v for r in rows for v in r['matches'] if v['stock'] and not v['active']]
    trained = out['rows'][-1]['tt265']['after']
    criterion = bool(converted and not losses and any(Credit(trained).choose(i,False)=='prep' for i in (-1,1)))
    return dict(stage=role, rows=rows, true_exact_wing_conversions=len(converted), exact_legal_losses=len(losses),
                frozen_candidate=criterion, learned=trained)


def run(role):
    p = seal()
    live = role == 'practice'
    if live:
        bank = Credit()
    else:
        result = _read(ROOT/'practice-results.json')
        if not result['frozen_candidate']:
            raise ValueError('Actual pilot eligibility did not pass')
        bank = Credit(result['learned'])
    mode = 'practice' if live else 'assessment'
    out = ROOT / (role+'.json.gz')
    if out.exists():
        if len(_read(out)['rows']) == len(p[mode]):
            return
        if _read(out)['rows']:
            bank = Credit(_read(out)['rows'][-1]['tt265']['after'])
    play = GAME.prior.mpc.play

    def tapped(*args, **kwargs):
        a, pupil = args[0], args[10]
        before = digest_json(bank.outcomes)
        pending = False
        advance = a.exchange

        def reply(u,v):
            nonlocal pending
            value = advance(u,v)
            for e in value[4]['events']:
                if e['kind'] == 'legal_return':
                    if e['side'] == -1:
                        pending = True
                    elif pending:
                        pupil.feedback(True)
                        pending = False
            if (value[2] or value[3]) and pending:
                pupil.feedback(False)
                pending = False
            return value

        with patch.object(a,'exchange',reply):
            result = play(*args,**kwargs)
        result['tt265'] = dict(decisions=pupil.choices, before=before, after=deepcopy(bank.outcomes))
        return result

    def player(*a,**kw):
        return Wing(*a,credit=bank,learning=live,**kw)

    cfg = Namespace(mode='frozen',deck=mode,cap=240,n=len(p[mode]),feeds=GAME.FEEDS,resume=out.exists())
    with patch.object(GAME,'full',original.opponent), patch.object(GAME.prior.mpc,'play',tapped):
        GAME.evaluate(cfg,ATTAINED,PLAN,out,'full',player)
    result = inspect(role,_read(out))
    _write(ROOT/(role+'-results.json'),result)
    print(role,result,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','practice','held'))
    a = parser.parse_args()
    if a.stage == 'seal':
        seal()
    else:
        run(a.stage)
