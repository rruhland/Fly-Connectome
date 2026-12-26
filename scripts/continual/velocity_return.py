"""CL1641. Fixed-history diagnostics of a position before optical expiry."""
from collections import Counter
from copy import copy

from .flexible_desk import Vision

STEP = 360./4096.
MIN_AGE = .120-1/30
CLASSES = ('empty', 'missing', 'unpaired', 'pair')


# Same predicate as CL1640. The syntax check in the tests keeps this replay
# independent of image rendering and its optional OpenCV installation.
def paired(t,ball,face,wrist,now):
    return bool(ball and face and wrist and wrist["ball"] and 0<=now-t<=.068
                and 0<=now-wrist["stamp"]<=.068 and abs(t-wrist["stamp"])<=.052)


def classify(now, frames):
    """Only the latest side receipt can supply the cue."""
    if not frames:
        return 'empty'
    v = frames[-1]
    t, wrist = v['gate']['stamp'], v['wrist']
    if t > now or wrist and wrist['stamp'] > now:
        raise ValueError('Unavailable observation')
    if not (v['ball'] and v['face'] and now-t <= .068):
        return 'missing'
    return 'pair' if paired(t,v['ball'],v['face'],wrist,now) else 'unpaired'


def observe(vision,frame,now,lost=False):
    t,w = frame['gate']['stamp'], frame['wrist']
    if frame['gate']['read'] != now or t > now or w and w['stamp'] > now:
        raise ValueError('Wrong receipt')
    mark = w['ball'] if w and now-w['stamp'] <= .068 else None
    x = dict(stamp=t, ball=None if lost else frame['ball'], face=frame['face'])
    return vision.observe(x,mark)


def imminent(age):
    return MIN_AGE < age <= .12000001


def reads(r):
    """Align the detector records to control reads and reproduce actual velocity validity."""
    records = iter(r['detections'])
    last = stamp = prior = float('-inf')
    vision = Vision()
    pitch = None
    for i,t in enumerate(r['trace']):
        obs = t['obs']
        now = obs['now']
        if i and abs(now-prior-1/30) > 1.e-8:
            raise ValueError('Timing discontinuity')
        prior = now
        frames = []
        before = copy(vision) if vision.lock is not None else None
        for value in obs['samples']:
            v = next(records)
            assert v['gate']['stamp'] > stamp
            stamp = v['gate']['stamp']
            frames.append(v)
            original = observe(vision,v,now)
            assert bool(value) == bool(original)
            if value is not None:
                assert abs(value['t']-stamp-.5) < 1.e-8
                last = value['t']-.5
        enabled = bool(t['choice'])
        if enabled:
            assert -1.e-8 <= now-last <= .12000001 and pitch is not None
        q = t['issued'][1:4]
        increment = max(abs(x-y) for x,y in zip(q,pitch,strict=True))/STEP if pitch else 0.
        pitch = q
        yield dict(index=i,now=now,age=now-last,last=last,active=enabled,stopped=t['stopped'],
                   peak=increment,frames=frames,before=before,valid=any(obs['samples']),
                   kind=classify(now,frames))
    assert next(records,None) is None


def interrupted(prior,previous,current):
    """One hidden side center on the preceding read after already starting play."""
    if not all(a and a['active'] for a in (prior,previous,current)):
        return None
    if not all(len(a['frames']) == 1 and a['valid'] for a in (previous,current)):
        return None
    age = current['now']-prior['last']
    if not imminent(age):
        return None
    assert previous['now']-prior['last'] <= .12000001
    vision = copy(previous['before'])
    assert observe(vision,previous['frames'][0],previous['now'],lost=True) is None
    assert observe(vision,current['frames'][0],current['now']) is None
    assert vision.previous is not None
    return age,vision


def event(c,age,stress):
    return dict(index=c['index'],now=c['now'],age=age,kind=c['kind'],stress=stress,
                peak=c['peak'],large=c['peak'] > 4.+1.e-8)


def grade(e,nxt,vision):
    if nxt is None:
        return dict(e,outcome='censored',stop=None)
    if vision is not None:
        new = [observe(vision,v,nxt['now']) for v in nxt['frames']]
        assert any(new) == nxt['valid']
    if nxt['valid']:
        out = 'recovery'
    elif not nxt['frames']:
        out = 'empty'
    elif not any(v['ball'] for v in nxt['frames']):
        out = 'no_ball'
    else:
        out = 'no_velocity'
    if not e['stress']:
        assert nxt['stopped'] == (out != 'recovery')
    return dict(e,outcome=out,stop=nxt['stopped'] if not e['stress'] else None)


def audit(r):
    """Grade a current decision only when the following read actually arrives."""
    prior = previous = None
    pending,events = [],[]
    active = 0
    for c in reads(r):
        events.extend(grade(e,c,v) for e,v in pending)
        pending.clear()
        if c['active']:
            active += 1
            if imminent(c['age']):
                pending.append((event(c,c['age'],False),None))
            trial = interrupted(prior,previous,c)
            if trial:
                age,v = trial
                pending.append((event(c,age,True),v))
        prior,previous = previous,c
    events.extend(grade(e,None,v) for e,v in pending)
    return dict(seed=r['seed'],offer=r['offer'],hold=r['level'] is None,active=active,events=events)


def stats(rows,stress,large=False):
    events = [(i,e) for i,r in enumerate(rows) for e in r['events']
              if e['stress'] == stress and (not large or e['large'])]
    report = {}
    for kind in CLASSES:
        group = [(i,e) for i,e in events if e['kind'] == kind]
        counts = Counter(e['outcome'] for _,e in group)
        failed = [(i,e) for i,e in group if e['outcome'] not in ('recovery','censored')]
        report[kind] = dict(events=len(group), histories=len(set(i for i,e in group)),
                            failed=len(failed), histories_failed=len(set(i for i,e in failed)),
                            recovered=counts['recovery'],censored=counts['censored'],
                            empty=counts['empty'],no_ball=counts['no_ball'],
                            no_velocity=counts['no_velocity'])
    return report
