"""First-drop evaluation design. Environment identities stay on the referee side."""
from dataclasses import dataclass
from itertools import product
from statistics import median

FACTORS = ('drive', 'load', 'interaction', 'vision')
ROLES = ('table', 'frozen', 'cold_motor', 'no_impact_prior', 'fixed', 'hold')
HZ = 60
CAP = 6 * HZ


@dataclass(frozen=True)
class Case:
    code: str
    release: int
    seed: int

    def __post_init__(self):
        if len(self.code) != len(FACTORS) or set(self.code) - set('01'):
            raise ValueError('One binary switch per factor')
        if self.release not in range(5):
            raise ValueError('Unknown release')

    def condition(self):
        drive, load, interaction, vision = map(int, self.code)
        settings = dict(gain=.85 if drive else 1., delay_steps=4 if drive else 0,
                        paddle_mass=1.25 if load else 1., damping=1.25 if interaction else 1.,
                        friction=.80 if interaction else 1.)
        return settings, (3 if vision else 1)

    def start(self):
        """World-frame offset from the public drop fixture and initial velocity in SI."""
        dx, dy = [(0., 0.), (.032, 0.), (-.032, 0.), (0., .032), (0., -.032)][self.release]
        return (dx, dy, .23 if not self.release else .26), (2*dx, 2*dy, 0.)


def first_cases(seed):
    # Reset to the exact table snapshot before every release.
    return [Case(''.join(code), r, seed+r) for code in product('01', repeat=4) for r in range(5)]


def switches(seed):
    # Learn from individual changes, encounter novel pairings, revisit earlier settings.
    codes = ('0000', '1000', '0100', '0010', '0001', '1010', '0101', '1111', '1000', '0000')
    return [Case(code, r, seed+5*i+j) for i, code in enumerate(codes)
            for j, r in enumerate((0, 1+i%4, 1+(i+2)%4))]


def consecutive(events):
    """A missed qualification breaks the streak even if the ball remains in play."""
    paid = [e['index'] for e in events if e['kind']=='bounce']
    if paid != sorted(set(paid)) or any(i<1 for i in paid):
        raise ValueError('Invalid flight indices')
    for i,n in enumerate(paid, 1):
        if n != i:
            return i-1
    return len(paid)


def summary(rows):
    if not rows:
        raise ValueError('Missing releases')
    wins = [r['credited'] for r in rows]
    return dict(n=len(rows), total=sum(wins), median=median(wins),
                moved=sum(r['moved'] for r in rows), first=sum(v>=1 for v in wins), three=sum(v>=3 for v in wins),
                ten=sum(v>=10 for v in wins), invalid=sum(r['invalid'] for r in rows),
                censored=sum(r['censored'] for r in rows))


def contrast(pairs, a, b):
    differences = [p[a]['credited']-p[b]['credited'] for p in pairs]
    return dict(n=len(pairs), delta=sum(differences), without_best=sum(differences)-max(0,*differences),
                improved=sum(v>0 for v in differences), worse=sum(v<0 for v in differences),
                saved=sum(p[a]['credited']>=3>p[b]['credited'] for p in pairs),
                displaced=sum(p[b]['credited']>=3>p[a]['credited'] for p in pairs))


def specificity(cells, ablation):
    """Difference in transfer benefit when exactly one environment factor changes."""
    schedule = first_cases(0)
    if set(cells) != {(v.code,v.release) for v in schedule}:
        raise ValueError('Need all matched settings and releases')
    def benefit(code, r):
        scores = cells[code,r]
        return scores['table']['credited']-scores[ablation]['credited']
    result = {}
    for i, factor in enumerate(FACTORS):
        effects = [benefit(code[:i]+'1'+code[i+1:],r)-benefit(code,r)
                   for code,r in cells if code[i]=='0']
        result[factor] = dict(mean=sum(effects)/len(effects), decreases=sum(v<0 for v in effects),
                              increases=sum(v>0 for v in effects), n=len(effects))
    return result


def learning_curve(scores):
    """Separate first encounters, revisits and later practice in a continuous run."""
    cases = switches(0)
    if len(scores)!=len(cases):
        raise ValueError('Incomplete switch stream')
    roles = (*ROLES,'reset')
    def compare(rows):
        return dict(roles={k:summary([r[k] for r in rows]) for k in roles},
                    contrasts={k:contrast(rows,'table',k) for k in roles[1:]})
    stages = {}
    seen = set()
    for i in range(0,len(cases),3):
        code = cases[i].code
        stage = 'revisit' if code in seen else 'new'
        seen.add(code)
        stages.setdefault(stage,[]).append(scores[i:i+3])
    return {name:[compare([b[i] for b in blocks]) for i in range(3)]
            for name,blocks in stages.items()}
