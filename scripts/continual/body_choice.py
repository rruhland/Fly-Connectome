"""Predict joint movements with anonymous, protected motion profiles."""
import numpy as np
from .servo_profile import Profile,signature
from .cross_axis import STEP


class Choice:
    def __init__(self,profiles):
        self.models = [Profile(p) for p in profiles]+[Profile()]
        self.loss = np.zeros(len(self.models))
        self.reset()

    def reset(self):
        for m in self.models:
            m.body.reset()
        self.pending = self.last = None

    def weight(self):
        p = np.exp(-(self.loss-self.loss.min()))
        return p/p.sum()

    def tick(self,u,q):
        q = np.asarray(q,float)
        if not np.isfinite(q).all() or q.shape!=(3,):
            raise ValueError('Expected measured pitch angles')
        if self.pending is not None:
            miss = np.minimum(abs(self.pending-(q-self.last))/STEP,5.)
            self.loss = .97*self.loss+miss.mean(axis=1)
        self.pending = np.array([m.body.tick(u,q)['adaptive'] for m in self.models])
        self.last = q.copy()
        return self.weight()@self.pending

    def replay(self,tape):
        if len(tape)<2:
            raise ValueError('Incomplete motion')
        time,u,q = (np.asarray(v,float) for v in zip(*tape,strict=True))
        if (not np.isfinite(time).all() or time[0]!=0 or (np.diff(time)<20).any()
                or (np.diff(time)>50).any() or any(a.shape!=(len(time),3) or
                not np.isfinite(a).all() for a in (u,q)) or q[0].any()):
            raise ValueError('Check cadence, pitch readings and initial reference')
        token = signature(tape)
        if any(token in m.seen for m in self.models):
            raise ValueError('Duplicate recording')
        self.reset()
        outputs = []
        for t,u,q in tape:
            y = self.tick(u,q)
            outputs.append([y,self.pending.mean(axis=0),*self.pending])
        for m in self.models:
            m.seen.add(token)
        return np.array(outputs[:-1])


def main():
    import argparse
    import json
    from pathlib import Path
    from .servo_profile import NOTICE,read
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument('recordings',type=Path)
    parser.add_argument('--profile',type=Path,action='append',default=[])
    parser.add_argument('--save',type=Path)
    args = parser.parse_args()
    try:
        choose = Choice([json.loads(p.read_bytes()) for p in args.profile])
        print(NOTICE)
        print('Weights follow the supplied profiles, then the new table-initialized model.')
        errors = []
        for key,tape in read(args.recordings):
            if not tape:
                print(key,'inactive')
                continue
            output = choose.replay(tape)
            actual = np.diff([v[2] for v in tape],axis=0)
            e = abs(output[:,0]-actual)
            errors.append(e)
            print(key,'mean error',round(float(e.mean()),5),'degrees, final weights',*np.round(choose.weight(),3))
        if not errors:
            raise ValueError('No complete active recordings')
        print('Mean across all readings',round(float(np.vstack(errors).mean()),5),'degrees')
        if args.save:
            out = json.dumps(choose.models[-1].save(),allow_nan=False)
            with args.save.open('x') as f:
                f.write(out)
    except (ValueError,OSError,IndexError,TypeError,AttributeError,KeyError,np.linalg.LinAlgError) as e:
        parser.error(str(e))


if __name__=='__main__':
    main()
