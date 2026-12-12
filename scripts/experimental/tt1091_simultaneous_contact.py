"""Check a simultaneous terminal ball-to-handle and ball-to-blade contact."""
from pathlib import Path
from unittest.mock import patch
from . import tt1090_clear_switch as C
from .tt4_transfer_trial import _read,_write,_hash

A = C.G.audit
Parent = A.Audit


class Simultaneous(Parent):
    def check(self,tape):
        events = tape['events']
        contacts = [r['time'] for r in events if r['kind']=='contact']
        if len(self.impacts)==len(contacts):
            return super().check(tape)
        terminal = events[-1]
        assert terminal['kind']=='point' and terminal['reason']=='drop'
        assert terminal['collider']=='learner_handle'
        names = [[self.court.model.geom(g).name for g in c.geom]
                 for c in self.court.data.contact if c.efc_address>=0]
        assert all(any(set(row)=={'ball',part} for row in names)
                   for part in ('learner_handle','learner_racket'))
        assert [r['start'] for r in self.impacts]==contacts+[terminal['time']]
        assert all(time<terminal['time'] for _,time in self.paid)
        # The referee returns immediately upon handle contact. The extra
        # simultaneous blade touch is recorded separately and is never paid.
        last = self.impacts.pop()
        try:
            return dict(super().check(tape),simultaneous=dict(impact=last,pairs=names))
        finally:
            self.impacts.append(last)


def run(view):
    with C.G.longer_neck(),patch.object(A,'Audit',Simultaneous):
        guard = A.audit_cad()
        p = _read(C.PLAN)
        for profile in p['profiles']:
            for i in range(len(p['seeds'])):
                path = C.path(profile,view,i)
                f = C.ROOT/f'audit-{profile}-{view}-{i}.json.gz'
                if not path.exists() or f.exists():
                    continue
                proof = A.replay(path,guard,rgb=False)
                assert proof['blade_gripper_m']>0
                _write(f,dict(proof,checker=_hash(Path(__file__))))
    with patch.object(A,'Audit',Simultaneous):
        C.run(view)


if __name__=='__main__':
    import sys
    run(sys.argv[1])
