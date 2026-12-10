"""A camera-paced draw-back/return pulse changes blade rate, not a constant face sign."""
from time import process_time

import numpy as np

from . import tt511_departure_action as action
from . import tt521_shadow_reference as reference

GAP_START = .80
GAP_END = .02


class Player(reference.Player):
    def configure(self, family, amount):
        super().configure('drive', amount)
        self.pulse_phase = 0.

    def command(self, x, q, ref, stride, lo, hi):
        clock = process_time()
        nominal = getattr(self, 'nominal_reference', None)
        running = self.enabled and not self.finished
        outward = running and x is not None and x[4] > .7
        if outward:
            self.finished = True
            running = False
        handoff = nominal is not None and not running
        gap_ref = np.zeros_like(ref) if nominal is None else np.asarray(ref)-nominal
        read_ref = (np.asarray(ref) if nominal is None else nominal).copy() if running else np.asarray(ref).copy()
        raw = self.observed.base(x, q)
        key = self.observed.key(x, q, read_ref, raw)
        target, age, _ = self.prior.observe(x, q, raw)
        if age >= 0:
            self.tree, self.keys, self.targets = self.heads[age]
            target[:5] += self.adjustment(key)
        self.last_target = target.copy()
        untilted = np.clip((np.clip(target, lo, hi)-ref)/stride, -.8, .8)
        nominal_u = np.clip((np.clip(target, lo, hi)-read_ref)/stride, -.8, .8)
        next_reference = np.clip(read_ref+stride*nominal_u, lo, hi) if running else None
        detail = None
        public_gap = None
        amount = 0.
        if running and x is not None and x[4] < -1.:
            mapper, _ = action.body.body()
            pose = mapper.predict(q)[0]
            normal = pose[3:]/max(.01, np.linalg.norm(pose[3:]))
            if normal@(-np.asarray(x[3:])) < 0:
                normal = -normal
            public_gap = float(normal@(np.asarray(x[:3])-pose[:3]))
            # Monotone observed progress prevents a noisy gap from replaying
            # the pulse. No contact event, time-to-native-impact or future row.
            phase = float(np.clip((GAP_START-public_gap)/(GAP_START-GAP_END), 0., 1.))
            self.pulse_phase = max(self.pulse_phase, phase)
            amount = self.amount*np.sin(np.pi*self.pulse_phase)
            target, detail = action.compose(target, x, amount, 'drive', lo, hi)
        output = np.clip((np.clip(target, lo, hi)-ref)/stride, -.8, .8)
        if running or handoff:
            detail = detail or dict(requested=0., mapped_center_change=[0., 0., 0.],
                                    mapped_normal_angle_rad=0., requested_joint_delta=[0.]*5)
            self.moves.append(dict(t=self.calls, **detail, amplitude_m=self.amount,
                pulse_phase=getattr(self, 'pulse_phase', 0.), current_normal_gap_m=public_gap,
                offset_m=float(amount), nominal_u=untilted.tolist(), actually_issued_delta=(output-untilted).tolist(),
                reference_read=read_ref.tolist(), actual_reference=np.asarray(ref).tolist(),
                nominal_reference_next=None if next_reference is None else next_reference.tolist(),
                handoff_to_actual_reference=bool(handoff), handoff_reference_gap=gap_ref.tolist(),
                handoff_reason=('observed_outward' if outward else 'external_disable') if handoff else None))
        self.nominal_reference = next_reference
        self.calls += 1
        self.cpu += process_time()-clock
        return output


def clone(player):
    out = reference.ORIGINAL_CLONE(player)
    out.__class__ = Player
    out.nominal_reference = None
    out.pulse_phase = 0.
    return out
