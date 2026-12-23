"""Camera-local desk mode. No motor transport or saved camera calibration."""
import numpy as np

from scripts.continual.bounce_desk import Vertical, blade_reference


class Desk:
    def __init__(self,arm,roll,blade,fast,*,scene=None):
        self.arm,self.roll = arm,roll
        self.blade = np.asarray(blade,float)
        self.key = ("auto",fast)
        self.quality = dict(profile="desk1",fast=fast,blade=self.blade.tolist())
        self.scene = scene
        if scene is not None:
            self.quality["scene"] = scene

    @classmethod
    def acquire(cls,arm,q,data,fast,*,since=None):
        # Treat the user's natural drop pose as level. Never change encoder zeros.
        table = data["table"]
        if since is not None:
            # A rolling preview can still be dominated by the previous lift.
            # Use distinct new exposures, including on a textured background.
            table = list({r["stamp"]:r for r in table if r["stamp"]>since}.values())[-4:]
            if len(table)<3:
                raise ValueError("Waiting for the returned paddle.")
        angles = np.arange(-90.,91.)
        qs = np.tile(np.asarray(q,float),(len(angles),1))
        qs[:,4] += np.deg2rad(angles)
        roll = float(angles[np.argmax(arm.pose(qs)[:,5])])
        rows = [r.get("registered",r) for r in table]
        scene = rows[-1].get("scene") if rows else None
        current = [r for r in rows if r.get("scene")==scene]
        if current and current[-1].get("texture") is False:
            current = current[-4:]
        try:
            blade = blade_reference(current)
        except ValueError as exc:
            raise ValueError("Keep the whole paddle still in the table view.") from exc
        return cls(arm,roll,blade,fast,scene=scene)

    def changed(self,data,*,waiting=False):
        if not data["table"]:
            return False
        row = data["table"][-1]
        marks = row.get("registered",row)
        if marks.get("scene")!=self.scene:
            return True
        # With a blank wall, a moving image origin and a falling ball can
        # look identical. Use the held blade only before the first command.
        if waiting and marks.get("texture") is False:
            blade = marks["blade"]
            return blade is None or np.linalg.norm(self.blade[:2]-blade)>max(6.,.09*self.blade[2])
        return False

    def status(self):
        return self.quality


class DeskFrames:
    """Date each mark once. No artificial wait for a future wrist sample."""
    def __init__(self,blade,start):
        self.track = Vertical(blade)
        self.after = start
        self.transforms = []
        self.outlines = {}
        self.processing = []
        self.latest_wrist = False
        self.wrist_times = []
        self.palette = None
        self.preview = None
        self.carry = None
        self.grip7 = False
        self.profile_comparison = None

    def use_pause(self):
        """Acquire the supported drop pose before accepting an early cue."""
        from scripts.continual.bounce_onset import Pause
        self.track = Pause(self.track.blade,firm=True)
        self.carry = None
        self.latest_wrist = True

    def use_carry(self, *, replay=None):
        from scripts.continual.bounce_carry import Carry
        if not self.latest_wrist or self.wrist_times:
            raise ValueError("Expected a fresh desk pause")
        self.carry = self.track = Carry(self.track.blade, replay=replay)

    def use_detach(self, *, replay=None, checks=None):
        from scripts.continual.bounce_detach import Detach
        if not self.latest_wrist or self.wrist_times:
            raise ValueError("Expected a fresh desk pause")
        self.carry = self.track = Detach(self.track.blade,timing=self.wrist_times,
                                         replay=replay,checks=checks)

    def use_edge(self, *, enabled=True, replay=None, checks=None, edges=None,
                 grip=False, observations=None, reactive=False, gaps=None, grip7=False):
        from scripts.continual.bounce_edge import Edge
        if not self.latest_wrist or self.wrist_times:
            raise ValueError("Expected a fresh desk pause")
        options = dict(timing=self.wrist_times,enabled=enabled,replay=replay,checks=checks,edges=edges)
        self.grip7 = grip7
        if grip7:
            from scripts.continual.bounce_grip7 import GuardedGrip
            if not reactive:
                raise ValueError("Grip 7 needs reactive desk observations")
            self.carry = self.track = GuardedGrip(self.track.blade,observations=observations,gaps=gaps,**options)
        elif reactive:
            from scripts.continual.bounce_measured import GuardedGap
            self.carry = self.track = GuardedGap(self.track.blade,observations=observations,gaps=gaps,**options)
        elif grip:
            from scripts.continual.bounce_grip import Grip
            self.carry = self.track = Grip(self.track.blade,observations=observations,**options)
        else:
            self.carry = self.track = Edge(self.track.blade,**options)

    def restore_context(self,record):
        grip = "grip1" in record
        if "grip7" in record and (record["grip7"] is not True or "gap_grip" not in record):
            raise ValueError("Invalid reactive grip profile")
        if "gap_grip" in record and (not grip or not isinstance(record["gap_grip"],list)):
            raise ValueError("Invalid gap history")
        if grip and ("edge1" not in record or not isinstance(record["grip1"],list)):
            raise ValueError("Invalid grip history")
        if "edge1" in record:
            if (not all(isinstance(record.get(k),list)
                        for k in ("context","separation","edge1","ignored_jumps"))
                    or type(record.get("edge_enabled")) is not bool
                    or (not record["edge_enabled"] and record["edge1"])):
                raise ValueError("Invalid edge history")
            self.use_edge(replay=record["context"],checks=record["separation"],edges=record["edge1"],
                          enabled=record["edge_enabled"],grip=grip,observations=record.get("grip1"),
                          reactive="gap_grip" in record,gaps=record.get("gap_grip"),grip7="grip7" in record)
            self.carry.expected_skips = record["ignored_jumps"]
        elif "separation" in record:
            if not isinstance(record.get("context"),list) or not isinstance(record["separation"],list):
                raise ValueError("Invalid separation history")
            self.use_detach(replay=record["context"],checks=record["separation"])
        elif "context" in record:
            if not isinstance(record["context"],list):
                raise ValueError("Invalid context history")
            self.use_carry(replay=record["context"])

    def save_context(self,record):
        if self.carry is not None:
            record["context"] = self.carry.events
            if hasattr(self.carry,"checks"):
                record["separation"] = self.carry.checks
            if hasattr(self.carry,"edges"):
                record["edge1"] = self.carry.edges
                record["edge_enabled"] = self.carry.enabled
                record["ignored_jumps"] = self.carry.skipped
                if hasattr(self.carry,"observations"):
                    record["grip1"] = self.carry.observations
                if hasattr(self.carry,"gaps"):
                    record["gap_grip"] = self.carry.gaps
                    if self.grip7:
                        record["grip7"] = True
        if self.profile_comparison is not None:
            result = self.profile_comparison.finish(self.track.released)
            if self.profile_comparison.witnesses:
                record["wrist_witnesses"] = self.profile_comparison.witnesses
            if result is not None:
                record["profile_comparison"] = result

    def locked(self,sampled):
        anchor = self.track.rest if self.latest_wrist else self.track.anchor
        return anchor is not None and sampled-anchor[0]<(.215 if self.latest_wrist else .22)

    def take(self,data,through):
        for row in data["table"]:
            t = row["stamp"]
            if not self.after<t<=through:
                continue
            self.after = t
            if "processed" in row:
                self.processing.append([t,row["processed"],row["native"]])
            key = row["mode"],row["fast"]
            # Only use completed marks in this snapshot. A later wrist
            # frame can corroborate table movement at decision time.
            cutoff = min(through,t+.050) if self.latest_wrist else t
            wrist = next((r for r in reversed(data["arm"]) if r["stamp"]<=cutoff
                          and (not self.latest_wrist or r.get("processed",0.)<=through)),None)
            valid = wrist and t-wrist["stamp"]<.065 and (wrist["mode"],wrist["fast"])==key
            marks = row.get("registered",row)
            # Same reference system as the blade center. Never pair a raw
            # ellipse with a registered center. Only used after the attempt.
            if marks.get("shape") is not None and marks.get("blade") is not None:
                self.outlines[t] = marks["shape"]
            pair = marks["ball"],wrist["ball"] if valid else None
            if self.latest_wrist and ("spots" in row or self.palette is not None):
                from scripts.continual.bounce_palette import Palette,aligned
                if self.palette is None:
                    self.palette = Palette()
                table = row.get("spots",())
                if "registered" in row:
                    table = aligned(table,marks.get("transform"))
                if self.preview is not None and not self.track.released:
                    self.preview.watch(t,table,wrist.get("spots") if valid else None)
                pair = self.palette.select(t,self.track,table,wrist.get("spots",()) if valid else (),pair)
            if self.latest_wrist:
                self.wrist_times.append(None if pair[1] is None else
                                        [wrist["stamp"],wrist.get("processed",wrist["stamp"])])
            if "scene" in marks:
                transform = marks.get("transform")
                self.transforms.append([t,None if transform is None else transform.tolist()])
            if self.carry is not None and not self.track.released:
                self.carry.frame = t,row.get("gray"),marks.get("transform")
                if hasattr(self.carry,"color"):
                    self.carry.color = row.get("edge_color")
                if hasattr(self.carry,"wrist_color"):
                    self.carry.wrist_color = wrist.get("wrist_color") if valid else None
                if self.profile_comparison is not None:
                    self.profile_comparison.append(
                        self.carry.frame,row.get("edge_color"),wrist.get("wrist_color") if valid else None,
                        self.wrist_times[-1],marks["blade"],pair,self.track.rest)
            yield t,key,marks["blade"],None,pair

    def point(self,t,blade,pair,center):
        height = self.track.observe(t,pair[0],pair[1],blade)
        if height is not None:
            return center+[0.,0.,height]
        return None
