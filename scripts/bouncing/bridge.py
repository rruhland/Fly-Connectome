"""SO-101 joint interface. LeLab remains the sole motor bus owner."""
from http.client import HTTPConnection
import json
import math
import threading
import time
from urllib.parse import urlencode
from uuid import uuid4

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# Project default. Both Sandbox MotionSettings and its native packet encoder
# accept 1 through 100. No change to the shared LeLab configuration.
BOUNCE_ACCELERATION = 100


def request(path, body=None):
    # No redirects, proxy, authentication cache or request logs.
    conn = HTTPConnection("127.0.0.1", 8000, timeout=2)
    try:
        data = json.dumps(body, allow_nan=False) if body is not None else None
        conn.request("POST" if data else "GET", path, data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        result = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError("LeLab rejected the request. Check Follower control and session owner.")
        return result
    finally:
        conn.close()


class Monitor:
    """Read-only LeLab feedback. No control commands or heartbeats."""

    def __init__(self, owner):
        if not isinstance(owner, str) or not 16 <= len(owner) <= 100:
            raise ValueError("Use the session owner from LeLab Agent connection details.")
        self.owner = owner

    def status(self):
        state = request("/manual/status?" + urlencode({"owner": self.owner}))
        if state.get("robot_name") != "SO-101-Arm" or not state.get("active"):
            raise RuntimeError("Expected an active SO-101-Arm preview.")
        return state

    def sample(self):
        s = self.status()
        # A latched feedback fault stops normal polling on a free arm. The
        # observation endpoint reads the same bus without resetting the fault.
        # LeLab renews live agent leases on observation, so exclude agent mode.
        if (s["fault_latched"] and not s["thermal_stop"] and not s["heartbeat_lost"]
                and s["connected"] and not s["demo"] and not s["owned"] and not s["moving"]
                and not s["agent_lease"]["enabled"] and not s["agent_lease"]["live"]
                and not s["follow_mode"] and not s["policy_follow"]["active"]
                and "inconsistent temperature samples" in str((s.get("last_fault") or {}).get("error"))):
            return request("/manual/agent/observation?" + urlencode({"owner": self.owner}))["state"]
        return s

    def telemetry(self, s=None):
        if s is None:
            s = self.status()
        connected = s["connected"]
        cart = s["cartesian"]
        return dict(connected=connected, demo=s["demo"], moving=s["moving"],
                    owned=s["owned"], aligned=cart["alignment_verified"],
                    fault=bool(s["thermal_stop"] or s["fault_latched"] or s["heartbeat_lost"]),
                    reason=(s.get("last_fault") or {}).get("error") if s["fault_latched"] else None,
                    observed=s.get("observed_at"), lease=s["agent_lease"]["live"],
                    angles=[round(math.degrees(x), 1) for x in cart["actual_q"]]
                    if connected and cart.get("actual_q") else None,
                    raw=[s["actual"][key] for key in JOINTS] if connected and s.get("actual") else None)


def joint_target(reference, action, stride, limits):
    """Convert an issued five-axis CL694 increment to a calibrated goal in radians."""
    if len(reference) != 6 or len(action) != 5 or len(stride) != 5 or len(limits) != 6:
        raise ValueError("Expected five motor outputs, six joint positions and limits")
    if not all(math.isfinite(x) for x in (*reference, *action, *stride)) or min(stride) <= 0:
        raise ValueError("Invalid motor data")
    target = [float(q + u * step) for q, u, step in zip(reference[:5], action, stride, strict=True)]
    target.append(float(reference[5]))
    for key, q, (low, high) in zip(JOINTS, target, limits, strict=True):
        if not low <= q <= high:
            raise ValueError(f"{key} outside calibrated travel")
    return target


class MotorBridge(Monitor):
    """Synchronous single-target adapter for an explicitly enabled future runner.

    The dashboard uses only Monitor. No connect, torque, lease or release operations.
    No automatic retry, background queue, or output-cap approval.
    """

    def __init__(self, owner, *, output=False):
        super().__init__(owner)
        self.output = output
        self._gate = threading.Lock()
        self._busy = threading.Lock()
        self._stopped = threading.Event()

    def _command(self, action, **payload):
        if self.output is not True:
            raise RuntimeError("Motor output disabled")
        return request("/manual/command", dict(owner=self.owner, action=action, payload=payload))

    @staticmethod
    def _check(s):
        if (s.get("robot_name") != "SO-101-Arm" or not s["active"] or not s["connected"]
                or s["demo"] or s["moving"] or s["mode"] != "pose" or set(s["owned"]) != set(JOINTS)
                or s["follow_mode"] or s["agent_lease"]["enabled"] or s["policy_follow"]["active"]
                or s["thermal_stop"] or s["fault_latched"] or s["heartbeat_lost"]
                or not s["cartesian"]["alignment_verified"] or s["cartesian"]["active"]
                or s["cartesian"]["visual"]["enabled"]):
            raise RuntimeError("LeLab needs verified, healthy, idle full-pose holding")

    def issue(self, action, stride, *, deadline):
        """One normalized step, relative to fresh feedback at rest. Deadline uses monotonic time."""
        def timely():
            if self._stopped.is_set():
                raise RuntimeError("Motor bridge stopped")
            if not math.isfinite(deadline) or time.monotonic() >= deadline:
                raise TimeoutError("Expired motor proposal")

        def send(action, **payload):
            # A hold during planning must also prevent a later apply.
            with self._gate:
                timely()
                return self._command(action, **payload)

        if self.output is not True or not self._busy.acquire(blocking=False):
            raise RuntimeError("Motor bridge disabled or busy")
        try:
            timely()
            initial = self.status()
            self._check(initial)
            if initial["cartesian"]["pending"] or initial["cartesian"]["staged_id"]:
                raise RuntimeError("LeLab already has a staged or pending route")
            s = send("cartesian_observe")
            self._check(s)
            c = s["cartesian"]
            q = c["source_q"]
            target = joint_target(q, action, stride, c["constraints"]["joint_limits"])
            settings = s["follow_settings"]
            caps = s["applied_output_caps"]
            speed = settings["velocity"]
            profile = dict(velocity=speed, acceleration=BOUNCE_ACCELERATION,
                           output_limit=min(settings["output_limit"], *(caps[k] for k in JOINTS[:5])),
                           gripper_output_limit=min(settings["gripper_output_limit"], caps["gripper"]),
                           gripper_contact=settings["gripper_contact"])
            key = uuid4().hex
            s = send("cartesian_stage", request_id=key, source_id=c["source"]["id"],
                     profile_id=c["profile_id"], waypoints=[q, target], speed=speed)
            while s["cartesian"]["pending"]:
                timely()
                time.sleep(.003)
                s = self.status()
            self._check(s)
            plan = s["cartesian"]
            if (plan["stage_error"] or not plan["staged_id"] or plan["staged_request_id"] != key
                    or plan["profile_id"] != c["profile_id"]):
                raise RuntimeError(plan["stage_error"] or "Route superseded")
            return send("apply_cartesian", plan_id=plan["staged_id"], confirmed=True, **profile)
        finally:
            self._busy.release()

    def hold(self):
        self._stopped.set()
        with self._gate:
            return self._command("cancel")
