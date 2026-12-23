"""Retain a verified, unchanged six-servo profile during an active exchange."""


def idle_interval(previous,ref,stamp):
    """A short sampling gap during a verified stationary target, before play.

    No command interval, optical sample or motor update is fabricated. The
    current observation still has to pass the normal camera and output tests.
    """
    if not previous or previous.get("late") or previous.get("retained"):
        return False
    return (previous["wrote"] is False and previous["issued"]==previous["ref"]==list(ref)
            and not any(previous["request"]) and .008<=stamp-previous["sampled"]<=.085)


def retain_profile(follower, settings, raw, anchor, previous, joints):
    """Return True only for an already issued and still verified motion profile.

    The owner has just called holding_status(), obtaining the six encoder
    readings, goals and caps. The first write always uses stream_policy_pose.
    A retained tick still advances the learner with the verified reference.
    No write, ownership change, timer or background bus access occurs here.
    """
    if not (previous.get("wrote") or previous.get("retained")) or previous["late"]:
        return False
    if (len(joints)!=6 or set(joints)!=set(raw) or follower.owned!=set(joints)
            or follower.holding_targets!=raw or list(anchor)!=previous["issued"]
            or settings!=follower.motion_settings):
        return False
    caps = follower.applied_output_caps
    desired = {j:min(settings.output_for(j),follower.backup["Torque_Limit"][j])
               for j in joints}
    if caps!=desired or [caps[j] for j in joints]!=previous.get("output_caps_raw"):
        return False
    # Keep the calibration check that LeLab applies to active commands.
    # Confirm speed and acceleration rather than refreshing them blindly.
    settings.validate()
    if not follower.bus.is_calibrated:
        raise RuntimeError("The servo calibration changed")
    for name,value in (("Goal_Speed",settings.speed_raw),("Acceleration",settings.acceleration)):
        if follower.read(name)!=dict.fromkeys(joints,value):
            raise RuntimeError(f"Retained profile {name} readback mismatch")
    return True


def validate_retained(rows):
    """Reject a retained exchange without a preceding verified matching goal."""
    previous = None
    for row in rows:
        if "sensed" in row or "chosen" in row:
            if (not all(type(row.get(k)) in (int,float)
                        for k in ("sampled","sensed","chosen","before_write"))
                    or not row["sampled"]<=row["sensed"]<=row["chosen"]<=row["before_write"]):
                raise ValueError("Invalid sensing or decision timing")
        if row.get("retained"):
            if (row["retained"] is not True or row.get("wrote") is not False
                    or previous is None or previous.get("late")
                    or not (previous.get("wrote") or previous.get("retained"))
                    or row.get("ref")!=previous.get("issued") or row["issued"]!=row["ref"]
                    or len(row.get("output_caps_raw",()))!=6
                    or row["output_caps_raw"]!=previous.get("output_caps_raw")):
                raise ValueError("Invalid retained profile")
        previous = row
