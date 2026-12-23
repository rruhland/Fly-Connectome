"""Offline timing bounds for an idle feedback read at camera completion."""
from math import isfinite


def wake(previous,due,completed):
    """Model a camera event only while the owner is waiting for a held read.

    The event denotes an image already returned by the device, never a
    forecast. The ordinary deadline wins if it comes first. No earlier
    feedback, command or camera data is reused to choose an action.
    """
    if (previous.get("wrote") is not False or previous.get("retained")
            or previous.get("late") or previous["ref"]!=previous["issued"]
            or any(previous["request"]) or not isfinite(completed)
            or previous["sampled"]-previous["start"]>.014
            or not previous["ack"]<=completed<due):
        return due
    return min(due,max(previous["start"]+.022,completed))


def opportunity(previous,trigger,ready,frame,wrist=None,*,dispatch=.0005):
    """Matched one-read replay using the measured status and write costs.

    Only the idle start can change. The remaining recorded durations are
    scoring data. A wake-up that would miss a paired mark is a displaced
    opportunity, never evidence of an earlier release.
    """
    if not isfinite(dispatch) or dispatch<0:
        raise ValueError("Nonnegative finite dispatch delay required")
    stamp,end,native = frame
    if not native or not stamp<=end<=trigger["sampled"] or not trigger["wrote"]:
        raise ValueError("Expected a completed native frame and first active write")
    duration = trigger["sampled"]-trigger["start"]
    cost = trigger["ack"]-trigger["sampled"]
    start = wake(previous,ready,stamp+dispatch)
    sampled = start+duration
    interval = sampled-previous["sampled"]
    eligible = (previous["ack"]<=start and .016<=interval<=.055 and
                sampled>=end and (wrist is None or sampled>=wrist[1])
                and duration+cost<=.050)
    return dict(observed=trigger["ack"]-stamp,
                # These are timing bounds only. A real event listener would
                # still need the existing controls, fresh reads and checks.
                wait=trigger["sampled"]-end,
                after_detection=end-stamp+dispatch+duration+cost,
                after_camera_return=dispatch+duration+cost,
                wake=sampled+cost-stamp if eligible else None)
