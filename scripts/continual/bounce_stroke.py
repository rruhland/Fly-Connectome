"""Condition the initial table response on the preceding measured pitch travel."""
import math


def refresh_camera(weight):
    """Give a slower drive earlier access to marks, including the first drop."""
    return weight==0.


def lead(weight):
    """Up to 50 ms extra for a sluggish response, none for a fast one."""
    if not 0.<=weight<=1.:
        raise ValueError("Invalid pitch response")
    return 3.*(1.-weight)


def start_earlier(player,ticks):
    """Shift only the readout of the acquired inverse during the initial 100 ms.

    The two held exchanges consume ticks 0 through 2 of the table player.
    Preserve the optical deadline, flight updates and motor activation interval.
    """
    if not math.isfinite(ticks) or not 0.<=ticks<=3.:
        raise ValueError("Invalid stroke timing")
    if ticks==0.:
        return
    original = player.read

    def read(q):
        if player.tick>=9 or player.deadline<=player.tick:
            return original(q)
        deadline = player.deadline
        player.deadline = max(player.tick,deadline-ticks)
        try:
            return original(q)
        finally:
            player.deadline = deadline

    player.read = read
