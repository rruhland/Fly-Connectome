"""Recover a short downward streak without altering the detector's seed."""


def small_recovery(tracker,stamp,image):
    """An extra low-saturation search only for a missed, recently held small ball.

    Called after the usual detector returned None. Do not seed the next
    search with a recovered mark, and never override a real detection.
    """
    if tracker.seed is None:
        return None
    when,anchor = tracker.seed
    x,y,r = anchor
    if not (11.<=r<15. and 0.<stamp-when<.115):
        return None
    mark = tracker.recover(image,anchor)
    if mark is None:
        return None
    u,v,_ = mark
    if abs(u-x)<.85*r and .2*r<v-y<7.*r:
        return mark
    return None
