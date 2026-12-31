"""CL1989. Opt-in contact list iteration for single-worker MuJoCo 3.17.0 courts."""
from contextlib import contextmanager
from unittest.mock import patch


def _contacts(contacts):
    # Match Python's sequence iteration in index order. Check the current length
    # at each read to avoid throwing across the C++ boundary at end of sequence.
    i = 0
    while i < len(contacts):
        yield contacts[i]
        i += 1


@contextmanager
def enabled():
    """Wrap one serial court or replay in a dedicated process.

    The binding class is shared across the interpreter. Use a separate process
    for independent stock checks. No MuJoCo dependency until context entry.
    """
    import mujoco

    contacts = getattr(mujoco._structs, "_MjContactList", None)
    if mujoco.__version__ != "3.17.0" or contacts is None or hasattr(contacts, "__iter__"):
        raise RuntimeError("Expected MuJoCo 3.17.0 with stock contact list iteration")
    with patch.object(contacts, "__iter__", _contacts, create=True):
        yield
