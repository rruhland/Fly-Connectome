"""The monitor and read-only local clients use one loopback address."""
import os

PORT = int(os.environ.get("BOUNCE_MONITOR_PORT", "8790"))
if PORT not in (8788,8789,8790):
    raise ValueError("Choose local monitor port 8788, 8789 or 8790")
ADDRESS = ("127.0.0.1", PORT)
HOST = "%s:%s" % ADDRESS
ORIGIN = "http://"+HOST
