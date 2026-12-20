"""Keep a free Render instance from idling out (it sleeps after ~15 min without inbound traffic).

A daemon thread pings this app's own PUBLIC url every few minutes, which counts as inbound traffic.
Runs only when RENDER_EXTERNAL_URL is set (i.e. on Render) or KEEPALIVE_URL is given.
Note: it cannot wake a service that is already asleep -- use an external pinger for that.
"""
import logging
import os
import threading
import time

import requests

log = logging.getLogger("keepalive")
_started = False


def start():
    global _started
    base = os.environ.get("KEEPALIVE_URL") or os.environ.get("RENDER_EXTERNAL_URL")
    if _started or not base or os.environ.get("KEEPALIVE", "1") == "0":
        return False
    _started = True
    url = base.rstrip("/") + "/healthz"
    interval = max(60, int(os.environ.get("KEEPALIVE_SECONDS", "600")))   # default 10 min

    def loop():
        time.sleep(60)                      # let the server finish booting
        while True:
            try:
                r = requests.get(url, timeout=20)
                log.info("keepalive %s -> %s", url, r.status_code)
            except Exception as e:
                log.warning("keepalive failed: %s", e)
            time.sleep(interval)

    threading.Thread(target=loop, daemon=True, name="keepalive").start()
    return True
