"""Utilidades compartidas por las pruebas del laboratorio."""

import time


def wait_until(cond, timeout=20.0, interval=0.01):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(interval)
    return cond()
