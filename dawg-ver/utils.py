from scpi import set_trigger, set_scale
import time


def run_with_scale(start_scale, func, end_scale, *args, **kwargs):
    set_trigger()
    time.sleep(1)
    set_scale(start_scale)
    time.sleep(1)
    try:
        return func(*args, **kwargs)
    finally:
        set_scale(end_scale)
