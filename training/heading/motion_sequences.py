"""Paired, reproducible long receiver inputs before the firmware stick ramp."""
import numpy as np


def sequence(seed,mirror=False,hz=200,seconds=18):
    rng = np.random.default_rng(seed)
    out = np.zeros((round(seconds*hz),4),dtype=np.int16)
    start,stop = round(.6*hz),len(out)-2*hz
    # Each sequence contains every family once, then samples extra transitions.
    order = list(rng.permutation(["spin","lean","lift","drive","arc","mix","stop","reverse"]))
    while start < stop:
        task = order.pop() if order else rng.choice(["spin","lean","arc","mix","reverse","stop"])
        def axis():
            return rng.choice([-1,1])*rng.choice([rng.integers(190,781),800])
        ch = np.zeros(4,dtype=int)
        duration = rng.uniform(.55,1.80)
        if task=="spin":
            ch[0] = axis()
            if rng.random()<.35:
                ch[2] = 800
        elif task=="lean":
            ch[3] = axis()
        elif task=="lift":
            ch[2] = axis()
        elif task=="drive":
            ch[1] = axis()
        elif task=="arc":
            ch[:2] = [axis(),axis()]
        elif task=="mix":
            ch[:] = rng.integers(-750,751,4)
        elif task=="reverse":
            ch[0] = axis()
            ch[3] = axis()
        else:
            duration = rng.uniform(.25,1.1)
        if task!="stop" and rng.random()<.22:
            duration = rng.uniform(.12,.38)
        if not order and rng.random()<.4:
            duration = rng.uniform(1.9,3.2)
        end = min(stop,start+round(hz*duration))
        out[start:end] = ch
        if task=="reverse":
            out[(start+end)//2:end] *= -1
        start = end
    if mirror:
        out[:,[0,3]] *= -1
    return 1000+out
