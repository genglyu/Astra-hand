"""High-risk motion checks for a fixed-end glove, including passive closure."""

import argparse
from collections import Counter
from multiprocessing import get_context
from time import monotonic

import numpy as np
from glove_bow import BASE
from glove_clear import path_times
from glove_fit import Screen
from glove_fixed import Frame
from glove_sample import wrist
from glove_model import write_json


def branch(name):
    source=BASE/"bench"/"relax"/(name+".npz")
    q=np.load(source)["q"]
    d=Frame()
    obs=wrist()
    s=Screen(datum=d)
    # The first impact is rapid. Also include each joint's first velocity
    # extremum, every 4 ms while closing fast, and the final dwell.
    v=np.diff(q,axis=0)
    peaks=np.argmax(abs(v),axis=0)
    times=set(path_times(q,0,len(q)-1,step_deg=2.5,advance=150))
    times.update(map(int,peaks))
    times.update(range(0,350,6))
    times=sorted(times)
    freq=Counter()
    samples=[]
    t0=monotonic()
    for t in times:
        hits=s.test(q[t],soft=True,measure=.25,objects=obs)
        freq.update(hits)
        if hits:
            samples.append(dict(t_ms=t,hits=hits))
    report=dict(run=name,checked_ms=times,count=len(times),hits=len(samples),events=samples,
                frequency=dict(freq),minima=s.minima)
    print(name,len(times),len(samples),freq.most_common(4),round(monotonic()-t0,2),flush=True)
    write_json(BASE/"fit"/(name+".json"),report)
    return name


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--cases",nargs="+",default=[f"{k}_free_100_0" for k in ("extended","ready")])
    o=p.parse_args()
    with get_context("spawn").Pool(o.jobs) as pool:
        pool.map(branch,o.cases)
