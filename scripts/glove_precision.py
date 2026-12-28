"""Paired random tracking, disturbance, dwell, delay and saturation trials."""

import argparse
from dataclasses import replace
import json
from multiprocessing import get_context
from time import monotonic
import numpy as np
from glove_accuracy import ROOT,Case,simulate,describe,MODES,Gains
from glove_model import write_json
from glove_servo import STEADY,GUARDED


def protocol(n,seed,phase):
    rng=np.random.default_rng(seed)
    if phase=="nominal":
        for end in ("work","edge","micro","hold"):
            dur,dwell={"hold":(100,15000),"micro":(230,1300)}.get(end,(780,1300))
            for mode in MODES:
                if end in ("hold","micro") and mode not in ("local","motion"):
                    continue
                yield f"{end}_{mode}",Case(end=end,duration=dur,dwell=dwell),mode,True
        yield "work_bare",Case(bare=True),"local",True
        yield "arch_local",Case(loaded=False),"local",True
        yield "arch_edge",Case(loaded=False,end="edge"),"local",True
        yield "arch_position",Case(loaded=False),"position",True
        yield "repeated",Case(cycles=12),"local",True
        yield "static",Case(duration=100,dwell=15000,end="hold",noise_deg=0.,quantum_deg=0.,bias_deg=0.),"local",True
        return
    if phase=="delay":
        for t in (0,2,4,8,12,16,24,32,40,48,64,80,100,120):
            for k in (1.,.84,1.16):
                c=Case(seed=seed,encoder_ms=t,transmit_ms=4,estimate_ms=4,scale=k,friction=.85,kd=.85,noise_deg=.05,bias_deg=.05,dwell=2800)
                yield f"{t:03}_{round(100*k)}",c,"local",True
        return
    for i in range(n):
        scale=rng.uniform(.90,1.10)
        lag=int(rng.choice([0,2,4,6]))
        c=Case(seed=seed+i*101, scale=scale,scatter=.10,friction=rng.uniform(.70,1.30),damping=rng.uniform(-.25,.25),
            torque=rng.uniform(.94,1.06),kd=rng.uniform(.85,1.15),mass_error=rng.uniform(-.07,.07),
            encoder_ms=int(rng.integers(0,11)),transmit_ms=lag,estimate_ms=2,
            noise_deg=rng.uniform(.005,.045),bias_deg=rng.uniform(0.,.035),quantum_deg=rng.uniform(.005,.065),
            duration=int(rng.integers(590,1111)),dwell=1500,wrist=rng.uniform(-15.,15.),jitter=.85)
        if phase=="edge":
            c=replace(c,end="edge",jitter=0.)
            modes=("local","drive")
        elif phase=="challenge":
            c=replace(c,scale=rng.uniform(.80,1.20),scatter=.15,transmit_ms=int(rng.choice([4,8,12])),encoder_ms=int(rng.integers(8,25)),noise_deg=.06,bias_deg=.05,quantum_deg=.1,friction=rng.uniform(.50,1.50))
            modes=("local",)
        elif phase=="short":
            modes=("local",)
        else:
            modes=("local","motion")
        for mode in modes:
            yield f"{i:03}_{mode}",c,mode,i<2


def reduce(score):
    stats=score["windows"]
    out={k:float(max(w[k] for w in stats)) for k in ("movement_rms_deg","movement_p95_deg","movement_peak_deg","overshoot_deg",
            "worst_tail_abs_deg","worst_tail_pp_deg","all_joints_tail_abs_deg","all_joints_pp_deg","peak_amp_deg","motor_pp_Nm")}
    out["settle_ms"]=max((w["settle_ms"] if w["settle_ms"] is not None else 1.e5) for w in stats)
    out.update({k:score[k] for k in ("clips","firmware_violations","depth_mm","max_effort_ratio","max_velocity_ratio")})
    # Engineering screens, not supplier accuracy or safety ratings.
    out["quiet"]=bool(out["peak_amp_deg"]<.025 and out["worst_tail_pp_deg"]<.10)
    out["precise"]=bool(out["movement_rms_deg"]<=.5 and out["worst_tail_abs_deg"]<=.25 and out["overshoot_deg"]<=.5)
    out["valid"]=bool(not out["firmware_violations"] and out["depth_mm"]<=.01 and out["max_velocity_ratio"]<1. and out["max_effort_ratio"]<1.)
    out["pass"]=bool(out["quiet"] and out["precise"] and out["valid"])
    return out


def compile_rows(data):
    result={}
    for mode in sorted(set(v["mode"] for v in data.values())):
        group={k:reduce(v) for k,v in data.items() if v["mode"]==mode}
        keys=next(iter(group.values()))
        entries={}
        for k in keys:
            values=np.array([r[k] for r in group.values()])
            if values.dtype==bool:
                entries[k]=int(values.sum())
            else:
                v=np.quantile(values,[.50,.95,1.]).tolist()
                entries[k]=dict(median=v[0],p95=v[1],worst=v[2],mean=float(values.mean()),example=list(group)[int(values.argmax())])
        result[mode]=dict(n=len(group),**entries,rows=group)
    return result


def process(task):
    dest,g,(name,c,mode,record)=task
    row,raw=simulate(c,mode,g)
    if record:
        np.savez_compressed(dest/(name+".npz"),**raw)
    return name,row


def run(phase,n,seed,jobs,version,gains):
    out=ROOT/version/phase
    out.mkdir(exist_ok=True,parents=True)
    t=monotonic()
    tasks=[(out,gains,item) for item in protocol(n,seed,phase)]
    data={}
    with get_context("spawn").Pool(jobs) as pool:
        for name,row in pool.imap_unordered(process,tasks):
            data[name]=row
            if len(data)%20==0 or phase=="nominal":
                print(len(data),name,describe(row).tolist(),round(monotonic()-t,1),flush=True)
    data=dict(sorted(data.items()))
    result=compile_rows(data)
    write_json(out/"metrics.json",data)
    write_json(out/"summary.json",result)
    for k,a in result.items():
        print(phase,k,a["n"],a["quiet"],a["precise"],a["valid"],a["pass"],
              np.round([a[u]["p95"] for u in ("movement_rms_deg","overshoot_deg","worst_tail_abs_deg","worst_tail_pp_deg","peak_amp_deg","settle_ms")],4),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["random","nominal","edge","delay","challenge","short"])
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--seed",type=int,default=943051)
    p.add_argument("--version",default="v1")
    o=p.parse_args()
    run(o.phase,o.n,o.seed,o.jobs,o.version,{"v1":Gains(),"v2":STEADY}.get(o.version,GUARDED))
