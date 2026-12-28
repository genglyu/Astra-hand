"""Check a new receiving controller with byte-identical, already tested launches."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hand import ROOT
from pen_crosscheck import Verify
from pen_lab import BASE,plant
from pen_protocol import dump,checksum
from toss_eval import Palm,scenarios
from toss_hold import replay
from toss_policy import PRE, GATE
from toss_recheck import run_trial
from toss_shift import WithMount

def stats(rows):
    result={}
    for group in ["all","opposite","mixed","stress"]:
        r=[v for v in rows if group=="all" or v["group"]==group]
        large=[v for v in r if v["toss"] and v["turn_deg"]>=40]
        result[group]={
          "n":len(r),"toss":sum(v["toss"] for v in r),"valid":sum(v["valid"] for v in r),
          "retrieved":sum(v["retrieved"] for v in r),"home":sum(v["home"] for v in r),
          "large":len(large),"large_and_retrieved":sum(v["retrieved"] for v in large),
          "large_and_home":sum(v["home"] for v in large),
          **{k+"_p50":float(np.median([v[k] for v in r])) for k in ["turn_deg","rise_mm","distance_mm","angle_deg","flight_ms"]},
        }
    return result

def main(opt):
    old=json.loads((BASE/"recovery_rotate/result.json").read_text())
    seed=old["seed"]
    n=old["pairs_per_group"]
    baseline={(r["group"],r["pair"],np.sign(r["z"][1])):r for r in old["records"] if r["mode"]=="adaptive"}
    lab=Palm()
    lab.rig=WithMount(lab.rig)
    verify=Verify()
    base=plant()
    net=dict(np.load(opt.model))
    rows=[]
    out=opt.folder
    out.mkdir(exist_ok=True,parents=True)
    try:
        for group,i,z,x,s in scenarios(n,seed):
            name=(group,i,np.sign(z[1]))
            old_trial=baseline[name]
            if old_trial["seed"]!=s: raise ValueError("Use all original pairs for a matched test.")
            record=i==0
            info,trace=run_trial(lab,base,net,z,x,s,"nominal_feedback",True,cycles=1)
            act=trace["commands"]
            launch=sha256(act[PRE//2:(PRE+GATE)//2].tobytes()).hexdigest()
            if launch!=old_trial["lift_digest"]: raise ValueError(f"Lift differs at {name}")
            reconstructed=replay(net,trace["pixels"],trace["encoders"],extracted=True)
            np.testing.assert_allclose(act,reconstructed,rtol=0,atol=1e-9)
            shot=info["throws"][0]
            shot["toss"]=bool(shot["toss"] and shot["valid"] and info["ready"] and shot["depth_mm"]<1.3 and shot["speed"]<=1.0)
            row=dict(shot,group=group,pair=i,z=z,seed=s,lift_digest=launch,
                     previous_retrieved=old_trial["retrieved"],previous_turn_deg=old_trial["axis_degrees"])
            if record:
                verify.physics(trace,"nominal",s)
                np.testing.assert_allclose(act,replay(net,trace["rgb"],trace["encoders"]),rtol=0,atol=1e-9)
                np.savez_compressed(out/f"{group}_{int(np.sign(z[1])):+d}.npz",**trace)
            verify.samples+=1
            rows.append(row)
            if len(rows)%80==0:print(len(rows),sum(v["retrieved"] for v in rows),flush=True)
            if opt.smoke and len(rows)>=4: break
    finally:lab.close()
    if opt.smoke:return
    metrics=stats(rows)
    print(metrics["all"])
    dump(out/"result.json",{"records":rows,"stats":metrics,"seed":seed,"pairs":n,"check":verify.stats(),"model_sha256":checksum(opt.model),"matched_lifts":len(rows)})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=BASE/"cradle")
    p.add_argument("--model",type=Path,default=ROOT/"models/pen_toss_cradle.npz")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
