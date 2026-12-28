"""Compliance and duty cycle sensitivity of a fixed-strip glove.

Equivalent elastic rotation represents the series compliance of *both*
mounts along one joint coordinate. It does not model peeling or plasticity.
The half-pack counterfactual retains full inertia to isolate the torque law.
"""

from dataclasses import replace
import json
import csv

import numpy as np
from glove_elastic import FE,AA
from glove_bow import BASE, ROOT, MIDDLE, THUMB, TIP, BASAL, bank
from glove_model import write_json
from glove_rig import Trial,SHAPES,OPEN_GAUGE,scene,bias
from glove_study import SameLoad, rne
from glove_profile import fixed_law
from demo import check_commands
from spin import LOW,HIGH

FOLDER=BASE/"bench"/"sensitivity"
BOW={int(j):p for i in FE[1:] for j,p in ((i,ROOT),(i+2,MIDDLE))}
BOW.update({1:BASAL,2:THUMB,4:TIP})


def release_curve(j,profile,mode):
    if j not in BOW:
        x=profile["q0"]+profile["dq"]*np.arange(profile["Nm"].shape[1])
        y=profile["Nm"][profile["joints"].index(j)]
        return x,y
    p=BOW[j]
    w=bank(p)
    x=w["angles"]
    t=w["torques"]
    if mode=="odd":
        t=t[:,::2]
    elif mode=="even":
        t=t[:,1::2]
    y=t.sum(1)
    if p is BASAL:
        y-=np.interp(0.,x,y)
    return x,y


def compliant(a,j,prof,mode,K,ratio):
    x,y=release_curve(j,prof,mode)
    if j in BOW:
        y=y*(ratio**3)
    if K is None:
        return np.interp(a,x,y)
    # In static equilibrium q_s = q + tau/K. Interpolate in
    # q = q_s - tau(q_s)/K. K is aggregate, N m per radian.
    z=x-y/K
    if np.any(np.diff(z)<=0.):
        raise ValueError("series curve is not invertible")
    if np.any((a<z[0]-1e-6)|(a>z[-1]+1e-6)):
        raise ValueError((j,mode,K,'table ends',a.min(),a.max(),z[0],z[-1]))
    return np.interp(a,z,y)


def analyze(phase,shape):
    root=BASE/"bench"/"thumb_base"/phase
    v=json.loads((root/(shape+"_stock.json")).read_text())
    c=Trial(**v['trial'])
    with np.load(root/(shape+"_stock.npz")) as f:
        rec=SameLoad(c,dict(f))
    delta=rec.inverse("free")-rec.baseline
    current=rec.ref
    raw=np.mean(np.sum(current**2,1))
    rated_raw=np.mean(np.sum((current/rec.limits)**2,1))
    prof=fixed_law("free","thumb_base")
    data={}
    ref_by_motor={}
    def predict(key,mode="all",K=None,ratio=1.,mask=None):
        efforts=np.zeros_like(rec.q)
        for j in prof["joints"]:
            if mask is None or j in mask:
                efforts[:,j]=compliant(rec.q[:,j],j,prof,mode,K,ratio)
        net=current+delta-efforts
        ctrl=rec.q+(net+rec.kd*rec.v)/rec.kp
        x2=np.mean(np.sum(net**2,1))
        limit=np.mean(np.sum((net/rec.limits)**2,1))
        rms=np.sqrt((net**2).mean(0))
        data[key]=dict(sum_mean_Nm2=x2,total_reduction_pct=(1.-x2/raw)*100.,
            normalized_reduction_pct=(1.-limit/rated_raw)*100.,rms_Nm=rms.tolist(),
            max_mount_twist_deg=0. if K is None else np.rad2deg(np.max(abs(efforts))/K),
            peak_Nm=abs(net).max(),peak_ratio=float((abs(net)/rec.limits).max()),
            saturation=int((abs(net)>rec.limits).sum()),
            violations=check_commands(rec.names,ctrl,np.vstack((rec.q,rec.q[-1]))),
            soft_box=int(np.sum((ctrl<LOW)|(ctrl>HIGH))))
        return efforts
    spring=predict("rigid")
    np.testing.assert_allclose(data["rigid"]["sum_mean_Nm2"],v["identical"]["free"]["sum_mean_Nm2"],atol=1.e-9)
    for K in (.25,.5,1.,2.,5.,10.,20.):
        predict(f"k_{K:g}",K=K)
    for r in (.95,1.05):
        predict(f"gauge_{100*r:g}pct",ratio=r)
    for mode in ("odd","even"):
        predict(mode,mode=mode)
    for k,mask in {"no_basal":set(prof["joints"])-{1},"only_basal":{1},"only_flexion":set(BOW)-{1},"inertia":set()}.items():
        predict(k,mask=mask)
    for j,name in enumerate(rec.names):
        before=np.mean(current[:,j]**2)
        after=data["rigid"]["rms_Nm"][j]**2
        ref_by_motor[name]=dict(stock_rms_Nm=before**.5,glove_rms_Nm=after**.5,
            spring_mean_Nm=spring[:,j].mean(),change_Nm2=before-after,
            normalized_change=(before-after)/rec.limits[j]**2,limit_Nm=rec.limits[j])
    return dict(raw_Nm2=raw,scaled_raw=rated_raw,samples=len(current),modes=data,motors=ref_by_motor)


def free_air(q):
    # Quasi-static load, zero velocity and acceleration. No object.
    result={}
    for name in ("stock","free"):
        c=Trial(design=name,system="thumb_base")
        m=scene(c,empty=True)
        import mujoco as mj
        d=mj.MjData(m)
        mj.mj_forward(m,d)
        tau=np.empty(22)
        rne(m,d,q,np.zeros(22),np.zeros(22),tau)
        d.qpos[:]=q
        mj.mj_forward(m,d)
        assist=bias(c)
        energy=0.
        if assist:
            tau[assist.indices]-=assist.torque(q,np.zeros(22))
            energy=float(assist.stored(q))
        cmd=q+tau/m.actuator_gainprm[:,0]
        result[name]=dict(gravity_and_elastic_Nm=tau.tolist(),sum_Nm2=tau@tau,stored_J=energy,
             maximum_ratio=float(max(abs(tau)/m.actuator_forcerange[:,1])),
             outside_inner_box=np.flatnonzero((cmd<LOW)|(cmd>HIGH)).tolist(),
             self_penetration_mm=max(0.,-1000*d.contact.dist.min(initial=0.)))
    return result


def main():
    FOLDER.mkdir(exist_ok=True,parents=True)
    air={"ready":free_air(OPEN_GAUGE),"extended":free_air(np.zeros(22))}
    penalty=air['ready']['free']['sum_Nm2']-air['ready']['stock']['sum_Nm2']
    output={"air":air,"interpretation":"same state and external contact load. No measured current. Half-pack and gauge sweeps hold inertia fixed."}
    data=[]
    for phase in ("main","sensitivity"):
        output[phase]={}
        for shape in SHAPES:
            case=analyze(phase,shape)
            improvement=case["raw_Nm2"]-case["modes"]["rigid"]["sum_mean_Nm2"]
            case["open_penalty_Nm2"]=penalty
            case["required_hold_fraction_excluding_transitions"]=float(penalty/(penalty+improvement))
            print(phase,shape,np.round([case['modes'][k]['total_reduction_pct'] for k in ('rigid','odd','even','no_basal','k_0.5','k_2','gauge_95pct','gauge_105pct')],2),round(case["required_hold_fraction_excluding_transitions"],4),flush=True)
            output[phase][shape]=case
            for motor,x in case["motors"].items():
                data.append(dict(condition=phase,gauge=shape,joint=motor,**x))
    write_json(FOLDER/"mounts.json",output)
    with (FOLDER/"per_joint.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


if __name__=="__main__":
    main()
