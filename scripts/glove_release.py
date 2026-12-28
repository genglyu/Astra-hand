"""Power-cut and no-contact checks for a double-clamped glove.

Uses native rotor inertia and Coulomb loss. The isolated side-axis check
borrows a single inertia diagonal at the open pose. It cannot certify the
whole mechanism. No arbitrary release torque and no object contact.
"""

import numpy as np
import mujoco as mj

from glove_bow import BASE
from glove_elastic import AA, FE, PIP
from glove_model import rotor,write_json
from glove_rig import OFF, OPEN_GAUGE, Trial, scene, bias
from spin import SPEED

CLOSE=np.r_[2,4,FE[1:],PIP[1:]]
FOLDER=BASE/"bench"/"relax"


def instrumented(design,friction,initial,angle=0.,t=4.):
    c=Trial(shape="short",design=design,angle=angle,system="thumb_base",fric=friction)
    m=scene(c,empty=True)
    m.opt.disableflags|=OFF
    d=mj.MjData(m)
    d.qpos[:]=initial
    mj.mj_forward(m,d)
    assert not d.ctrl.any()
    glove=bias(c)
    if d.ncon and d.contact.dist.min()<-1e-5:
        raise ValueError("Starting pose obstructed")
    if mj.get_mjcb_passive():
        raise RuntimeError("Unrelated callback")
    N=round(t/m.opt.timestep)
    q=np.empty((N+1,22))
    v=np.zeros_like(q)
    q[0]=initial
    motor=np.zeros((N,22))
    direct=0.
    pen=0.
    try:
        if glove:
            mj.set_mjcb_passive(glove.passive)
        for i in range(N):
            mj.mj_step(m,d)
            q[i+1]=d.qpos
            v[i+1]=d.qvel
            motor[i]=d.qfrc_actuator
            direct=max(direct,abs(d.qfrc_applied).max(),abs(d.xfrc_applied).max())
            pen=max(pen,-1000*d.contact.dist.min(initial=0.))
    finally:
        mj.set_mjcb_passive(None)
    assert not any(w.number for w in d.warning)
    assert direct==0. and not motor.any()
    # Vendor friction is a solver cost with regularized slip, not an
    # ideal static lock. Also log the residual rate in the last window.
    trial=dict(design=design,friction_scale=friction,gravity_angle=angle,time_s=t,
        motor_peak_Nm=float(abs(motor).max()),external_peak=float(direct),
        start_deg=np.rad2deg(initial).tolist(),last_deg=np.rad2deg(q[-1]).tolist(),
        half_second_deg=np.rad2deg(q[500]).tolist(),
        mean_FE_change_deg=float(np.mean(np.rad2deg((q[-1]-initial)[FE[1:]]))),
        mean_PIP_change_deg=float(np.mean(np.rad2deg((q[-1]-initial)[PIP[1:]]))),
        last_100ms_max_rate_deg_s=float(np.rad2deg(abs(v[-100:])).max()),
        peak_speed_fraction=float((abs(v)/SPEED).max()),
        peak_penetration_mm=float(pen),
        energy_released_J=float(glove.stored(q[0])-glove.stored(q[-1])) if glove else 0.,
        joints=[m.joint(j).name for j in range(22)])
    return trial,q,v


def isolated():
    c=Trial(design="free",system="thumb_base")
    m=scene(c,empty=True)
    d=mj.MjData(m)
    d.qpos[:]=OPEN_GAUGE
    mj.mj_forward(m,d)
    M=np.zeros((22,22))
    mj.mj_fullM(m,d,M)
    a=AA[1]
    J=M[a,a]
    loss=m.dof_frictionloss[a]
    damping=m.dof_damping[a]
    results=[]
    for sign in (-1.,1.):
        for deg in (3.,6.,10.,12.,15.,18.,20.):
            q0=q=np.deg2rad(deg*sign)
            w=0.
            dt=0.0001
            # Stand-alone nonsmooth rotor with true stiction, unloaded.
            # Implicit dry-friction and viscous step, explicit elasticity.
            for _ in range(30000):
                tau=rotor(q)[0]
                u=w*J+dt*tau
                w=np.sign(u)*max(0.,abs(u)-dt*loss)/(J+dt*damping)
                q+=dt*w
                if w==0.:
                    break
            results.append(dict(start_deg=deg*sign,restoring_Nm=float(rotor(q0)[0]),
                      last_deg=float(np.rad2deg(q)),speed=float(w),travels=bool(q!=q0)))
    return dict(inertia_kg_m2=J,friction_Nm=loss,damping_Nms=damping,trials=results)


def main():
    FOLDER.mkdir(exist_ok=True,parents=True)
    tests={}
    for tag,q in (("extended",np.zeros(22)),("ready",OPEN_GAUGE)):
        for design in ("stock","free"):
            for loss,angle in ((1.,0.),(1.,90.),(1.,-90.),(.5,0.),(1.5,0.)):
                x,h,v=instrumented(design,loss,q,angle=angle)
                key=f"{tag}_{design}_{loss*100:g}_{angle:g}"
                tests[key]=x
                np.savez_compressed(FOLDER/(key+".npz"),q=h,v=v)
                print(key,np.round([x["mean_FE_change_deg"],x["mean_PIP_change_deg"],x["last_100ms_max_rate_deg_s"],x["peak_speed_fraction"]],3),
                     np.round(x["last_deg"][:5],1),flush=True)
    a=isolated()
    write_json(FOLDER/"metrics.json",dict(empty=tests,rotor=a))
    print("isolated",a["friction_Nm"],[round(x["last_deg"],2) for x in a["trials"]],flush=True)


if __name__=="__main__":
    main()
