"""Positive end-of-stroke bias as a virtual joint specification.

The higher preload is a *new* load case, not inferred from the 68-strip
CAD, and the fingers are never locked. Extra end torques are target spring
requirements; the old inertial overlay is held fixed for comparability.
"""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from glove_profile import fixed_law
from glove_elastic import FE, PIP, DIP
from glove_bow import BASE
from glove_control import Glove

MCP=FE[1:]
MID=PIP[1:]
TIP=DIP[1:]
ASSISTED=np.array([0,1,2,4,9,10,11,12,13,14,15,16,18,19,20,21])
FLEX=np.sort(np.r_[0,2,4,MCP,MID,TIP])
PRE=BASE/"preload"


@dataclass(frozen=True)
class Target:
    root:float=.145
    mid:float=.142
    tip:float=.062
    oppose:float=.135
    base:float=.205
    thumb:float=.175
    ip:float=.060
    retention:float=.70
    damping:float=1.


DEFAULT=Target()


@lru_cache(maxsize=16)
def preload(target=DEFAULT):
    # Tail torque + a fraction of the original measured-in-simulation
    # stiffness profile. Extend the table to span thumb CMC flexion.
    law=fixed_law("free","thumb_base")
    q=np.deg2rad(np.arange(-320,1131)*.1)
    ref=law["q0"]+law["dq"]*np.arange(law["Nm"].shape[1])
    base={j:np.interp(q,ref,y) for j,y in zip(law["joints"],law["Nm"],strict=True)}
    stiffness={0:.07,**{int(j):.013 for j in TIP}}
    end={0:110.,2:80.,4:100.,**{int(j):90. for j in MCP},**{int(j):100. for j in MID},**{int(j):80. for j in TIP}}
    residual={0:target.oppose,2:target.thumb,4:target.ip,
        **{int(j):target.root for j in MCP},**{int(j):target.mid for j in MID},**{int(j):target.tip for j in TIP}}
    drag={0:.043,1:.045,2:.039,4:.018,**{int(j):.049 for j in MCP},**{int(j):.026 for j in MID},**{int(j):.011 for j in TIP}}
    curves=[]
    damping=[]
    for j in ASSISTED:
        if j in residual:
            lim=np.deg2rad(end[j])
            if j in stiffness:
                span=stiffness[j]*(lim-q)
            else:
                span=target.retention*(base[j]-np.interp(lim,q,base[j]))
            t=residual[j]+span
        elif j==1:
            t=base[j]+target.base
        else:
            t=base[j]
        curves.append(t)
        damping.append(drag.get(j,.006)*target.damping)
    T=np.stack(curves)
    energy=np.c_[np.zeros(len(T)),-np.cumsum(.5*(T[:,1:]+T[:,:-1])*np.diff(q),axis=1)]
    energy-=energy.min(1)[:,None]
    return dict(joints=ASSISTED.copy(),Nm=T,J=energy,q0=q[0],dq=q[1]-q[0],Ns=np.array(damping),
                drag=np.zeros_like(T),name="constant residual plus elastic curve")


def passive(target=DEFAULT,scale=1.):
    return Glove(preload(target),elastic=scale,viscous=1.)
