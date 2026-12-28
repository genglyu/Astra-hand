"""Reverse branch and first contact under a quasi-static dorsal probe.

This is NOT a post-contact or snap-through model. The first interference,
loss of stability or departure from the model's applicability stops a run.
"""

import numpy as np
from scipy.optimize import brentq
from shapely.geometry import LineString

from glove_bow import BASE,PACKS
from glove_fit import Screen,Surface,close,intersects
from glove_fixed import Frame,pairs
from glove_parts import Piece
from glove_model import write_json


def inverse_shape(a,q,n=72):
 D,Dq,alpha=a.geometry(q)
 u=np.linspace(0.,1.,n+1)
 def shape(k):return alpha*(1-2*u)+k*np.sin(2*np.pi*u)
 def loss(k):
  t=shape(k)
  return np.mean(np.cos((t[:-1]+t[1:])*.5))-D/a.length
 choices=np.linspace(-5.,-.001,100)
 k=[brentq(loss,k1,k2) for k1,k2 in zip(choices,choices[1:]) if loss(k1)*loss(k2)<0]
 for g in k:
  try:
   r=a.solve(q,n,seed=np.r_[shape(g)[1:-1],50.,0.])
   if r["rise"]<-.5:return r
  except RuntimeError:pass
 return None


def probe(p,q,n=96):
    # Loading normal to the chord through the outer strip centre. Adjacent
    # strips are unloaded until the first meeting. Forces in N, lengths mm.
    k=p.count-1
    a=p.layer(k)
    inner=p.layer(k-1).solve(q,n)
    below=LineString(p.tabs(inner["xy"],q,k-1))
    base=a.solve(q,n)
    direction=np.array([np.sin(q/2),np.cos(q/2)])
    def shape(force,seed):
        s=a.solve(q,n,seed=seed,inward_N=force)
        x=LineString(p.tabs(s["xy"],q,k))
        s["delta"]=(base["xy"][n//2]-s["xy"][n//2])@direction
        s["gap"]=x.distance(below)-a.gauge
        s["N"]=force
        return s
    def summary(s,stop):
        return dict(stop=stop,force_N=s["N"],inner_gap_mm=s["gap"],
                    movement_mm=s["delta"],peak_MPa=max(s["stress"]),margin=s["margin"])
    prev=shape(0.,base["seed"])
    assert prev["gap"]>0.
    for force in np.geomspace(.0005,20.,56):
        try:
            s=shape(force,prev["seed"])
        except RuntimeError:
            return summary(prev,"continuation_stop")
        if s["gap"]<=0.:
            lo,hi=prev["N"],force
            for _ in range(20):
                m=shape(.5*(lo+hi),prev["seed"])
                if m["gap"]<=0.:
                    hi=m["N"]
                else:
                    lo=m["N"]
            return summary(m,"adjacent_contact" if m["margin"]>0. else "nonpositive_stability")
        if max(s["stress"])>1375.:
            return summary(s,"stress_screen")
        if s["margin"]<=0.:
            return summary(s,"nonpositive_stability")
        if s["delta"]<prev["delta"]-1.e-6 or s["delta"]-prev["delta"]>3.:
            return summary(prev,"discontinuous")
        prev=s
    return summary(prev,"limit")


def invert(watch,i,p,q,layer=0,n=96):
    d=watch.datum
    k,j,off=next((h,j,z) for pack,h,_,j,z in pairs(i,d.system,d.index) if pack==p)
    v=np.zeros(22)
    v[j]=q
    d.pose(v)
    F=d.frames(i)
    for x in watch.arm:
        x.pose(d.move[x.body])
    others=[]
    for piece in d.module(i,flex=False):
        s=Surface(piece.mesh())
        s.name=piece.name
        s.pose(F[piece.holder])
        others.append(s)
    a=p.layer(layer)
    inv=inverse_shape(a,q,n)
    if inv is None:
        return dict(found=False)
    line=p.tabs(inv["xy"],q,layer)
    line[:,0]+=off
    route=LineString(line)
    obs=[]
    if route.is_simple:
        poly=route.buffer(a.gauge/2,cap_style="flat",join_style="mitre")
        piece=Piece("inverted",k,"root",poly,-a.width*.5,a.width*.5,"y")
        s=Surface(piece.mesh())
        s.pose(F[k])
        arms=watch.arm+others
        for _,j in close([s],arms,0.):
            if intersects(s,arms[j]):
                obs.append(arms[j].name)
    natural=a.solve(q,n)
    return dict(found=True,margin=inv["margin"],max_MPa=max(inv["stress"]),rise_mm=inv["rise"],
                self_crossing=not route.is_simple,intersections=sorted(set(obs)),
                torque_Nm=inv["torque"],delta_mJ=1.e3*(inv["energy"]-natural["energy"]))


def main():
    watch=Screen(datum=Frame())
    report={}
    for p in PACKS:
        finger=4 if p.key.startswith("t") else 1
        values=[]
        for t in np.unique(np.r_[np.linspace(p.minimum,p.maximum,11),0.]):
            q=np.deg2rad(t)
            r=probe(p,q)
            alt=invert(watch,finger,p,q)
            values.append(dict(angle_deg=t,probe=r,inverted=alt))
        report[p.key]=values
        for item in values:
            r=item["probe"]
            v=item["inverted"]
            print(p.key,round(item["angle_deg"],1),r["stop"],np.round([r["force_N"],r["movement_mm"],r["peak_MPa"]],4),
                  round(v.get("margin",-100.),1),v.get("intersections"), flush=True)
    write_json(BASE/"fit"/"probe.json",report)


if __name__=="__main__":
    main()
