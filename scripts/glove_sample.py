"""Posture and wrist-accessory screening for fixed arches. Dimensions in mm."""

import argparse
from collections import Counter
from multiprocessing import get_context
from time import monotonic

import mujoco as mj
import numpy as np
import trimesh as tm

from glove_bow import BASE
from glove_elastic import AA
from glove_fit import Screen, Surface
from glove_fixed import Frame
from glove_model import write_json
from glove_parts import fixed
from pick_device import firmware, limits
from t800_dual import ADAPTER
from wrist_sensor import LOW,R,parts


def wrist(left=False):
    guides={}
    for label,r,a,b in ADAPTER:
        guides[label]=tm.creation.cylinder(radius=r,height=b-a,sections=96).apply_translation([0,0,.5*(a+b)])
    start,center,lens=parts(LOW,flange=True)
    guides.update(
        stalk=tm.creation.capsule(radius=2.5,height=np.linalg.norm(center-start),count=[24,32],transform=None).apply_transform(
                fixed((start+center)*.5)@tm.geometry.align_vectors([0,0,1],center-start)),
        camera=tm.creation.box(extents=(14.,14.,10.),transform=fixed(center,R)),
        lens=tm.creation.cylinder(radius=4.5,height=2.9,sections=48,transform=fixed(lens,R))
    )
    objects=[]
    for key,mesh in guides.items():
        if left:
            mesh.apply_transform(np.diag([1.,-1.,1.,1.]))
        s=Surface(mesh)
        s.name="wrist_"+key
        s.pose(np.eye(4))
        objects.append(s)
    return objects


def project(q):
    return firmware(np.tile(q,2),np.tile(q,2),limits())[:22]


def valid(f,q):
    f.d.qpos[:]=q
    mj.mj_forward(f.m,f.d)
    return f.d.contact.dist.min(initial=0.)>=-1.e-5


def samples(d,n,seed):
    yield "zero",np.zeros(22)
    for i in range(5):
        for sign in (-1,1):
            q=np.zeros(22)
            q[i]=d.m.jnt_range[i,int(sign>0)]
            v=project(q)
            if valid(d,v):
                yield "isolated",v
    for i in (0,1):
        for j in (0,1):
            for k in (0,1):
                for l in (0,1):
                    q=np.zeros(22)
                    q[:5]=d.m.jnt_range[np.arange(5),[i,j,k,l,k]]
                    v=project(q)
                    if valid(d,v):
                        yield "corner",v
    rng=np.random.default_rng(seed)
    seen=0
    for _ in range(100*n):
        v=project(rng.uniform(*d.m.jnt_range.T))
        if not valid(d,v):
            continue
        yield "random",v
        seen+=1
        if seen==n:
            break
    if seen!=n:
        raise RuntimeError("Not enough native collision-free samples")


def run(args):
    o,left=args
    d=Frame(left=left,index=o.index,system=o.system)
    watch=Screen(datum=d)
    accessories=wrist(left)
    start=monotonic()
    cases=[]
    group=Counter()
    rejected=Counter()
    recovered=Counter()
    freq=Counter()
    for kind,q in samples(d,o.n,o.seed+int(left)):
        contacts=watch.test(q,measure=o.measure,soft=True,objects=accessories)
        group[kind]+=1
        row=dict(kind=kind,q=q.tolist(),contacts=contacts)
        if contacts:
            freq.update(contacts)
            rejected[kind]+=1
            # A pose-space feasibility test only. The path to a projected
            # pose must be checked independently before a controller uses it.
            ok=False
            for alpha,beta in ((.75,1.),(.5,1.),(.25,1.),(0.,1.),(1.,.5),(.5,.5),(0.,.5),(0.,.0)):
                trial=q.copy()
                trial[AA]*=alpha
                trial[[1,3]]*=beta
                v=project(trial)
                if valid(d,v) and not watch.test(v,soft=True,objects=accessories):
                    row.update(projection=v.tolist(),scale=[alpha,beta],change_deg=float(np.max(abs(np.rad2deg(v-q)))))
                    recovered[kind]+=1
                    ok=True
                    break
            if not ok:
                row.update(projection=None)
        cases.append(row)
        if len(cases)%20==0 or kind=="zero":
            print(d.side,len(cases),dict(rejected),dict(recovered),contacts[:2],round(monotonic()-start,1), flush=True)
    meta=dict(index=o.index,system=o.system,seed=o.seed+int(left),hand=d.side,requested=dict(group),hits=dict(rejected),projected=dict(recovered),freq=dict(freq),minima=watch.minima,cases=cases)
    write_json(BASE/"fit"/f"{o.prefix}{o.system}_{o.index}_{d.side}.json",meta)
    return d.side,group,rejected,recovered


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prefix",default="")
    p.add_argument("--system",default="thumb_base")
    p.add_argument("--index",default="free")
    p.add_argument("--n",type=int,default=200)
    p.add_argument("--seed",type=int,default=8843755)
    p.add_argument("--measure",type=float,default=.5)
    p.add_argument("--jobs",type=int,default=2)
    o=p.parse_args()
    with get_context("spawn").Pool(o.jobs) as pool:
        for result in pool.imap_unordered(run,[(o,False),(o,True)]):
            print(result,flush=True)
