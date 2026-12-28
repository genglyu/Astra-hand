"""Numerical and kinematic checks for the double-clamped glove. No fitted data."""

import json

import numpy as np
import shapely as sh
from scipy.spatial import cKDTree

from glove_bow import BASE, PACKS, bank, interpolate
from glove_elastic import OUT, SCALE
from glove_fixed import Frame, pairs
from glove_model import write_json, rotor
from glove_parts import transform


def check_pack(p):
    x = bank(p)
    n = int(x["n"])
    angles = x["angles"]
    rev_err = span_err = target_err = work_err = 0.0
    convergence = np.zeros(4)
    # Continue from the folded position to the most extended angle.
    # The instance here starts independently of the forward sweep.
    for layer in range(p.count):
        a = p.layer(layer)
        seed = None
        for i in range(len(angles) - 1, -1, -1):
            q = angles[i]
            r = a.solve(q, n, seed=seed, stability=False)
            seed = r["seed"]
            pos = x["positions"][i,layer]
            rev_err = max(rev_err, abs(r["xy"] - pos).max())
            span = np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()
            span_err = max(span_err, abs(span - a.length))
            tip = np.array([a.a*np.cos(q)+a.h*np.sin(q), -a.a*np.sin(q)+a.h*np.cos(q)])
            target_err = max(target_err, np.linalg.norm(tip-pos[-1]))
    for i in np.rint(np.linspace(0, len(angles)-1, 9)).astype(int):
        q = angles[i]
        err = []
        for j in range(p.count):
            a = p.layer(j)
            h = 1e-5
            A = a.solve(q-h, n, stability=False)["energy"]
            B = a.solve(q+h, n, stability=False)["energy"]
            work_err = max(work_err, abs((A-B)/(2*h)-x["torques"][i,j]))
            f = a.solve(q, 2*n)
            err.append([
                f["torque"]-x["torques"][i,j],
                max(f["stress"])-x["stress"][i,j],
                np.max(np.linalg.norm(f["xy"][::2]-x["positions"][i,j],axis=1)),
                f["margin"]-x["margin"][i,j],
            ])
        E = np.asarray(err)
        convergence = np.maximum(convergence, np.r_[abs(E[:,0].sum()),abs(E[:,1:]).max(0)])
    # The controller and the display use interpolated data between stations.
    mid_err = np.zeros(3)
    for q in 0.5*(angles[1:]+angles[:-1]):
        tips = interpolate(x, q, "positions")
        L = np.linalg.norm(np.diff(tips, axis=1), axis=2).sum(1)
        t = 0.
        for j, pos in enumerate(tips):
            a = p.layer(j)
            r = a.solve(q,n,stability=False)
            t += r["torque"]
            mid_err[:2] = np.maximum(mid_err[:2], [abs(a.length-L[j]), np.linalg.norm(pos[-1]-r["xy"][-1])])
        mid_err[2] = max(mid_err[2], abs(t-interpolate(x,q,"torque")))
    assert x["margin"].min()>0 and x["gap"].min()>0
    assert max(rev_err,span_err,target_err,work_err)<1e-7
    assert np.all(mid_err < [0.01,0.003,0.0003]), (p.key,mid_err)
    return dict(n=n, samples=len(angles)*p.count, reverse_mm=rev_err, span_mm=span_err, target_mm=target_err,
        virtual_work_Nm=work_err, min_local_eigenvalue=x["margin"].min(),
        double_n_max_error=dict(torque_Nm=convergence[0],stress_MPa=convergence[1],shape_mm=convergence[2],margin=convergence[3]),
        midpoint_interpolation=dict(span_mm=mid_err[0],target_mm=mid_err[1],torque_Nm=mid_err[2]),
        worst_surface_gap_mm=x["gap"].min(),
        lowest_assembly_clearance_if_each_layer_0p05_mm_toward_neighbor_and_5pct_thicker=x["gap"].min()-.1-.05*p.first.gauge)


def check_ends(left):
    d=Frame(left=left,index="free")
    worst = np.zeros(4)
    count=0
    rng = np.random.default_rng(40627071)
    Q=np.vstack([np.zeros(22), d.m.jnt_range.T, rng.uniform(*d.m.jnt_range.T, size=(80,22))])
    for q in Q:
        d.pose(q)
        for i in d.digits:
            f=d.frames(i)
            for p,a,b,j,dx in pairs(i,d.system,d.index):
                A=f[a]
                B=f[b]
                axis=q[j]
                for k in range(p.count):
                    arc=p.layer(k)
                    xy=p.trace(axis,k)
                    points=np.c_[xy[:,0]+dx,np.zeros(len(xy)),xy[:,1]]
                    actual=transform(points[[0,1,-2,-1]],A)
                    v=arc.a+p.grip*np.cos(arc.beta)
                    z=arc.h-p.grip*np.sin(arc.beta)
                    target=np.vstack((
                        transform(np.array([[dx-v,0,z],[dx-arc.a,0,arc.h]]), A),
                        transform(np.array([[arc.a,0,arc.h],[v,0,z]]),B)))
                    worst=np.maximum(worst,np.linalg.norm(actual-target,axis=1))
                    count+=1
    assert max(worst)<0.004,worst
    return dict(poses=len(Q), strip_pairs=count, max_attachment_mm=worst.tolist())


def loops(path, reference=False):
    # Extract the true T6 mesh boundary, including additional boundary
    # nodes introduced by the unstructured mesher. Sample each edge at
    # four points with the quadratic basis, not just its vertex chord.
    with np.load(path) as z:
        tri=z["cells"]
        x=z["X" if reference else "x"]*SCALE
    edges=tri[:,[[0,1,3],[1,2,4],[2,0,5]]].reshape(-1,3)
    _,idx,c=np.unique(edges[:,2],return_index=True,return_counts=True)
    table={a:(b,m) for a,b,m in edges[idx[c==1]]}
    rings=[]
    u=np.arange(4)/4
    N=np.array([(1-u)*(1-2*u),u*(2*u-1),4*u*(1-u)]).T
    while table:
        i=next(iter(table))
        start=i
        e=[]
        while True:
            j,h=table.pop(i)
            e.extend(N@x[[i,j,h]])
            i=j
            if i==start:
                break
        rings.append(np.array(e))
    rings.sort(key=lambda r:-sh.Polygon(r).area)
    geom=sh.Polygon(rings[0],rings[1:])
    assert len(rings)==4 and geom.is_valid
    return rings,geom


def radial_gap(path, reference=False):
    """Find opposed walls of a spiral void, ignoring local neighbours.

    Samples are stationed along the two long void contours. Restrict to
    near-normal, mutual-facing pairs with a connector lying in the void.
    This reports a sampled gap, not a certified minimum over all angles.
    """
    rings,geometry=loops(path,reference)
    longest=sorted(rings,key=lambda h:-len(h))[:2]
    best=(10.,None)
    for line in longest:
        ring=sh.LineString(np.vstack((line,line[0])))
        coords=sh.get_coordinates(sh.line_interpolate_point(ring,np.linspace(0.,ring.length,8000,endpoint=False)))
        t=np.roll(coords,-1,axis=0)-np.roll(coords,1,axis=0)
        t/=np.linalg.norm(t,axis=1)[:,None]
        d=cKDTree(coords).query_pairs(.65,output_type="ndarray")
        a,b=d.T
        valid=np.minimum(b-a,len(t)-(b-a))*ring.length/len(t)>1.0
        a,b=a[valid],b[valid]
        v=coords[a]-coords[b]
        dist=np.linalg.norm(v,axis=1)
        dot=lambda u,w:np.einsum('ij,ij->i',u,w)
        mask=(dot(t[a],t[b])<-.98)&(np.abs(dot(t[a],v))<0.05*dist)&(np.abs(dot(t[b],v))<0.05*dist)
        i=np.flatnonzero(mask)
        i=i[np.argsort(dist[i])]
        if len(i):
            cut=0.5*(coords[a[i]]+coords[b[i]])
            free=~sh.contains_xy(geometry,cut[:,0],cut[:,1])
            if np.any(free):
                j=i[np.argmax(free)]
                if dist[j]<best[0]:
                    best=(dist[j],coords[[a[j],b[j]]].tolist())
    assert best[1] is not None
    return dict(boundary_valid=True,sampled_gap_mm=best[0],where_mm=best[1])


def check_spiral():
    folder=OUT/"fea"
    a=json.loads((folder/"rotor.json").read_text())
    b=json.loads((folder/"fine.json").read_text())
    angles=np.deg2rad([r["angle_deg"] for r in b["rows"]])
    t,e=rotor(angles)
    T,E=rotor(angles,source="fine")
    stress=np.interp(angles,*np.array(sorted((np.deg2rad(r["angle_deg"]),r["peak_MPa"]) for r in a["rows"])).T)
    assert np.all(t*angles<0) and np.all(e>0)
    assert all(row["no_crossing"] and row["min_det"]>0 for run in (a,b) for row in run["rows"])
    tests={key:radial_gap(folder/("fine_"+key+".npz")) for key in ("+20","-20","+22","-22")}
    tests["0"]=radial_gap(folder/"fine_+20.npz",True)
    return dict(gaps=tests,torque_error_pct=max(abs(t/T-1))*100,
        energy_error_pct=max(abs(e/E-1))*100, stress_error_pct=max(abs(stress/np.array([r["peak_MPa"] for r in b["rows"]])-1))*100,
        peak_MPa=max(r["peak_MPa"] for r in b["rows"]))


if __name__=="__main__":
    report={}
    for p in PACKS:
        row=check_pack(p)
        report[p.key]=row
        print(p.key,row,flush=True)
    for left in (False,True):
        name="left" if left else "right"
        report[name]=check_ends(left)
        print(name,report[name],flush=True)
    report["spiral"]=check_spiral()
    print("spiral",report["spiral"],flush=True)
    write_json(BASE/"fit"/"check.json",report)
