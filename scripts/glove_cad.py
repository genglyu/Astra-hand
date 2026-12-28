"""STEP assembly, DXF profiles and stock list of the two-ended arch glove.

STEP uses the Wave palm frame, unit mm. The STEP contains only the added
hardware. No copies of the hand meshes, no adhesive remaining volume,
no automatic machining compensation. Section planes are labelled in BOM.
"""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
from time import monotonic

import numpy as np
from glove_elastic import DIGITS, DEPTH, SCALE, SPIRAL
from glove_parts import AXIS, MATERIAL, smaller, planar
from glove_bow import BASE, PACKS
from glove_fixed import Frame, clamp, pairs
from glove_model import write_json

DEST=BASE/"cad"
NAMES=(*DIGITS,"thumb")


def table(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stock(d):
    rows=[]
    for i in d.digits:
        for p,u,v,j,origin in pairs(i,d.system,d.index):
            for k in range(p.count):
                s=p.layer(k)
                rows.append(dict(
                    digit=NAMES[i],id=f"{p.key}_strip_{k+1:02d}",
                    axis=d.m.joint(j).name,
                    layer_inner_to_outer=k+1,thickness_mm=s.gauge,width_mm=s.width,
                    cut_mm=round(s.length+2*p.grip,6),free_mm=round(s.length,6),
                    each_fixed_mm=p.grip,exit_a_mm=round(s.a,6),exit_h_mm=round(s.h,6),
                    ramp_deg=s.angle,stress_free_radius_mm=round(1/s.curvature,7) if s.curvature else "flat",
                    mass_g=round((s.length+2*p.grip)*s.width*s.gauge*MATERIAL["root"][1],6),
                    anchor_A=d.m.body(d.parents[i][u]).name,anchor_B=d.m.body(d.parents[i][v]).name,
                ))
    return rows


def drawing(label):
    import ezdxf
    doc=ezdxf.new("R2010",units=ezdxf.units.MM)
    doc.header["$MEASUREMENT"]=1
    for key,color in (("CONTOUR",7),("NO_CUT",4),("LABEL",8),("MOUNT",3),("STRIP",30),("DATUM",5)):
        doc.layers.add(key,color=color)
    ms=doc.modelspace()
    def text(s,x,y,h=1.3):
        ms.add_text(s,height=h,dxfattribs={"layer":"LABEL"}).set_placement((x,y))
    def poly(v,key="CONTOUR"):
        ms.add_lwpolyline(v,format="xy",close=True,dxfattribs={"layer":key})
    def save(path):
        doc.saveas(str(path))
        reopened=ezdxf.readfile(path)
        if reopened.units!=ezdxf.units.MM:
            raise ValueError("mm expected")
        audit=reopened.audit()
        assert not audit.has_errors
        return dict(name=path.name,entities=len(reopened.modelspace()))
    text(label,0.,-8.,1.65)
    return ms,text,poly,save


def dxf(dst,d,rows):
    files=[]
    directory=dst/"profiles"
    directory.mkdir(exist_ok=True)
    # One profile per stock thickness. Numbered labels live outside the strip.
    for pk in PACKS:
        rec=[x for x in rows if x["id"].startswith(pk.key+"_")]
        if not rec:
            continue
        ms,text,poly,save=drawing("mm | "+pk.description+f" | t={pk.first.gauge:.3f} | cut CONTOUR only | template, no kerf")
        y=0.
        for x in rec:
            w=x["width_mm"]
            z=x["cut_mm"]
            poly([(0,y),(z,y),(z,y+w),(0,y+w)])
            for s in (pk.grip,z-pk.grip):
                ms.add_line((s,y),(s,y+w),dxfattribs={"layer":"NO_CUT"})
            text(f"{x['digit']} {x['id']}   {z:.4f} x {w:.2f}",z+3.,y+.5*w-.7)
            y+=w+2.5
        files.append(save(directory/f"{pk.key}_flat_stock.dxf"))
    ms,text,poly,save=drawing(f"mm | AA return insert | depth {DEPTH:.3f} | prototype cut, 1 per finger | CONTOUR only")
    shape=smaller(planar())
    for ring in [shape.exterior,*shape.interiors]:
        poly(list(ring.coords)[:-1])
    files.append(save(directory/"spread_return.dxf"))
    ms,text,poly,save=drawing("mm | comb clamp sections | local s,h plane | CONTOUR nominal, inspect before tool compensation")
    for i,p in enumerate(PACKS):
        for j,side in enumerate((-1,1)):
            x=clamp(p,side,"local")
            origin=np.array([j*42.,i*22.])
            delta=origin-np.array(x.poly.bounds[:2])
            for ring in (x.poly.exterior,*x.poly.interiors):
                poly(np.asarray(ring.coords)[:-1]+delta)
            text(f"{x.name}  width={x.hi-x.lo:.2f}",origin[0],origin[1]-2.6)
    files.append(save(directory/"comb_sections.dxf"))
    ms,text,poly,save=drawing("mm | assembly profiles, not for cutting | proximal frame | unloaded joints at indicated angles")
    for i,p in enumerate(PACKS):
        for j,deg in enumerate((p.minimum,0.0 if p.key=="tc" else 40.,p.maximum)):
            q=np.deg2rad(deg)
            offset=np.array([j*142.+55.,i*147.+46.])
            for side in (-1,1):
                a=clamp(p,side,"temp")
                pts=np.asarray(a.poly.exterior.coords)[:-1]
                if side==1:
                    c,s=np.cos(q),np.sin(q)
                    pts=pts@np.array([[c,-s],[s,c]])
                poly(pts+offset,"MOUNT")
            for k in range(p.count):
                ms.add_lwpolyline(p.trace(q,k)+offset,format="xy",dxfattribs={"layer":"STRIP","const_width":p.first.gauge})
            ms.add_circle(offset,1.4,dxfattribs={"layer":"DATUM"})
            text(f"{p.key}   {deg:g} deg",offset[0]-33.,offset[1]-39.,3.)
    files.append(save(directory/"fixed_ends_kinematics.dxf"))
    return files


@lru_cache(maxsize=256)
def shape(piece,left):
    import cadquery as cq
    import shapely as sh
    # Extrude exactly the same CAD polygons used by the interference check.
    # This retains planar facets on the sampled spring neutral section.
    def point(v,w):
        return np.array([*v,w])[AXIS[piece.axis]]
    def wire(ring):
        pts=np.asarray(ring.coords)[:-1]
        return cq.Wire.makePolygon([tuple(point(v,piece.lo)) for v in pts],close=True)
    area=sh.geometry.polygon.orient(piece.poly,sign=1.)
    outer=wire(area.exterior)
    inside=[wire(r) for r in area.interiors]
    vec=point([0.,0.],piece.hi-piece.lo)
    body=cq.Solid.extrudeLinear(outer,inside,tuple(vec))
    if left:
        body=body.mirror("XZ")
    if not body.isValid() or len(body.Solids())!=1:
        raise ValueError(f"{piece.name} produced invalid solid")
    volume=body.Volume()
    target=area.area*(piece.hi-piece.lo)
    np.testing.assert_allclose(volume,target,rtol=1e-6,atol=1e-6,err_msg=piece.name)
    return body


def location(G,left):
    import cadquery as cq
    from OCP.gp import gp_Trsf
    H=G.copy()
    if left:
        H[:,1]*=-1.
    np.testing.assert_allclose(np.linalg.det(H[:3,:3]),1.,atol=1.e-7)
    t=gp_Trsf()
    t.SetValues(*H[:3,:].ravel())
    return cq.Location(t)


def readback(path,n,volume,bounds):
    import cadquery as cq
    import gc
    t=monotonic()
    data=cq.importers.importStep(str(path)).solids().vals()
    if len(data)!=n:
        raise ValueError((path,len(data),n))
    vols=[]
    boxes=[]
    for j,body in enumerate(data):
        if not body.isValid():
            raise ValueError((path,j,"invalid solid on readback"))
        vols.append(body.Volume())
        b=body.BoundingBox()
        boxes.append([(b.xmin,b.ymin,b.zmin),(b.xmax,b.ymax,b.zmax)])
    boxes=np.array(boxes)
    limits=np.vstack((boxes[:,0].min(0),boxes[:,1].max(0)))
    np.testing.assert_allclose(sum(vols),volume,rtol=5.e-6)
    np.testing.assert_allclose(limits,bounds,atol=3.e-5)
    del data
    gc.collect()
    return dict(solids=n,valid=True,checked_volume_mm3=sum(vols),checked_bounds_mm=limits.tolist(),
                size_bytes=path.stat().st_size,seconds=round(monotonic()-t,1))


def step(dst,d):
    import cadquery as cq
    time0=monotonic()
    assembly=cq.Assembly(name=f"Wave01_{d.side}_{d.index}_{d.system}")
    bill=[]
    G={}
    styles={}
    names=set()
    volume=0.
    bounds=np.stack([np.full(3,np.inf),np.full(3,-np.inf)])
    for i in d.digits:
        F=d.frames(i)
        for p in d.module(i):
            label=f"{NAMES[i]}_{p.name}"
            assert label not in names
            names.add(label)
            if p.kind not in styles:
                styles[p.kind]=cq.Color(*(np.array(list(bytes.fromhex(p.color[1:])))/255.))
            solid=shape(p,d.left)
            H=F[p.holder]
            assembly.add(solid,name=label,loc=location(H,d.left),color=styles[p.kind])
            verts=p.mesh().vertices@H[:3,:3].T+H[:3,3]
            bounds[0]=np.minimum(bounds[0],verts.min(0))
            bounds[1]=np.maximum(bounds[1],verts.max(0))
            v=p.poly.area*(p.hi-p.lo)
            volume+=v
            G[label]=H.tolist()
            bill.append(dict(
                item=label,frame=p.holder,body=d.m.body(d.parents[i][p.holder]).name,
                material_group=p.kind,axis=p.axis,start_mm=p.lo,end_mm=p.hi,volume_mm3=round(v,6),
                density_g_cm3=round(MATERIAL[p.kind][1]*1000,4),mass_g=round(p.grams,7),
                note="flexible; see stock and anchors" if p.kind in ("root","middle") else "nominal bedding" if p.kind=="pad" else ""))
        print(d.side,i,len(bill),round(monotonic()-time0,2),flush=True)
    key=f"wave01_{d.side}"
    table(dst/(key+"_bom.csv"),bill)
    write_json(dst/(key+"_transforms_mm.json"),G)
    ref=BASE/"model"/f"{d.side}_{d.index}_{d.system}.json"
    masses=json.loads(ref.read_text())
    total=sum(row["mass_g"] for row in bill)
    np.testing.assert_allclose(total,masses["grams"],atol=1e-5)
    assert len(bill)==len(masses["parts"])
    path=dst/(key+".step")
    assembly.export(str(path),mode="default",write_pcurves=False)
    print("saved",path,path.stat().st_size,round(monotonic()-time0,2),flush=True)
    check=readback(path,len(bill),volume,bounds)
    info=dict(path=path.name,system=d.system,index=d.index,frame="Wave neutral palm",units="mm",
            volume_mm3=volume,mass_g=total,bounds_mm=bounds.tolist(),readback=check)
    write_json(dst/(key+"_check.json"),info)
    print("checked",d.side,check,flush=True)


def main(o):
    o.out.mkdir(exist_ok=True,parents=True)
    d=Frame(left=o.left,index="free",system="thumb_base")
    if not o.step_only:
        rows=stock(d)
        assert len(rows)==68
        table(o.out/"fixed_strips.csv",rows)
        total=sum(x["mass_g"] for x in rows)
        ceramic=sum(p.grams for i in d.digits for p in d.module(i) if p.kind in ("root","middle"))
        np.testing.assert_allclose(total,ceramic,atol=1e-4)
        info=dict(sheet_mass_g=total,number=len(rows),spread_scale=SCALE,
            side_arms=2,depth_mm=DEPTH,ligament_mm=SPIRAL.radial*SCALE,
            drawings=dxf(o.out,d,rows))
        write_json(o.out/"profiles"/"check.json",info)
        print("DXF",info,flush=True)
    if not o.profiles_only:
        step(o.out,d)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--left",action="store_true")
    p.add_argument("--step-only",action="store_true")
    p.add_argument("--profiles-only",action="store_true")
    p.add_argument("--out",type=Path,default=DEST)
    main(p.parse_args())
