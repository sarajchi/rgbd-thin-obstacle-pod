#!/usr/bin/env python3
"""Reprocess 108 D435i trials with BOTH distances defined at the cylinder axis.
The original raw metadata names rear_clearance_mm and measured_rear_clearance_mm
are legacy labels; the experimenter confirmed they are centre-to-background gaps.
Zo is camera depth origin to cylinder axis. Zb = Zo + DeltaZ.
Reuses human-confirmed RGB endpoints, updates native-depth ROI and scoring bounds,
computes primary results and all five tolerance sensitivity levels from raw frames.
Never edits raw files or the original analysis directory.
"""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
N = 90
REF = 45
EPS_MM = 10.0
SPATIAL = 0.5
TEMPORAL = 0.5
DIAMETERS = (4, 8, 16, 32)
DISTANCES = (500, 1000, 1500)
CLEARANCES = (25, 100, 300)
PLAN_FIELDS = ("trial", "repeat", "d_mm", "Zo_mm", "rear_clearance_mm")
SAMPLES = (1, 4, 25, 60, 83, 108)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def json_write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    temp.replace(path)


def key(row):
    return tuple(int(row[k]) for k in PLAN_FIELDS[1:])


def load_plan(root):
    with (root / "plan.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = [{k: int(r[k]) for k in PLAN_FIELDS} for r in csv.DictReader(f)]
    expected = set(itertools.product((1, 2, 3), DIAMETERS, DISTANCES, CLEARANCES))
    if len(rows) != 108 or {r["trial"] for r in rows} != set(range(1, 109)) or set(map(key, rows)) != expected:
        raise ValueError("plan.csv does not contain the expected 108 unique trials.")
    return sorted(rows, key=lambda r: r["trial"])


def clock_check(ids, ts):
    return (ids.shape == ts.shape == (N,) and np.isfinite(ts).all()
            and np.all(np.diff(ids) == 1) and np.all((np.diff(ts) > 15) & (np.diff(ts) < 50))
            and abs(ts[-1] - ts[0] - (N-1)*1000/30) < 40)


def load_meta(a, r, cal):
    m = json.loads(a["metadata"].item())
    if any(m[k] != r[k] for k in PLAN_FIELDS):
        raise ValueError("Recorded metadata disagrees with the plan.")
    if m.get("pilot") is not False:
        raise ValueError("Not a main experimental trial.")
    if m.get("calibration") != cal:
        raise ValueError("Trial calibration differs from calibration.json.")
    for k in ("measured_Zo_mm", "measured_rear_clearance_mm"):
        if not math.isfinite(float(m[k])) or float(m[k]) <= 0:
            raise ValueError("Invalid measured geometry: " + k)
    return m


def roi_geometry(points, d, zo, cal):
    """RGB axis endpoints -> known axis-depth plane -> native depth pixel centres.

    The recorded depth and RGB distortion coefficients are zero. The transform is
    RealSense depth-to-RGB column-major rotation and translation in metres.
    Cylinder axis is approximated as lying in a plane at Zo.
    """
    dc, cc = cal["depth"], cal["rgb"]
    if any(abs(float(c)) > 1e-9 for c in dc["coeffs"]+cc["coeffs"]):
        raise ValueError("Nonzero distortion requires a distortion-aware projection.")
    R = np.asarray(cal["depth_to_rgb_rotation_column_major"], float).reshape(3,3,order="F")
    t = np.asarray(cal["depth_to_rgb_translation_m"], float)
    axis_z = zo/1000.0
    points = np.asarray(points, float)
    rgb_rays = np.column_stack(((points[:,0]-cc["ppx"])/cc["fx"],
                                (points[:,1]-cc["ppy"])/cc["fy"], np.ones(2)))
    rays = rgb_rays @ R
    shift = R.T @ t
    scale = (axis_z+shift[2])/rays[:,2]
    xyz = scale[:,None]*rays-shift
    uv = np.column_stack((dc["fx"]*xyz[:,0]/xyz[:,2]+dc["ppx"],
                          dc["fy"]*xyz[:,1]/xyz[:,2]+dc["ppy"]))
    # Use native depth pixel coordinates. Geometrically specified width, not depth returns.
    width = dc["fx"]*d/zo
    a,b = uv
    v=b-a
    vv=float(v@v)
    if vv < 4 or not np.isfinite(uv).all() or width <= 0:
        raise ValueError("Invalid projected axis segment.")
    x,y=np.meshgrid(np.arange(dc["width"]),np.arange(dc["height"]))
    dx,dy=x-a[0],y-a[1]
    along=(dx*v[0]+dy*v[1])/vv
    cross=np.abs(dx*v[1]-dy*v[0])/np.sqrt(vv)
    mask=(along>=0)&(along<=1)&(cross<=width/2)
    if not mask.any():
        raise ValueError("ROI contains no native depth pixel centres; review geometry.")
    return mask, uv, width


TOLERANCES = (5, 10, 20, 30, 50)


def bounds(zo,d,dz,epsilon):
    """Cylinder front surface at Zo-d/2; axis-depth tangent at Zo."""
    if dz <= d/2:
        raise ValueError("Cylinder intersects the background plane")
    zb = zo+dz
    return zo-d/2-epsilon, min(zo+epsilon,(zo+zb)/2)


def median_nonzero(x):
    v=x[x>0]
    return float(np.median(v)) if v.size else None


def annotation_overlay(rgb,points,d,zo,cal,path):
    """RGB-only evidence for visually checking the corrected centre-based outline."""
    pts=np.asarray(points,float)
    line=pts[1]-pts[0]
    normal=np.array([-line[1],line[0]])/np.linalg.norm(line)
    width=cal['rgb']['fx']*d/zo
    q=np.array([pts[0]+normal*width/2,pts[1]+normal*width/2,
                pts[1]-normal*width/2,pts[0]-normal*width/2])
    x0=max(0,int(np.floor(q[:,0].min()-15)));x1=min(rgb.shape[1],int(np.ceil(q[:,0].max()+16)))
    y0=max(0,int(np.floor(q[:,1].min()-12)));y1=min(rgb.shape[0],int(np.ceil(q[:,1].max()+13)))
    cropped=Image.fromarray(rgb[y0:y1,x0:x1]).resize(((x1-x0)*4,(y1-y0)*4),resample=Image.Resampling.NEAREST)
    draw=ImageDraw.Draw(cropped)
    off=np.array([x0,y0]);corners=[tuple(x) for x in (q-off)*4]
    draw.line(corners+[corners[0]],fill='#00ff66',width=2)
    draw.line([tuple(x) for x in (pts-off)*4],fill='#ffcc00',width=1)
    cropped.save(path)


def process_trial(root,r,cal,a,overlay_dir):
    n=r['trial'];name=f'T{n:03d}'
    with np.load(root/'trials'/(name+'.npz'),allow_pickle=False) as raw:
        m=load_meta(raw,r,cal)
        depth=raw['depth'];rgb=raw['rgb']
        if depth.shape != (N,480,848) or depth.dtype != np.uint16:
            raise ValueError('Unexpected depth array shape or dtype')
        if rgb.shape != (N,480,640,3) or rgb.dtype != np.uint8:
            raise ValueError('Unexpected RGB array shape or dtype')
        for k in ('depth','rgb'):
            if not clock_check(raw[k+'_id'],raw[k+'_ms']):
                raise ValueError(k+' frame continuity or timing check failed')
    d=float(r['d_mm']);zo=float(m['measured_Zo_mm']);dz=float(m['measured_rear_clearance_mm'])
    if not (a['diameter_mm']==d and a['measured_Zo_mm']==zo and a.get('reference_frame')==REF):
        raise ValueError('Existing annotation does not match recorded geometry/reference frame')
    pts=np.asarray(a['rgb_axis_endpoints'],float)
    if pts.shape!=(2,2) or not np.isfinite(pts).all() or not (0<=pts[:,0]).all() or not (pts[:,0]<640).all() or not (0<=pts[:,1]).all() or not (pts[:,1]<480).all() or pts[1,1]<=pts[0,1]:
        raise ValueError('Invalid existing RGB endpoint annotation')
    # Corrected axis plane and width. Reuse independent RGB endpoints, not measured depth.
    mask,uv,width=roi_geometry(pts,d,zo,cal)
    # Recreate the historical offset mask solely to quantify changes; never use it for scoring.
    oldmask,_,_=roi_geometry(pts,d,zo+d/2,cal)
    changed=int(np.count_nonzero(mask^oldmask));union=int(np.count_nonzero(mask|oldmask))
    values=depth[:,mask].astype(float)*float(cal['depth_scale_m'])*1000.0
    scale=cal['depth_scale_m']*1000.0
    zb=zo+dz;zf=zo-d/2
    lo,hi=bounds(zo,d,dz,EPS_MM)
    # Calculate all five tolerances from the same corrected ROI and raw depth samples.
    sensitivities=[];primary_fraction=None;primary_hit=None
    desc=dict(trial=n,repeat=r['repeat'],d_mm=r['d_mm'],Zo_mm=r['Zo_mm'],centre_clearance_mm=r['rear_clearance_mm'])
    for eps in TOLERANCES:
        lower,upper=bounds(zo,d,dz,eps)
        fraction=((values>0)&(values>=lower)&(values<=upper)).mean(axis=1)
        hits=fraction>=SPATIAL
        sensitivities.append(dict(trial=n,d_mm=d,Zo_mm=zo,centre_clearance_mm=dz,tolerance_mm=eps,successful_frames=int(hits.sum()),detected=int(hits.mean()>=TEMPORAL)))
        if eps==EPS_MM:
            primary_fraction=fraction;primary_hit=hits
    fx=float(cal['depth']['fx']); B=float(cal['baseline_mm'])
    row=dict(desc,filename=name+'.npz',detected=int(primary_hit.mean()>=TEMPORAL),
                 measured_Zo_mm=zo,measured_centre_clearance_mm=dz,diameter_used_mm=d,
                 front_depth_mm=zf,centre_depth_mm=zo,background_depth_mm=zb,delta_Z_mm=dz,
                 projected_width_px=fx*d/zo,disparity_difference_px=fx*B*(1/zo-1/zb),
                 roi_pixels=int(mask.sum()),legacy_roi_pixels=int(oldmask.sum()),roi_changed_pixels=changed,
                 roi_IoU=float(np.count_nonzero(mask&oldmask)/union),depth_lower_mm=lo,depth_upper_mm=hi,
                 successful_frames=int(primary_hit.sum()),frame_success_fraction=float(primary_hit.mean()),
                 mean_spatial_fraction=float(primary_fraction.mean()))
    frames=[dict(trial=n,frame=i,valid_fraction=float(primary_fraction[i]),frame_detected=int(primary_hit[i])) for i in range(N)]
    yy,xx=np.nonzero(mask);y0,y1=np.quantile(yy,[.2,.6]).astype(int);x0,x1=int(xx.min()),int(xx.max())
    left=depth[:,y0:y1+1,max(0,x0-26):max(0,x0-7)].astype(float)*scale
    right=depth[:,y0:y1+1,min(depth.shape[2],x1+8):min(depth.shape[2],x1+27)].astype(float)*scale
    lmed,rmed=median_nonzero(left),median_nonzero(right);nz=values[values>0]
    diag=dict(trial=n,d_mm=d,Zo_mm=zo,centre_clearance_mm=dz,expected_Zb_mm=zb,
              roi_nonzero_fraction=float(np.mean(values>0)),roi_median_mm=median_nonzero(values),
              left_background_median_mm=lmed,right_background_median_mm=rmed,
              left_background_minus_expected_mm=None if lmed is None else lmed-zb,
              right_background_minus_expected_mm=None if rmed is None else rmed-zb,
              roi_p10_mm=float(np.percentile(nz,10)) if nz.size else None,
              roi_p90_mm=float(np.percentile(nz,90)) if nz.size else None)
    updated=dict(a,native_depth_roi_pixels=int(mask.sum()),native_depth_width_px=float(width),
                 axis_depth_mm=zo,geometry_reference='camera_to_cylinder_axis; axis_to_background',
                 native_depth_axis_endpoints=uv.tolist(),legacy_native_depth_roi_pixels=int(oldmask.sum()),
                 roi_changed_pixels=changed,roi_IoU=row['roi_IoU'])
    if overlay_dir is not None:annotation_overlay(rgb[REF],pts,d,zo,cal,overlay_dir/(name+'.png'))
    return row,frames,diag,sensitivities,updated


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--annotations',type=Path,help='Defaults to Experiments/analysis/roi_annotations.json')
    ap.add_argument('--out',type=Path,help='Defaults to Experiments/analysis_axis; original analysis is protected')
    args=ap.parse_args();root=args.root.resolve();out=(args.out or root/'analysis_axis').resolve()
    if out in (root,root/'analysis',root/'trials') or (root/'trials') in out.parents or (root/'analysis') in out.parents:
        raise ValueError('Use a new output directory, not the raw trials or original analysis directory.')
    source=(args.annotations or root/'analysis'/'roi_annotations.json').resolve()
    if source==out/'roi_annotations.json':raise ValueError('Input and output annotations must be separate')
    annotations=json.loads(source.read_text(encoding='utf-8'))
    expected={f'T{i:03d}' for i in range(1,109)}
    if set(annotations)!=expected:raise ValueError('Expected exactly 108 existing RGB annotations')
    if {p.stem for p in (root/'trials').glob('T*.npz')}!=expected:raise ValueError('Expected exactly T001.npz–T108.npz')
    rows=load_plan(root);cal=json.loads((root/'trials'/'calibration.json').read_text(encoding='utf-8'))
    out.mkdir(parents=True,exist_ok=True);overlays=out/'roi_overlays';overlays.mkdir(exist_ok=True)
    print('Reprocessing raw trials; output:',out,flush=True)
    results=[];frames=[];diag=[];sensitivity=[];updated={}
    for r in rows:
        name=f'T{r["trial"]:03d}'
        try:
            row,f,diagnostics,s,a=process_trial(root,r,cal,annotations[name],overlays)
        except Exception as exc:
            raise RuntimeError(f'{name} failed; no complete updated CSV set was written: {exc}') from exc
        results.append(row);frames.extend(f);diag.append(diagnostics);sensitivity.extend(s);updated[name]=a
        print(f'{name}: {row["successful_frames"]:2d}/90 frames; detected={row["detected"]}; ROI pixels={row["roi_pixels"]}',flush=True)
    write_csv(out/'trial_results.csv',results);write_csv(out/'frame_results.csv',frames)
    write_csv(out/'depth_diagnostics.csv',diag);write_csv(out/'tolerance_sensitivity.csv',sensitivity)
    json_write(out/'roi_annotations.json',updated)
    json_write(out/'calibration.json',cal)
    summary=dict(geometry_reference='camera_to_axis; axis_to_background',
                 trials=len(results),frames=len(frames),detections=sum(r['detected'] for r in results),
                 primary_tolerance_mm=EPS_MM,changed_roi_masks=sum(r['roi_changed_pixels']>0 for r in results),
                 sensitivity={str(e):sum(r['detected'] for r in sensitivity if r['tolerance_mm']==e) for e in TOLERANCES},
                 original_annotations=source.name)
    json_write(out/'summary.json',summary)
    print('\nCOMPLETE:',json.dumps(summary,indent=2));print('Review corrected RGB overlays; then analyse the new trial/frame tables.')


if __name__=='__main__':main()
