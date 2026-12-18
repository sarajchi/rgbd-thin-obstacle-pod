#!/usr/bin/env python3
"""Reproduce comparison of predefined 10 mm and exploratory 50 mm depth tolerance
from corrected axis-reference trial and sensitivity tables. No raw reprocessing."""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import PercentFormatter
from matplotlib.path import Path as PolygonPath
from scipy.spatial import ConvexHull
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import brier_score_loss, log_loss
from scipy.optimize import linprog

DS=[4,8,16,32]; ZS=[500,1000,1500]; GS=[25,100,300]
GROUP=["d_mm","Zo_mm","centre_clearance_mm"]
MODELS={
    "Physical geometry":["diameter_used_mm","measured_Zo_mm","delta_Z_mm"],
    "Projected width":["projected_width_px"],
    "Geometry-aware":["projected_width_px","disparity_difference_px"],
}
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":10,
    "axes.labelsize":10,"axes.titlesize":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.linewidth":.7,"xtick.major.width":.7,"ytick.major.width":.7,
    "figure.facecolor":"white","savefig.facecolor":"white","pdf.fonttype":42})


def verify(trials,frames,calibration):
    d=pd.read_csv(trials); f=pd.read_csv(frames)
    cal=json.loads(Path(calibration).read_text())
    fx=float(cal["depth"]["fx"]); B=float(cal["baseline_mm"])
    required={"centre_clearance_mm","measured_centre_clearance_mm","centre_depth_mm","front_depth_mm","roi_changed_pixels"}
    if not required.issubset(d.columns) or "legacy_background_depth_mm" in d.columns:
        raise ValueError("Use the NEW analysis_axis/trial_results.csv, not the old trial table")
    zo=d.measured_Zo_mm; diam=d.diameter_used_mm; dz=d.measured_centre_clearance_mm
    if not np.allclose(d.centre_depth_mm,zo) or not np.allclose(d.front_depth_mm,zo-diam/2):
        raise ValueError("Axis/front reference mismatch")
    if not np.allclose(d.background_depth_mm,zo+dz):raise ValueError("Background depth mismatch")
    if not np.allclose(d.delta_Z_mm,dz):raise ValueError("Centre clearance mismatch")
    if not np.allclose(d.projected_width_px,fx*diam/zo) or not np.allclose(d.disparity_difference_px,fx*B*(1/zo-1/(zo+dz))):
        raise ValueError("Projected geometry/calibration mismatch")
    lower=zo-diam/2-10; upper=np.minimum(zo+10,(zo+d.background_depth_mm)/2)
    if not (np.allclose(lower,d.depth_lower_mm) and np.allclose(upper,d.depth_upper_mm)):
        raise ValueError("Depth thresholds do not match the corrected centre-based criterion")
    if len(d)!=108 or set(d.trial)!=set(range(1,109)):raise ValueError("Expected 108 unique trials.")
    if len(f)!=9720 or f.duplicated(["trial","frame"]).any():raise ValueError("Expected 9720 unique frame rows.")
    if set(zip(d.d_mm,d.Zo_mm,d.centre_clearance_mm,d.repeat))!=set(itertools.product(DS,ZS,GS,[1,2,3])):
        raise ValueError("Expected complete factorial design with 3 repetitions.")
    if d.isna().any().any() or f.isna().any().any():raise ValueError("Unexpected missing values.")
    if set(f.trial)!=set(d.trial) or not (f.groupby("trial").frame.agg(lambda x:set(x)==set(range(90)))).all():raise ValueError("Bad frame indices.")
    if not f.valid_fraction.between(0,1).all() or not (f.frame_detected==(f.valid_fraction>=.5)).all():
        raise ValueError("Frame label does not match spatial criterion.")
    s=f.groupby("trial").frame_detected.sum(); mean=f.groupby("trial").valid_fraction.mean()
    v=d.set_index("trial")
    if not (v.successful_frames==s).all() or not (v.detected==(s>=45)).all():raise ValueError("Trial labels do not match temporal criterion.")
    if not np.allclose(v.mean_spatial_fraction,mean) or not np.allclose(v.frame_success_fraction,s/90):raise ValueError("Frame/trial summary disagreement.")
    if not np.allclose(d.background_depth_mm,d.measured_Zo_mm+d.measured_centre_clearance_mm):raise ValueError("Incorrect background depth.")
    if not np.allclose(d.delta_Z_mm,d.background_depth_mm-d.centre_depth_mm):raise ValueError("Incorrect centre-background difference.")
    d=d.sort_values(GROUP+["repeat"]).reset_index(drop=True)
    d["configuration"]=d.groupby(GROUP,sort=True).ngroup()
    return d,f


def separation(X,y):
    """LP check for complete or quasi-complete linear separation."""
    A=np.column_stack([np.ones(len(X)),StandardScaler().fit_transform(X)])*(2*y[:,None]-1)
    # Feasible nonzero signed-margin vector, with at least one strict margin.
    fit=linprog(-A.sum(axis=0), A_ub=-A,b_ub=np.zeros(len(A)),
                bounds=[(-1,1)]*A.shape[1],method="highs")
    return bool(fit.success and -fit.fun>1e-7)


def metric(y,p):
    b=np.clip((p*5).astype(int),0,4)
    ece=sum(np.mean(b==k)*abs(p[b==k].mean()-y[b==k].mean()) for k in range(5) if np.any(b==k))
    return dict(Brier=brier_score_loss(y,p),Log_Loss=log_loss(y,p,labels=[0,1]),ECE=float(ece))


def model_factory(C):
    return make_pipeline(StandardScaler(),LogisticRegression(C=C,tol=1e-10,max_iter=5000,solver="lbfgs"))


def fit(d,out,C):
    y=d.detected.to_numpy(int)
    if np.unique(y).size!=2:raise ValueError("Logistic modelling requires both outcomes.")
    splits=list(GroupKFold(n_splits=6).split(d,y,d.configuration))
    pred_table=d[["trial","d_mm","Zo_mm","centre_clearance_mm","repeat","detected"]].copy()
    results=[];coeff=[];models={};fold_sep=[]
    for name,cols in MODELS.items():
        X=d[cols]; p=np.empty(len(d));foldids=np.empty(len(d),int)
        for i,(train,test) in enumerate(splits,1):
            if np.unique(y[train]).size!=2:raise ValueError("Training fold has only one outcome.")
            sep=separation(X.iloc[train],y[train])
            fold_sep.append(dict(model=name,fold=i,separation=sep,train_hits=int(y[train].sum()),test_hits=int(y[test].sum())))
            fitted=model_factory(C).fit(X.iloc[train],y[train])
            p[test]=fitted.predict_proba(X.iloc[test])[:,1];foldids[test]=i
        pred_table["fold"]=foldids;pred_table[name]=p
        results.append(dict(Model=name,**metric(y,p)))
        model=model_factory(C).fit(X,y);models[name]=model
        scale,lr=model[0],model[-1];b=lr.coef_[0]/scale.scale_
        intercept=float(lr.intercept_[0]-b@scale.mean_)
        coeff.append(dict(Model=name,intercept=intercept,**dict(zip(cols,b))))
    p=np.empty(len(d))
    for train,test in splits:p[test]=y[train].mean()
    results.append(dict(Model="Training-fold prevalence",**metric(y,p)))
    pred_table["Training-fold prevalence"]=p
    pd.DataFrame(results).to_csv(out/"model_metrics.csv",index=False)
    pd.DataFrame(coeff).to_csv(out/"model_coefficients.csv",index=False)
    pd.DataFrame(fold_sep).to_csv(out/"fold_separation_checks.csv",index=False)
    pred_table.to_csv(out/"out_of_fold_predictions.csv",index=False)
    if np.isinf(C) and any(v["separation"] for v in fold_sep):
        print("WARNING: unpenalised fit in at least one separated fold is a numerical approximation, not a finite MLE.")
    return pd.DataFrame(results),models,pd.DataFrame(coeff),pd.DataFrame(fold_sep)


def save(fig,out,name):
    fig.savefig(out/(name+".png"),dpi=360)
    fig.savefig(out/(name+".pdf"),dpi=360)
    plt.close(fig)


def outcomes(d,s,eps):
    t=s[s.tolerance_mm==eps].set_index("trial")
    r=d.copy()
    r["detected"]=r.trial.map(t.detected).astype(int)
    r["successful_frames"]=r.trial.map(t.successful_frames).astype(int)
    return r

def comparison_fig2(data,out):
    fig,axs=plt.subplots(2,3,figsize=(7.15,3.65),sharex=True,sharey=True)
    cmap=ListedColormap(["#352a65","#37799a","#74bbab","#f6df83"])
    norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
    for j,eps in enumerate((10,50)):
        d=data[eps]
        counts=d.groupby(GROUP).detected.agg(["sum","count"]).reset_index()
        counts["tolerance_mm"]=eps
        counts["rate"]=counts["sum"]/counts["count"]
        counts.to_csv(out/f"observed_detection_rates_{eps}mm.csv",index=False)
        for k,(ax,g) in enumerate(zip(axs[j],GS)):
            sub=counts[counts.centre_clearance_mm==g]
            a=sub.pivot(index="Zo_mm",columns="d_mm",values="sum").reindex(index=ZS,columns=DS).to_numpy()
            im=ax.imshow(a,origin="lower",cmap=cmap,norm=norm,aspect="auto")
            for yy in range(3):
                for xx in range(4):
                    n=int(a[yy,xx])
                    ax.text(xx,yy,f"{n}/3\n{n/3:.0%}",ha="center",va="center",
                            fontsize=8.6,color="white" if n<2 else "#10252b",fontweight="bold")
            if j==0:ax.set_title(rf"$\Delta Z={g}\,\mathrm{{mm}}$",pad=7)
            ax.set_xticks(range(4),DS);ax.set_yticks(range(3),["0.5","1.0","1.5"])
            ax.tick_params(length=0)
            ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,3,1),minor=True)
            ax.grid(which="minor",color="white",linewidth=1.1)
            ax.tick_params(which="minor",bottom=False,left=False)
            for sp in ax.spines.values():sp.set_visible(False)
            if k==0: ax.tick_params(labelleft=True)
    fig.subplots_adjust(left=.18,right=.98,top=.88,bottom=.25,wspace=.15,hspace=.14)
    for j,eps in enumerate((10,50)):
        pos=axs[j,0].get_position()
        y=(pos.y0+pos.y1)/2
        fig.text(.032,y,rf"$\varepsilon={eps}$ mm",ha="center",va="center",rotation=90,fontsize=10,fontweight="bold")
    fig.text(.083,.545,r"Sensing distance, $Z_o$ (m)",rotation=90,ha="center",va="center",fontsize=10)
    fig.text(.56,.143,r"Diameter, $d$ (mm)",ha="center",va="center")
    # Common colour scale across rows.
    cax=fig.add_axes([.36,.078,.39,.024])
    cb=fig.colorbar(im,cax=cax,orientation="horizontal",ticks=[0,1,2,3])
    cb.ax.set_xticklabels(["0%","33%","67%","100%"]);cb.minorticks_off()
    cb.outline.set_visible(False);cb.ax.tick_params(length=2,labelsize=8)
    save(fig,out,"Fig2_ToleranceComparison")

def comparison_fig3(data,models,out):
    cols=MODELS["Geometry-aware"]
    geom=data[10][cols].drop_duplicates().to_numpy()
    hull=geom[ConvexHull(geom).vertices]
    path=PolygonPath(np.vstack([hull,hull[0]]),closed=True)
    xs=np.linspace(geom[:,0].min(),geom[:,0].max(),350)
    ys=np.linspace(geom[:,1].min(),geom[:,1].max(),330)
    X,Y=np.meshgrid(xs,ys);grid=np.column_stack((X.ravel(),Y.ravel()))
    valid=path.contains_points(grid,radius=1e-8).reshape(X.shape)
    fig,axs=plt.subplots(2,2,figsize=(7.15,4.80),sharex="col",
                         gridspec_kw={"width_ratios":[1,1]})
    limits={}
    for j,eps in enumerate((10,50)):
        a,b=axs[j]
        model=models[eps]
        P=model.predict_proba(pd.DataFrame(grid,columns=cols))[:,1].reshape(X.shape)
        probs=model.predict_proba(pd.DataFrame(hull,columns=cols))[:,1]
        limits[eps]=(float(probs.min()),float(probs.max()))
        for ds,col,ls in zip([1,4,8],["#355c9a","#148578","#a76120"],["-","--","-."]):
            v=np.column_stack([xs,np.full_like(xs,ds)]);ok=path.contains_points(v,radius=1e-8)
            pv=model.predict_proba(pd.DataFrame(v,columns=cols))[:,1];pv[~ok]=np.nan
            a.plot(xs,pv,color=col,lw=1.6,ls=ls,label=rf"$\Delta s={ds}$ px")
        a.set(xlim=(0,29),ylim=(0,1),title=rf"({chr(97+2*j)})  $\varepsilon={eps}$ mm: probability curves")
        a.set_yticks(np.linspace(0,1,5))
        a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        a.grid(alpha=.15,lw=.6)
        if j==0:a.legend(frameon=False,loc="upper left",fontsize=8,handlelength=2)
        masked=np.ma.array(P,mask=~valid)
        im=b.pcolormesh(X,Y,masked,vmin=0,vmax=1,cmap="viridis",shading="auto",rasterized=True)
        for level,style,loc in [(.5,"--",(12,6)),(.8,"-",(15,12))]:
            if P[valid].min()<level<P[valid].max():
                cs=b.contour(X,Y,masked,levels=[level],colors="white",linestyles=style,linewidths=1.05)
                labels=b.clabel(cs,fmt={level:f"{level:.0%}"},inline=True,fontsize=8,manual=[loc])
                for label in labels: label.set_path_effects([pe.withStroke(linewidth=1.1,foreground="#385746")])
        b.scatter(geom[:,0],geom[:,1],s=8,facecolor="white",edgecolor="#142733",linewidth=.45,alpha=.85)
        b.set(xlim=(0,29),ylim=(0,18),title=rf"({chr(98+2*j)})  $\varepsilon={eps}$ mm: probability map")
        b.set_yticks([0,5,10,15])
    fig.subplots_adjust(left=.13,right=.865,top=.92,bottom=.13,wspace=.43,hspace=.33)
    for k in range(2):
        axs[1,k].set_xlabel(r"Projected width, $w$ (px)")
    fig.text(.031,.53,"Predicted detection probability",rotation=90,ha="center",va="center",fontsize=10)
    bpos=axs[1,1].get_position()
    fig.text(bpos.x0-.088,.53,r"Disparity difference, $\Delta s$ (px)",rotation=90,ha="center",va="center",fontsize=10)
    cax=fig.add_axes([.904,.19,.019,.64])
    cb=fig.colorbar(im,cax=cax,ticks=np.linspace(0,1,5))
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));cb.ax.tick_params(labelsize=8)
    cb.ax.set_title(r"$P_{\mathrm{det}}$",fontsize=9,pad=5)
    save(fig,out,"Fig3_ToleranceComparison")
    return limits

def comparison_tables(metrics,s,out):
    lines=[r"\begin{table}[!t]",r"\centering",r"\caption{Comparative predictive performance at 10 and 50~mm depth tolerances}",r"\label{tab:model_comparison}",r"\footnotesize",r"\setlength{\tabcolsep}{4pt}",r"\renewcommand{\arraystretch}{1.1}",r"\begin{tabular}{lccc}",r"\hline",r"\textbf{Model} & \textbf{Brier} & \textbf{Log Loss} & \textbf{ECE} \\",r"\hline"]
    for eps in (10,50):
        m=metrics[eps]
        lines.append(rf"\multicolumn{{4}}{{l}}{{\textit{{$\varepsilon={eps}$~mm ({'predefined' if eps==10 else 'exploratory'})}}}} \\")
        best=m[["Brier","Log_Loss","ECE"]].min()
        for _,r in m.iterrows():
            name="Prevalence only" if r.Model=="Training-fold prevalence" else r.Model
            vals=[(r"\textbf{"+f"{r[k]:.4f}"+"}") if r[k]==best[k] else f"{r[k]:.4f}" for k in ["Brier","Log_Loss","ECE"]]
            lines.append(name+" & "+" & ".join(vals)+r" \\")
        lines.append(r"\hline")
    lines.extend([r"\end{tabular}",r"\end{table}"])
    (out/"Table1_ToleranceComparison.tex").write_text("\n".join(lines)+"\n")
    lines=[r"\begin{table}[!t]",r"\centering",r"\caption{Sensitivity of detection rates to depth tolerance}",r"\label{tab:tolerance_sensitivity}",r"\footnotesize",r"\setlength{\tabcolsep}{5pt}",r"\renewcommand{\arraystretch}{1.1}",r"\begin{tabular}{ccc}",r"\hline",r"\textbf{$\varepsilon$ (mm)} & \textbf{Successful trials} & \textbf{Detection rate} \\",r"\hline"]
    for eps,sub in s.groupby("tolerance_mm",sort=True):
        n=int(sub.detected.sum()); N=len(sub)
        lines.append(f"{int(eps)} & {n}/{N} & {100*n/N:.1f}"+r"\% \\")
    lines.extend([r"\hline",r"\end{tabular}",r"\end{table}"])
    (out/"Table2_ToleranceSensitivity.tex").write_text("\n".join(lines)+"\n")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    default=Path(__file__).resolve().parent.parent/"data"
    p.add_argument("--trials",type=Path,default=default/"trial_results.csv")
    p.add_argument("--frames",type=Path,default=default/"frame_results.csv")
    p.add_argument("--calibration",type=Path,default=default/"calibration.json")
    p.add_argument("--sensitivity",type=Path,default=default/"tolerance_sensitivity.csv")
    p.add_argument("--out",type=Path,default=default.parent/"reproduced_results")
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    d,f=verify(args.trials,args.frames,args.calibration)
    s=pd.read_csv(args.sensitivity)
    if s.duplicated(["trial","tolerance_mm"]).any() or len(s)!=540 or set(s.tolerance_mm)!={5,10,20,30,50} or set(s.trial)!=set(d.trial):
        raise ValueError("Expected 108 trials per tolerance")
    for c in GROUP:
        if not (s[c]==s.trial.map(d.set_index("trial")[c])).all():raise ValueError("Geometry mismatch")
    if not (s.detected==(s.successful_frames>=45)).all() or not s.successful_frames.between(0,90).all():raise ValueError("Invalid sensitivity labels")
    wide=s.pivot(index="trial",columns="tolerance_mm",values="successful_frames")
    if wide.isna().any().any() or not (np.diff(wide.to_numpy(),axis=1)>=0).all():raise ValueError("Incomplete/nonmonotonic outcomes")
    r10=outcomes(d,s,10)
    if not np.array_equal(r10.detected,d.detected) or not np.array_equal(r10.successful_frames,d.successful_frames):raise ValueError("Primary results mismatch")
    data={};metrics={};models={};both=[]
    for eps in (10,50):
        r=outcomes(d,s,eps);data[eps]=r
        folder=args.out/f"evaluation_{eps}mm";folder.mkdir(exist_ok=True)
        m,mod,*_=fit(r,folder,1)
        models[eps]=mod["Geometry-aware"];metrics[eps]=m
        both.append(m.assign(tolerance_mm=eps))
    m=pd.concat(both,ignore_index=True);m.to_csv(args.out/"model_metrics_comparison.csv",index=False)
    f10=pd.read_csv(args.out/"evaluation_10mm/out_of_fold_predictions.csv").set_index("trial").fold
    f50=pd.read_csv(args.out/"evaluation_50mm/out_of_fold_predictions.csv").set_index("trial").fold
    assert f10.equals(f50)
    comparison_fig2(data,args.out)
    limits=comparison_fig3(data,models,args.out)
    comparison_tables(metrics,s,args.out)
    print(m.to_string(index=False));print("Fitted hull probability ranges:",limits)
    print(s.groupby("tolerance_mm").detected.agg(["sum","count"]))
    print("Results saved to",args.out)

if __name__=="__main__":main()
