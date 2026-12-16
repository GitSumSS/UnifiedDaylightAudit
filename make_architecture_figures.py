import os, argparse
root=os.path.dirname(os.path.abspath(__file__))
parser=argparse.ArgumentParser(description="Generate manuscript figures from a completed core run")
parser.add_argument("--run-dir", default=os.path.join(root,"runs","core_05"), help="Completed core run directory")
parser.add_argument("--ladder-csv", required=True, help="resolution_ladder_dynamic.csv from resolution_checks.py dynamic")
parser.add_argument("--radiance-static", help="radiance_benchmark.csv of the static cases (optional; with --radiance-dynamic it adds Figure 8)")
parser.add_argument("--radiance-dynamic", help="radiance_benchmark.csv of the dynamic cases (optional)")
parser.add_argument("--radiance-static-blind", help="radiance_benchmark.csv of the half-lowered-blind static cases (optional, adds triangles to Figure 8)")
parser.add_argument("--evalglare-csv", nargs="+", help="evalglare_benchmark.csv of one or more case sets (optional; adds Figure 9)")
parser.add_argument("--evalglare-decisions", help="evalglare_decisions.csv of the dynamic case set (optional; adds the decision panel of Figure 9)")
args=parser.parse_args()
RUN_DIR=os.path.abspath(args.run_dir)
LADDER_CSV=os.path.abspath(args.ladder_csv)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, os, math, textwrap, shutil, zipfile, json
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle, Polygon
figdir=os.path.join(root,"figures","final_figures")
os.makedirs(figdir,exist_ok=True)
# Strict monochrome palette for journals that charge for colour printing.
# Distinction is encoded redundantly through line styles, marker shapes/fills,
# bar hatching, and direct labels; no result depends on hue.
NAVY="#000000"; BLUE="#000000"; TEAL="#000000"; ORANGE="#000000"; CORAL="#000000"; PURPLE="#000000"; GREEN="#000000"; GOLD="#000000"; PALE="#FFFFFF"; DARK="#000000"
OKABE_ORANGE="#000000"; OKABE_VERMILION="#000000"; OKABE_BLUE="#000000"
MID_GRAY="#777777"; LIGHT_GRAY="#D9D9D9"; VERY_LIGHT="#F2F2F2"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":13,"axes.labelsize":10,
                     "axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False,
                     "text.color":"black","axes.labelcolor":"black","xtick.color":"black","ytick.color":"black",
                     "axes.edgecolor":"black","axes.facecolor":"white","figure.facecolor":"white","savefig.facecolor":"white",
                     "grid.color":"#B8B8B8","grid.linewidth":0.55})
def savefig(fig, stem):
    for ext in ["png","svg"]:
        fig.savefig(os.path.join(figdir,f"{stem}.{ext}"),dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)

# Figure 1 geometry schematic: plan + section, dimension annotations, directional conventions
fig,axs=plt.subplots(1,2,figsize=(12,6),gridspec_kw={"width_ratios":[1.25,1]})
ax=axs[0]; ax.set_aspect("equal"); ax.set_xlim(-1.3,8.1); ax.set_ylim(-1.6,9.2); ax.axis("off")
# room plan 6x8: window at bottom y=0
ax.add_patch(Rectangle((0,0),6,8,facecolor="white",edgecolor="black",lw=2.2))
# window wall with opening break and glazing
ax.plot([0,0.45],[0,0],color=NAVY,lw=5); ax.plot([5.55,6],[0,0],color=NAVY,lw=5)
ax.plot([0.45,5.55],[0,0],color=BLUE,lw=5)
ax.text(3,-0.38,"WINDOW 5.1 m",ha="center",va="top",color=BLUE,weight="bold",fontsize=10)
# centreline
ax.plot([3,3],[0,8],ls="--",color="#667085",lw=1.2)
# desks and eye positions
for y,hatch,label in [(2.5,"////","Near desk · 2.5 m"),(6.5,"\\\\","Deep desk · 6.5 m")]:
    ax.add_patch(Rectangle((2.05,y-0.35),1.9,.7,facecolor="white",edgecolor="black",hatch=hatch,lw=1.7))
    ax.add_patch(Circle((3,y+0.7),.13,facecolor="black",edgecolor="black",lw=1.0))
    ax.annotate("",xy=(3,y+0.5),xytext=(3,y+0.18),arrowprops=dict(arrowstyle="->",color="black",lw=1.4))
    label_y = y - 0.30 if y < 3 else y
    ax.text(4.05,label_y,label,va="center",color="black",fontsize=8.7,weight="bold")
ax.text(3,8.28,"BACK WALL",ha="center",color="black",weight="bold")
# Static audit measurement depth, distinct from the dynamic desk positions.
ax.plot(1.15,3.0,marker="D",markersize=6,markerfacecolor="white",markeredgecolor="black",zorder=6)
ax.annotate("Static audit point\n3.0 m from window",xy=(1.15,3.0),xytext=(0.22,3.75),
            arrowprops=dict(arrowstyle="->",lw=1.0,color="black"),
            ha="left",va="center",fontsize=7.3,weight="bold",
            bbox=dict(boxstyle="round,pad=0.2",fc="white",ec="none",alpha=0.96))
# Axes: keep the across-façade cue to the left of the centreline.
ax.annotate("",xy=(2.25,7.42),xytext=(0.75,7.42),arrowprops=dict(arrowstyle="->",lw=1.6,color="black"))
ax.text(1.5,7.55,"x across façade",ha="center",va="bottom",color="black",weight="bold",fontsize=8)
ax.annotate("",xy=(7.2,5.2),xytext=(7.2,2.2),arrowprops=dict(arrowstyle="->",lw=1.8,color="black"))
ax.text(7.2,5.35,"y inward",ha="center",color="black",weight="bold",fontsize=9,rotation=90)
ax.text(-.4,4,"8 m",rotation=90,ha="center",va="center",color=NAVY,weight="bold")
ax.annotate("",xy=(-.65,8),xytext=(-.65,0),arrowprops=dict(arrowstyle="<->",color=NAVY,lw=1.4))
ax.annotate("",xy=(6,8.65),xytext=(0,8.65),arrowprops=dict(arrowstyle="<->",color=NAVY,lw=1.4)); ax.text(3,8.78,"6 m",ha="center",color=NAVY,weight="bold")
# Illustrative view-direction arrows and labels, offset from the desk-depth labels.
ax.annotate("",xy=(4.55,5.0),xytext=(4.55,4.35),arrowprops=dict(arrowstyle="-|>",lw=1.5,color="black"))
ax.text(4.82,4.72,"Back-wall-facing",ha="left",va="center",fontsize=7.3,color="black",weight="bold")
ax.annotate("",xy=(4.55,3.12),xytext=(4.55,3.72),arrowprops=dict(arrowstyle="-|>",lw=1.5,color="black"))
ax.text(4.82,3.42,"Window-facing",ha="left",va="center",fontsize=7.3,color="black",weight="bold")
ax.text(3,-1.25,"West-facing reference window · static window normal 270°\nStatic view headings are absolute world azimuths",ha="center",va="center",fontsize=8,color=NAVY)
ax.set_title("PLAN · 6 m × 8 m",color=NAVY,pad=8)
# section: window head/sill, eye heights, 3m room
ax=axs[1]; ax.set_xlim(-.8,10.4); ax.set_ylim(-.5,3.8); ax.axis("off")
ax.add_patch(Rectangle((0,0),8,3,facecolor="white",edgecolor="black",lw=2.2))
# window in left wall from .8 to 2.7
ax.plot([0,0],[.8,2.7],color=BLUE,lw=7)
ax.text(.25,1.75,"GLAZING",rotation=90,va="center",color=BLUE,weight="bold",fontsize=8)
ax.plot([0,8],[0,0],color=NAVY,lw=2)
# height dimensions
for y,lab,c in [(0.8,"Sill 0.8 m",ORANGE),(2.7,"Head 2.7 m",TEAL),(3,"Ceiling 3.0 m",NAVY)]:
 ax.plot([0,1.1],[y,y],ls=":",color=c,lw=1.2)
 if lab.startswith("Ceiling"): ax.text(7.85,3.15,lab,va="bottom",ha="right",color=c,weight="bold",fontsize=9)
 else: ax.text(1.2,y,lab,va="center",color=c,weight="bold",fontsize=9)
# Eye-height conventions: open circle/dashed = static; filled square/solid = static + dynamic.
ax.plot([2,7.2],[1.5,1.5],ls="--",color="black",lw=1.3)
ax.add_patch(Circle((3,1.5),.08,facecolor="white",edgecolor="black",lw=1.0))
ax.text(3.2,1.57,"Static eye: 1.5 m",color="black",fontsize=8.4,va="bottom")
ax.plot([2,7.2],[1.2,1.2],ls="-",color="black",lw=1.3)
ax.add_patch(Rectangle((2.92,1.12),.16,.16,facecolor="black",edgecolor="black",lw=1.0))
ax.text(3.2,1.27,"Static + dynamic eye: 1.2 m",color="black",fontsize=8.4,va="bottom")
# obstruction mask graphic
ax.add_patch(Polygon([[5.3,0],[7.8,0],[7.8,1.0]],closed=True,facecolor="white",alpha=1.0,edgecolor="black",hatch="////",lw=1.3))
ax.annotate("22° elevation mask\n(azimuth extent unresolved)",xy=(7.2,.42),xytext=(8.25,1.55),
            arrowprops=dict(arrowstyle="->",lw=1.0,color="black"),
            ha="left",va="center",fontsize=7.5,color="black",weight="bold",
            bbox=dict(boxstyle="round,pad=0.2",fc="white",ec="black",lw=.6))
ax.text(4,3.35,"SECTION · 3 m HIGH",ha="center",color=NAVY,weight="bold")
ax.text(4,-.25,"Room/opening are model abstractions, not an as-built survey",ha="center",fontsize=8,color="black")
savefig(fig,"figure_1_office_geometry")

# Figure 3 static mEDI histogram + pass/fail proportion
stat=pd.read_csv(os.path.join(RUN_DIR,"audit/melanopic_specifications.csv"))
fig,axs=plt.subplots(1,2,figsize=(11,4.2),gridspec_kw={"width_ratios":[1.65,1]})
ax=axs[0]; vals=stat["medi_lx"].values
ax.hist(vals,bins=34,color="#BFBFBF",edgecolor="black",linewidth=.55,alpha=1.0,hatch="////")
ax.axvline(250,color="black",lw=2.0,ls="--",label="250 lx exploratory threshold")
ax.axvline(np.median(vals),color="black",lw=1.8,ls="-",label=f"Median {np.median(vals):,.0f} lx")
ax.set_xlabel("Simulated daylight-only mEDI (lx)"); ax.set_ylabel("Number of settings")
ax.set_title("Static specification envelope",color=NAVY); ax.legend(frameon=False,fontsize=8)
ax=axs[1]; passed=int((stat.medi_lx>=250).sum()); failed=len(stat)-passed
bars=ax.bar(["≥ 250 lx","< 250 lx"],[passed,failed],color=["white","#9E9E9E"],edgecolor="black",linewidth=1.0,width=.62)
for bar,hatch in zip(bars,["///","\\\\"]): bar.set_hatch(hatch)
for i,v in enumerate([passed,failed]): ax.text(i,v+15,f"{v:,}\n({v/len(stat)*100:.2f}%)",ha="center",weight="bold",color=DARK)
ax.set_ylim(0,1250); ax.set_ylabel("Settings (n = 1,152)"); ax.set_title("Threshold classification",color=NAVY)
savefig(fig,"figure_3_static_audit")

# Figure 4 factor attribution paired bars
fa=pd.read_csv(os.path.join(RUN_DIR,"audit/factor_attribution.csv"))
labelmap={"view_heading_deg":"View heading","eye_height_m":"Eye height","hour":"Hour","cloud_cover":"Cloud fraction","month":"Month","blind_coverage":"Blind coverage","action_spectrum":"Calibration option"}
fa["label"]=fa.factor.map(labelmap).fillna(fa.factor)
fa=fa.sort_values("first_order_value_index",ascending=True)
fig,ax=plt.subplots(figsize=(9,5.2))
y=np.arange(len(fa)); h=.34
b1=ax.barh(y-h/2,fa.first_order_value_index,height=h,color="black",edgecolor="black",label="Continuous mEDI")
b2=ax.barh(y+h/2,fa.first_order_decision_index,height=h,color="white",edgecolor="black",hatch="////",label="250-lx threshold decision")
ax.set_yticks(y,fa.label); ax.set_xlabel("First-order index")
ax.grid(axis="x",alpha=.2); ax.legend(frameon=False,ncol=2,loc="lower right")
savefig(fig,"figure_4_factor_attribution")

# Figure 5 declaration search: weighted residual disagreement and worst-cell minority share by declaration size
decl=pd.read_csv(os.path.join(RUN_DIR,"audit/declaration_sufficiency_curve.csv"))
fig,ax=plt.subplots(figsize=(8.5,4.8))
x=decl.n.values; y=decl.residual_flip_rate.values*100; w=decl.max_cell_residual.values*100
ax.plot(x,y,marker="o",markerfacecolor="black",markeredgecolor="black",lw=2.4,ls="-",color="black",markersize=6.5,label="Weighted residual disagreement")
ax.plot(x,w,marker="s",markerfacecolor="white",markeredgecolor="black",lw=2.0,ls="--",color="black",markersize=6,label="Worst cell of the lowest-residual subset")
ax.axhline(1,color="black",ls=":",lw=1.8,label="1% tolerance")
sel=decl[decl.residual_flip_rate<=0.01].iloc[0]   # smallest declaration meeting the 1% tolerance
ax.scatter([sel.n],[sel.residual_flip_rate*100],s=105,marker="D",facecolor="white",edgecolor="black",linewidth=1.2,zorder=4)
ax.annotate(f"{int(sel.n)} factors: weighted {sel.residual_flip_rate*100:.2f}%",xy=(sel.n,sel.residual_flip_rate*100),xytext=(sel.n-3.4,20),arrowprops=dict(arrowstyle="->",color="black",lw=1.4),color="black",weight="bold")
ax.annotate(f"Worst cell: {sel.max_cell_residual*100:.0f}%\n({int(sel.mixed_cells)} mixed cells)",
            xy=(sel.n,sel.max_cell_residual*100),xytext=(5.35,35),
            arrowprops=dict(arrowstyle="->",color="black",lw=1.2,linestyle="--"),
            color="black",weight="bold",ha="left",va="center",
            bbox=dict(boxstyle="round,pad=0.3",fc="white",ec="black",lw=.7,alpha=.96))
ax.set_xlabel("Number of declared factors"); ax.set_ylabel("Minority share (%)")
ax.set_xticks(range(8)); ax.set_ylim(-1.5,56); ax.grid(alpha=.2); ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.17),ncol=3,fontsize=8.5)
savefig(fig,"figure_5_declaration_search")

# Figure 6 controller contrast by desk depth, orientation and view case, for the designed resolutions and the converged rung
lad=pd.read_csv(LADDER_CSV)
fig,axs=plt.subplots(1,2,figsize=(10.8,4.9),sharey=True)
groups=[(90,"window-facing","East wall,\nwindow view"),(90,"back-wall-facing","East wall,\nback-wall view"),
        (270,"window-facing","West wall,\nwindow view"),(270,"back-wall-facing","West wall,\nback-wall view")]
profiles=[("seasonal","o","seasonal cloud"),("uniform_moderate","s","moderate cloud"),("uniform_overcast","^","overcast")]
rungs=[(128,"black","128 directions (designed)"),(256,"white","256 directions (designed)"),(1024,"#777777","1,024 directions")]
for ax,depth,title in zip(axs,(2.5,6.5),("Near desk (2.5 m)","Deep desk (6.5 m)")):
    for gi,(orient,view,_) in enumerate(groups):
        for pi,(prof,mk,_) in enumerate(profiles):
            sub=lad[(lad.orientation_deg==orient)&(lad.desk_depth_m==depth)&(lad.view_case==view)&(lad.cloud_profile==prof)]
            for ri,(nd,col,_) in enumerate(rungs):
                v=sub[sub.n_directions==nd].delta_medi_lx.iloc[0]
                ax.scatter(gi+(pi-1)*.24+(ri-1)*.065,v,s=48,facecolors=col,marker=mk,edgecolors="black",linewidth=.75,zorder=3)
    ax.axhline(0,color=NAVY,lw=1.1)
    ax.set_xticks(range(len(groups)),[g[2] for g in groups],fontsize=8.5); ax.set_title(title,fontsize=11)
    ax.grid(axis="y",alpha=.2)
axs[0].set_ylabel("ΔmEDI (mEDI-preferring − glare/solar-trigger), lx")
from matplotlib.lines import Line2D
rung_h=[Line2D([],[],marker="o",ls="",markerfacecolor=c,markeredgecolor="black",label=l) for _,c,l in rungs]; prof_h=[Line2D([],[],marker=m,ls="",markerfacecolor="black",markeredgecolor="black",label=l) for _,m,l in profiles]
handles=[h for pair in zip(rung_h,prof_h) for h in pair]   # fills column-wise: resolutions in the first row, cloud profiles in the second
fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,fontsize=8.5,bbox_to_anchor=(.5,-.07))
fig.tight_layout()
savefig(fig,"figure_6_controller_comparison")

# Figure 7 resolution ladder: contrast against the number of sampled directions, near-window scenarios
fig,ax=plt.subplots(figsize=(8.8,4.9))
near=lad[lad.desk_depth_m==lad.desk_depth_m.min()]
rung_list=sorted(near.n_directions.unique()); xpos={n:i for i,n in enumerate(rung_list)}
view_style={"window-facing":("o","black"),"back-wall-facing":("^","white")}
wide=near.pivot_table(index=["orientation_deg","view_case","cloud_profile"],columns="n_directions",values="delta_medi_lx")
worst=(wide[rung_list[1]]-wide[rung_list[0]]).abs().idxmax()
for key,row in wide.iterrows():
    is_worst=(key==worst)
    # The Fibonacci direction sets are nonnested, so show independent samples
    # at each resolution without connecting them as a convergence trajectory.
    mk,face=view_style[key[1]]
    ax.scatter([xpos[n] for n in rung_list],[row[n] for n in rung_list],
               marker=mk,s=64 if is_worst else 43,facecolors=face,edgecolors="black",linewidths=1.0,
               alpha=1,zorder=4 if is_worst else 2)
ax.annotate("largest change from 128 to 256 directions",xy=(1,wide.loc[worst][rung_list[1]]),xytext=(1.25,wide.loc[worst][rung_list[1]]+45),arrowprops=dict(arrowstyle="->",color=DARK),fontsize=8.5,color=DARK)
ax.set_xticks(range(len(rung_list)),[f"{n:,}" for n in rung_list]); ax.set_xlabel("Sampled directions (log scale)")
ax.set_ylabel("ΔmEDI, near desk (lx)"); ax.grid(axis="y",alpha=.2)
ax.legend(handles=[Line2D([],[],marker=mk,ls="",markersize=6,markerfacecolor=fc,markeredgecolor="black",color="black",label=v.replace("-"," ")) for v,(mk,fc) in view_style.items()],frameon=False,loc="upper right",title="View case",title_fontsize=8.5,fontsize=8.5)
savefig(fig,"figure_7_resolution_sensitivity")

# Figure 2 workflow figure (static and dynamic audit lanes)
fig,ax=plt.subplots(figsize=(12,4.6)); ax.set_xlim(0,12); ax.set_ylim(.1,5.3); ax.axis("off")
def pale_tint(hex_color, white_mix=0.90):
 rgb=tuple(int(hex_color[i:i+2],16) for i in (1,3,5))
 mixed=tuple(round(c*(1-white_mix)+255*white_mix) for c in rgb)
 return "#%02X%02X%02X" % mixed

def node(x,y,w,h,title,sub,color):
 # White boxes with solid (static) or dashed (dynamic) outlines keep text unobscured.
 is_static = y > 2.5
 ax.add_patch(Rectangle((x,y),w,h,facecolor="white",edgecolor="black",lw=1.45 if is_static else 1.25,
                        linestyle="-" if is_static else "--",joinstyle="round"))
 ax.text(x+w/2,y+h*.65,title,ha="center",va="center",weight="bold",color="black",fontsize=7.0,wrap=True,linespacing=.95)
 ax.text(x+w/2,y+h*.25,sub,ha="center",va="center",color="black",fontsize=6.6,wrap=True,linespacing=.95)
def arrow(x1,y1,x2,y2,c=NAVY):
 is_dynamic=(c==TEAL)
 ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=13,lw=1.6,color="black",linestyle="--" if is_dynamic else "-"))
# static lane
ax.text(.25,4.85,"STATIC AUDIT",color="black",weight="bold",fontsize=10)
xs=[.25,2.2,4.15,6.1,8.05,10]
titles=[("1,152-setting grid","7 factors"),("Spectral model","daylight-only mEDI"),("250-lx labels","pass / fail"),("Sensitivity audit","indices + gaps"),("Declaration search","weighted + worst cell"),("Report","continuous + categorical")]
for i,(x,(t,su)) in enumerate(zip(xs,titles)):
 node(x,3.55,1.65,1.0,t,su,BLUE if i<3 else PURPLE)
 if i<len(xs)-1: arrow(x+1.65,4.05,xs[i+1],4.05,BLUE)
# dynamic lane
ax.text(.25,2.75,"DYNAMIC AUDIT",color="black",weight="bold",fontsize=10)
xs2=[.25,2.2,4.15,6.1,8.05,10]
titles2=[("48-setting grid","5 factors"),("Two controllers","five seed IDs"),("Total simulated\nmEDI","daylight + electric light"),("ΔmEDI category","higher / tie"),("Resolution test","128 to 1,024"),("Report","glare + shade + mEDI")]
for i,(x,(t,su)) in enumerate(zip(xs2,titles2)):
 node(x,1.45,1.65,1.0,t,su,TEAL if i<3 else ORANGE)
 if i<len(xs2)-1: arrow(x+1.65,1.95,xs2[i+1],1.95,TEAL)
ax.text(6,.57,"Interpretation boundary: reduced model · conditional scenario evidence\nRadiance photopic-transport and evalglare glare-proxy benchmarks · no physical validation",
        ha="center",va="center",fontsize=8.0,color="black",weight="bold",linespacing=1.15)
savefig(fig,"figure_2_audit_workflow")
print("Generated monochrome architecture-facing manuscript figures:", sorted(os.listdir(figdir)))

# Figure 8 Radiance transport benchmark (optional)
if args.radiance_static and args.radiance_dynamic:
    st=pd.read_csv(args.radiance_static); dy=pd.read_csv(args.radiance_dynamic)
    fig,axs=plt.subplots(1,2,figsize=(10.8,4.8))
    ax=axs[0]; lim=[250,12000]
    for df,mk,lab in ((st,"o","static cases"),(dy,"s","dynamic-geometry cases")):
        for beam,face,bl in ((False,"white","no beam entering"),(True,"black","beam entering")):
            d=df[df.sun_in_beam==beam]
            ax.scatter(d.model_lux_vertical,d.radiance_lux_vertical,s=28,marker=mk,facecolors=face,edgecolors="black",linewidth=.65,label=f"{lab}, {bl}")
    if args.radiance_static_blind:
        bl=pd.read_csv(args.radiance_static_blind)
        for beam,face,bl_lab in ((False,"white","no beam entering"),(True,"black","beam entering")):
            d=bl[bl.sun_in_beam==beam]
            ax.scatter(d.model_lux_vertical,d.radiance_lux_vertical,s=31,marker="^",facecolors=face,edgecolors="black",linewidth=.65,label=f"static, half-lowered blind, {bl_lab}")
    ax.plot(lim,lim,color="black",lw=1.2); ax.plot(lim,[v*1.2 for v in lim],color="black",lw=.8,ls=":"); ax.plot(lim,[v/1.2 for v in lim],color="black",lw=.8,ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Reduced model, vertical illuminance at the eye (lx)"); ax.set_ylabel("Radiance, vertical illuminance at the eye (lx)"); ax.grid(alpha=.2)
    ax.legend(frameon=False,fontsize=6.8,loc="upper left")
    ax=axs[1]; heads=sorted(st.view_heading_deg.unique())
    # The 0.80–1.25 interval is a visual reference band, not a masking layer.
    # Put it behind the observations so no data markers are obscured.
    ax.axhspan(.8,1.25,facecolor="#E8E8E8",edgecolor="none",alpha=.72,zorder=0)
    ax.axhline(.8,color="black",lw=.8,ls=":",zorder=1)
    ax.axhline(1.25,color="black",lw=.8,ls=":",zorder=1)
    for i,h in enumerate(heads):
        for beam,face in ((False,"white"),(True,"black")):
            d=st[(st.view_heading_deg==h)&(st.sun_in_beam==beam)]
            if len(d): ax.scatter([i+(0.12 if beam else -0.12)]*len(d),d.radiance_lux_vertical/d.model_lux_vertical,
                                  s=22,facecolors=face,edgecolors="black",linewidth=.55,zorder=3)
    ax.axhline(1,color="black",lw=1.2,zorder=2)
    ax.text(.02,.98,"Reference band: 0.80–1.25",transform=ax.transAxes,ha="left",va="top",fontsize=7.2,
            bbox=dict(boxstyle="round,pad=.2",fc="white",ec="black",lw=.5,alpha=.95),zorder=5)
    ax.set_xticks(range(len(heads)),[f"{int(h)}°" for h in heads]); ax.set_xlabel("View heading (window faces 270°)"); ax.set_ylabel("Radiance / reduced model"); ax.grid(axis="y",alpha=.2,zorder=0)
    fig.tight_layout(); savefig(fig,"figure_8_radiance_benchmark")

# Figure 9 glare-proxy benchmark against evalglare (optional)
if args.evalglare_csv:
    eg=pd.concat([pd.read_csv(f) for f in args.evalglare_csv],ignore_index=True)
    has_dec=bool(args.evalglare_decisions) and os.path.exists(args.evalglare_decisions)
    fig,axs=plt.subplots(1,2 if has_dec else 1,figsize=(10.8 if has_dec else 5.6,4.8),squeeze=False); axs=axs[0]
    ax=axs[0]; lo,hi=0.14,0.70
    ax.fill_between([lo,0.38],0.38,hi,facecolor="white",edgecolor="#777777",hatch="////",lw=0.0); ax.fill_between([0.38,hi],lo,0.38,facecolor="white",edgecolor="#777777",hatch="....",lw=0.0)
    groups=((eg.view_case=="back-wall-facing","back-wall-facing, both desks","^","black",17),
            ((eg.view_case=="window-facing")&(eg.desk_depth_m>4),"window-facing, desk 6.5 m","o","white",20),
            ((eg.view_case=="window-facing")&(eg.desk_depth_m<4),"window-facing, desk 2.5 m","s","#777777",22))
    for m,lab,mk,face,sz in groups:
        d=eg[m]; ax.scatter(d.proxy_256.clip(upper=hi),d.eg_dgp.clip(upper=hi),s=sz,marker=mk,facecolors=face,edgecolors="black",linewidth=.55,label=f"{lab} (n={len(d)})")
    off=eg[(eg.proxy_256>hi)|(eg.eg_dgp>hi)]
    if len(off): ax.scatter(off.proxy_256.clip(upper=hi),off.eg_dgp.clip(upper=hi),s=24,marker="x",color="black",linewidth=1.0,label=f"beyond {hi:.2f} on either axis, drawn at the border (n={len(off)})")
    ax.plot([lo,hi],[lo,hi],color="black",lw=1.2)
    # 0.35 is a descriptive occupied-step reporting cut-point; 0.38 is the
    # primary controller limit and the evalglare classification threshold.
    for t in (0.35,):
        ax.axvline(t,color="black",lw=.9,ls=":",zorder=2)
        ax.axhline(t,color="black",lw=.9,ls=":",zorder=2)
    for t in (0.38,):
        ax.axvline(t,color="black",lw=1.1,ls="--",zorder=2)
        ax.axhline(t,color="black",lw=1.1,ls="--",zorder=2)
    ax.set_xlim(lo,hi); ax.set_ylim(lo,hi); ax.set_aspect("equal")
    ax.set_xlabel("Reduced-model glare proxy, 256 directions"); ax.set_ylabel("evalglare DGP from the Radiance fisheye image"); ax.grid(alpha=.2)
    ax.text(0.385,lo+0.012,"proxy only above 0.38",fontsize=6.8,color="black"); ax.text(lo+0.01,hi-0.03,"evalglare only above 0.38",fontsize=6.8,color="black")
    if has_dec:
        dec=pd.read_csv(args.evalglare_decisions); ax=axs[1]
        levels=[0.0,0.25,0.5,0.75,1.0,np.nan]; names=["0","25","50","75","100","none"]
        idx=lambda v: 5 if pd.isna(v) else levels.index(float(v))
        M=np.zeros((6,6),int)
        for a_,b_ in zip(dec.smallest_admissible_proxy,dec.smallest_admissible_evalglare): M[idx(b_),idx(a_)]+=1
        ax.imshow(M,origin="lower",cmap="Greys",vmin=0,vmax=max(M.max(),1)*1.25,interpolation="nearest")
        for i in range(6):
            for j in range(6):
                if M[i,j]: ax.text(j,i,str(M[i,j]),ha="center",va="center",fontsize=9,color="white" if M[i,j]>M.max()*.55 else "black",weight="bold")
        ax.plot([-.5,5.5],[-.5,5.5],color="black",lw=.8,ls=":")
        ax.set_xticks(range(6),names); ax.set_yticks(range(6),names)
        ax.set_xlabel("Smallest admissible coverage, proxy (%)"); ax.set_ylabel("Smallest admissible coverage, evalglare DGP (%)")
        ax.set_title(f"Blind-coverage replay\n(n = {int(M.sum())} geometry-time cases)",fontsize=8,weight="bold",pad=9); ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
    from matplotlib.lines import Line2D as _Line2D
    legend_handles=[
        _Line2D([],[],marker="^",ls="",markersize=5,markerfacecolor="black",markeredgecolor="black",label="Back-wall-facing, both desks"),
        _Line2D([],[],marker="o",ls="",markersize=5,markerfacecolor="white",markeredgecolor="black",label="Window-facing, desk 6.5 m"),
        _Line2D([],[],marker="s",ls="",markersize=5,markerfacecolor="#777777",markeredgecolor="black",label="Window-facing, desk 2.5 m"),
        _Line2D([],[],marker="x",ls="",markersize=5,color="black",label="Beyond plotted range"),
        _Line2D([],[],color="black",lw=.9,ls=":",label="0.35 descriptive reporting cut-point"),
        _Line2D([],[],color="black",lw=1.1,ls="--",label="0.38 primary proxy-control / DGP classification limit"),
        _Line2D([],[],color="black",lw=1.2,ls="-",label="1:1 agreement")]
    fig.legend(handles=legend_handles,loc="lower center",bbox_to_anchor=(0.49,0.005),ncol=2,frameon=False,fontsize=6.8)
    fig.tight_layout(rect=[0,0.18,1,1]); savefig(fig,"figure_9_evalglare_benchmark")
