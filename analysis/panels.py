"""Small multiples for the 96-cubed benchmark. Coordinates in mm at LNCS width.

The extractions expose what each plotted mark means in visual_data.json.
Image sources and licence: data/ATTRIBUTION.md. A square is a full (z,y)
section, not a selected detail. All nine use x cell 48 (zero-based).
"""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

DATA = Path(__file__).resolve().parents[1] / "data"
TEAL, WARM, DARK = "#006D6C", "#B94918", "#203143"
GREY, RULE = "#455A6B", "#BDCBD1"


def extract(sources, traces, stops, rocks, budget, methods):
    def read(key):
        return csv.DictReader(io.StringIO(sources[key].decode("utf-8-sig"), newline=""))

    rows = [r for r in read("attempts.csv") if r["n"] == "96"]
    events = [r for r in read("checkpoints.csv")
              if (r["n"], r["specimen"], r["repeat"]) == ("96", "S8", "1")]
    schedule, cost, sections, threshold = {}, {}, {}, {}
    for method in methods:
        run, = [r for r in rows if (r["specimen"], r["repeat"], r["method"]) == ("S8", "1", method)]
        points = sorted((r for r in events if r["method"] == method), key=lambda r:int(r["step"]))
        exams = [int(r["step"]) for r in points if r["lower_bound"] and r["upper_bound"]]
        tests = [int(r["step"]) for r in points if not r["lower_bound"] and not r["upper_bound"]]
        end = int(run["iterations"])
        if (len(exams) != int(run["certifications"]) or len(tests)+len(exams) != int(run["checks"])
                or [int(r["step"]) for r in points if r["accepted"] == "True"] != [end]):
            raise ValueError("Inconsistent S8 monitoring ledger")
        schedule[method] = dict(tests=tests, certificates=exams, stop=end)
    reg = json.loads((DATA/"registration.json").read_bytes())
    with ZipFile(DATA/"measurements.zip") as z:
        for rock in rocks:
            def duration(policy, field):
                return median(float(r[field]) for r in rows
                              if r["specimen"] == rock and r["method"] == policy)

            def change(field):
                return 100*(duration("deferred",field)/duration("b1",field)-1)

            case = f"3d_{rock}_N96"
            k = np.load(io.BytesIO(z.read(f"fields/{case}.npy")), allow_pickle=False)
            raw = str((k.dtype.str,k.shape)).encode("ascii")+k.tobytes()
            if sha256(raw).hexdigest() != reg["reference_inputs"][case]["field_sha256"]:
                raise ValueError(f"Wrong conductivity field for {rock}")
            sections[rock] = np.rint((k[:,:,48]-1)*(8/99)).astype(np.uint8)
            cost[rock] = dict(cold=change("seconds"), monitor=change("monitor_seconds"),
                              section_sha256=sha256(sections[rock].tobytes()).hexdigest())
            first = stops[96,rock]["b1"]
            t = traces[96,rock][first]
            threshold[rock] = dict(k=first, b1=t["b1"]/budget, babs=t["babs"]/budget,
                                   lag=stops[96,rock]["babs"]-first)
    return dict(schedule=schedule,cost=cost,threshold=threshold), sections


def canvas(make, height):
    fig = make(height)
    ax = fig.add_axes([0,0,1,1], xlim=(0,122), ylim=(0,height), aspect="equal")
    ax.set_axis_off()

    def text(x,y,s,size=7.6,c=DARK,bold=False,a="center"):
        ax.text(x,y,s,fontsize=size,ha=a,va="center",color=c,
                fontweight="bold" if bold else "normal",zorder=8)
    return fig, ax, text


def schedule(make, data, styles):
    """A step, a residual test, a bound evaluation and delivery have distinct glyphs."""
    fig, ax, text = canvas(make, 28)
    x = lambda k: 30.3+4.40*(k-1)
    text(.3,26,"Primal step",7.8,DARK,True,"left")
    text(113.1,26,"Flux tests",7.45,DARK,True)
    for k in (1,5,10,13,15,17):
        text(x(k),26,str(k),7.4,GREY)
        ax.plot([x(k)]*2,[5.7,23.8],lw=.45,color=RULE,ls=(0,(2,2)),zorder=0)
    for i,(method,(name,c,_)) in enumerate(styles.items()):
        y = 21.9-i*4.8
        info = data[method]
        end = info["stop"]
        text(.3,y,name,7.7,c,True,"left")
        ax.plot([x(1),x(end)],[y,y],lw=.6,color=RULE)
        for k in range(1,end+1):
            if k in info["tests"]:
                ax.plot(x(k),y,"o",mec=c,mfc="white",ms=4.2,mew=1.05)
            elif k in info["certificates"]:
                ax.plot(x(k),y,"s",color=c,ms=4.4,mew=.3)
            else:
                ax.plot(x(k),y,".",color="#627788",ms=3)
        ax.plot([x(end)+1.65]*2,[y-1.37,y+1.37],color=DARK,lw=1.2)
        text(113.1,y,str(len(info["certificates"])),8.3,c,True)
    for x0,symbol,label in [(1.7,".","PCG only"),(26,"o","Residual only"),(58,"s","Check both fluxes"),(99,"|","Deliver")]:
        ax.plot(x0,1.85,symbol,color=DARK,ms=4.4 if symbol!="|" else 7,
                mew=1.1,mfc="white" if symbol=="o" else DARK)
        text(x0+2.7,1.85,label,7.35,DARK,False,"left")
    return fig


def costs(make, data, sections):
    """Linear bars about a common zero. Separate monitor percentages are text only."""
    fig,ax,text = canvas(make,44)
    stone = LinearSegmentedColormap.from_list("stone",[DARK,"#70959D","#F3EAD1"])
    text(.4,37.6,"Rock",7.6,DARK,True,"left")
    text(.4,21.4,"Cold",7.6,DARK,True,"left")
    text(.4,17.8,"time (%)",7.4,DARK,False,"left")
    text(.4,3.0,"Monitor",7.35,DARK,True,"left")
    zero,scale = 20.5,.63
    ax.plot([16.6,121.6],[zero,zero],color=GREY,lw=.75,zorder=1)
    ax.plot([.4,121.6],[5.7,5.7],color=RULE,lw=.5)
    for i,(rock,d) in enumerate(data.items()):
        x = 22.7+11.63*i
        v = d["cold"]
        c = TEAL if v < 0 else WARM
        if abs(v)>15: raise ValueError("Change outside published frame")
        ax.imshow(sections[rock],origin="lower",extent=(x-4.1,x+4.1,35.5,43.7),
                  cmap=stone,vmin=0,vmax=8,interpolation="nearest")
        ax.add_patch(Rectangle((x-4.1,35.5),8.2,8.2,fill=False,ec=GREY,lw=.35))
        text(x,33.3,rock,7.6,DARK,True)
        ax.add_patch(Rectangle((x-2.7,zero),5.4,v*scale,facecolor=c,ec="none",zorder=2))
        text(x,zero+v*scale+(1.9 if v>0 else -2.15),f"{v:+.1f}".replace("-","−"),7.3,c,True)
        text(x,3.0,f"{d['monitor']:+.1f}".replace("-","−"),7.35,DARK)
    return fig


def threshold(make, data, rust, violet):
    """Compare each rock at its own first signed pass, without averaging iterates."""
    fig, ax, text = canvas(make,36)
    baseline,scale = 6.2,11.45
    x0,x1 = 9.5,121.3
    y = lambda v: baseline+v*scale
    text(.2,33.65,"Bound / budget",7.85,DARK,True,"left")
    for x,label,color,m in [(32,r"Unsigned  $B_{\mathrm{abs}}$",violet,"^"),(65,r"Signed  $B_1$",rust,"s")]:
        ax.plot(x,33.7,marker=m,color=color,mfc="white" if m=="^" else rust,ms=5,mew=1)
        text(x+3,33.65,label,7.6,DARK,False,"left")
    text(121.6,33.65,"At first signed pass",7.3,GREY,False,"right")
    ax.add_patch(Rectangle((x0,baseline),x1-x0,scale,facecolor="#E0F1ED",ec="none"))
    for value in (0,1,2):
        text(6.9,y(value),str(value),7.6,DARK,value==1,"right")
        ax.plot([x0,x1],[y(value)]*2,color=DARK if value==1 else RULE,
                lw=.9 if value==1 else .4,ls=(0,(3,2)) if value==1 else "-",zorder=1)
    for i,(rock,d) in enumerate(data.items()):
        if not 0<d["b1"]<=1 or not d["b1"]<=d["babs"]<=2 or d["lag"] not in (0,1):
            raise ValueError("Check the threshold plot scale and lag labels")
        x = 15.85+i*12.35
        high,low = y(d["babs"]),y(d["b1"])
        c = TEAL if d["lag"] else "#9BABB3"
        ax.plot([x-2.75,x+2.75],[high,low],lw=1.65,color=c,solid_capstyle="round")
        ax.plot(x-2.75,high,"^",mfc="white",mec=violet,ms=5.15,mew=1.1)
        ax.plot(x+2.75,low,"s",color=rust,ms=4.6,mew=.3)
        text(x,3.6,rock,7.7,DARK,True)
        if d["lag"]:
            ax.plot([x-2.5,x+2.5],[.85]*2,color=TEAL,lw=1.8)
    return fig
