"""Replay dual-cost and reliability evidence, or run one fresh dual solve."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import io
import json
from math import inf, nextafter
from pathlib import Path
from statistics import median
from sys import float_info
from time import perf_counter
from zipfile import ZipFile

TARGET = 2.5e-6
MODES = ("seq10","seq8","block8","adaptive","fixed10")
COUNTS = ("TP","TN","FP","FN","unresolved_accepted","unresolved_rejected")


def save_csv(path, rows):
    rows = list(rows)
    with path.open("w",encoding="utf8",newline="") as output:
        writer = csv.DictWriter(output,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")


def read_bundle(path):
    with ZipFile(path) as bundle:
        manifest = json.loads(bundle.read("SHA256.json"))
        if set(bundle.namelist()) != set(manifest)|{"SHA256.json"} or len(bundle.namelist()) != len(manifest)+1:
            raise ValueError("Duplicate or unexpected evidence member")
        payload = {n:bundle.read(n) for n in manifest}
        for n,b in payload.items():
            if hashlib.sha256(b).hexdigest()!=manifest[n]:
                raise ValueError("Evidence hash mismatch: "+n)
    return payload


def read_csv(payload, name):
    return list(csv.DictReader(io.StringIO(payload[name].decode("utf8"),newline="")))


def decision(online, label):
    if label=="unresolved":
        return "unresolved_accepted" if online else "unresolved_rejected"
    if label not in ("pass","fail"):
        raise ValueError(label)
    if online:
        return "TP" if label=="pass" else "FP"
    return "TN" if label=="fail" else "FN"


def joint(labels):
    return "fail" if "fail" in labels else "pass" if all(s=="pass" for s in labels) else "unresolved"


def stress_rows():
    try:
        from round3.volume import assemble
        from round3.certificate import ResidualGuard, dot_with_error
    except ModuleNotFoundError as exc:
        if exc.name!="round3":
            raise
        from solver.fv import assemble
        from solver.certificate import ResidualGuard, dot_with_error
    from .adjoints import dual_info, one_bound
    import numpy as np
    n=4
    system=assemble(np.ones((n,n,n)))
    xstar=np.tile(1-(np.arange(n)+.5)/n,n*n)
    if np.any(system.A@xstar!=system.b):
        raise ValueError("Known solution differs from assembled system")
    eig=float(np.linalg.eigvalsh(system.A.toarray())[0])
    analytic=float(4*np.sin(np.pi/(2*n))**2/n)
    if not np.isclose(eig,analytic,rtol=1e-13,atol=0):
        raise ArithmeticError("Dense eigenvalue and analytic mode disagree")
    v=np.tile(np.sin(np.pi*(np.arange(n)+.5)/n),n*n)
    v/=np.linalg.norm(v)
    guard=ResidualGuard(system.A)
    rows=[]
    for size in (.5,2.):
        alpha=size*TARGET/min(np.dot(c,v) for c in system.goals.values())
        x=xstar-alpha*v
        r,rr,dr=guard.evaluate(system.b,x)
        for multiplier in (1.,2.,16.,1e6):
            lam=multiplier*system.lambda_lower
            for name,c in system.goals.items():
                support=np.flatnonzero(c)
                val,err=dot_with_error(c[support],x[support])
                true=sum(Fraction(float(g))*Fraction(float(u)) for g,u in zip(c[support],xstar[support]))
                exact=abs(true-Fraction(val))
                bound=one_bound(dual_info(guard,c,np.zeros_like(x)),r,rr,dr,lam,err)["upper"]
                valid=lam<=analytic
                covered=Fraction(bound)>=exact
                if valid and not covered:
                    raise ArithmeticError("Valid spectral lower bound lost coverage")
                rows.append(dict(n=n,outlet=name,nominal_target_multiple=size,lambda_multiplier=multiplier,
                    lambda_supplied=lam,analytic_min_eigenvalue=analytic,dense_min_eigenvalue=eig,
                    lower_bound_admissible=valid,exact_flux_error=float(exact),exact_flux_fraction=str(exact),
                    upper=bound,encloses_exact=covered,
                    classification=decision(bound<=TARGET,"pass" if exact<=Fraction(TARGET) else "fail")))
    return rows


def replay_reliability(payload, dest):
    repeat_rows=read_csv(payload,"enrollment.csv")
    series=defaultdict(list)
    for row in read_csv(payload,"checkpoints.csv"):
        series[row["case"]].append(row)
    if set(series)!={r["case"] for r in repeat_rows} or len(series)!=44:
        raise ValueError("Reliability case inventory mismatch")
    counts=defaultdict(Counter)
    detail=[]
    rejected_pass=[]
    for case,steps in sorted(series.items()):
        slots=[r for r in repeat_rows if r["case"]==case]
        if len(slots)!=3 or len({r["session"] for r in slots})!=3:
            raise ValueError("Incomplete scheduled case")
        repeats=sum(r["status"]=="accepted" for r in slots)
        if repeats==0:
            raise ValueError("No audited trajectory for "+case)
        ordered=sorted(steps,key=lambda r:int(r["step"]))
        cert,first,possible=None,None,None
        seen=set()
        for c in ordered:
            step=int(c["step"])
            if step in seen:
                raise ValueError("Duplicate unique step")
            seen.add(step)
            online=[float(c[k+"_online_upper"])<=TARGET for k in ("a","b")]
            labels=[]
            for prefix,positive in zip(("a","b"),online):
                lo,hi=[float(c[prefix+"_offline_"+k]) for k in ("lower","upper")]
                # Archived offline labels also enforce the 5%-of-target allowance.
                label=c[prefix+"_offline_label"]
                if label=="pass" and hi>TARGET or label=="fail" and lo<=TARGET:
                    raise ValueError("Contradictory independent verdict")
                labels.append(label)
                if not positive and label=="pass":
                    rejected_pass.append(dict(case=case,step=step,outlet=c[prefix+"_outlet"],
                        online_upper=float(c[prefix+"_online_upper"]),independent_low=lo,independent_high=hi,
                        returned_repeats=repeats))
            verdict=joint(labels)
            if all(online) and cert is None: cert=step
            if verdict=="pass" and first is None: first=step
            if verdict!="fail" and possible is None: possible=step
            for m,w in (("unique_checkpoints",1),("repeat_visits",repeats)):
                for group in (c["group"],"overall"):
                    counts[m,group,"joint"][decision(all(online),verdict)] += w
                    for k,positive,label in zip(("a","b"),online,labels):
                        x=decision(positive,label)
                        counts[m,group,"individual_outlets"][x] += w
                        if group!="overall":
                            counts[m,group,c[k+"_outlet"]][x] += w
        lag=cert-first if cert is not None and first is not None and first==possible else None
        detail.append(dict(case=case,material=case.rsplit("_N",1)[0],group=c["group"],trajectory=c["trajectory"],
            enrolled=len(slots),returned=repeats,visits=len(ordered),accepted=sum(
            max(float(r[k+"_online_upper"]) for k in ("a","b"))<=TARGET for r in ordered),
            first_independent_step=first,earliest_possible_step=possible,first_certified_step=cert,lag_steps=lag))
    matrix=[dict(mode=m,group=g,decision=d,total=c.total(),**{k:c[k] for k in COUNTS}) for
            (m,g,d),c in sorted(counts.items())]
    save_csv(dest/"decision_matrix.csv",matrix)
    save_csv(dest/"trajectory_coordinates.csv",detail)
    save_csv(dest/"conservative_rejections.csv",rejected_pass)
    save_csv(dest/"spectral_stress.csv",stress_rows())
    result=dict(enrolled_repeats=len(repeat_rows),unique_trajectories=len(detail),
                unique_checks=sum(r["visits"] for r in detail),
                repeat_visits=sum(r["visits"]*r["returned"] for r in detail),
                material_clusters=len({r["material"] for r in detail}),
                zero_lag_trajectories=sum(r["lag_steps"]==0 for r in detail),
                counts=[r for r in matrix if r["group"]=="overall"])
    save_json(dest/"summary.json",result)
    return result


def plot_cost_lag(coords, dest):
    """Plot observed specimen-paired medians and verified lags at their actual coordinates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    labels = {"seq10":"Seq10", "seq8":"Seq8", "block8":"Block8", "adaptive":"Adaptive"}
    markers = {"seq10":"o", "seq8":"s", "block8":"D", "adaptive":"^"}
    colors = {"seq10":"#244f71", "seq8":"#905920", "block8":"#12615f", "adaptive":"#784768"}
    points = []
    for n in (48, 96):
        for specimen in ("S1", "S5", "S9"):
            cases = {r["policy"]:r for r in coords if (r["n"],r["specimen"])==(n,specimen)}
            fixed = cases["fixed10"]
            group = []
            for method in labels:
                r = cases[method]
                available = r["complete"] and fixed["complete"] and r["lag"] not in (None,"")
                group.append(dict(n=n,specimen=specimen,policy=method,available=available,
                    cold_ratio=r["cold_seconds"]/fixed["cold_seconds"] if available else None,
                    lag_iterations=int(r["lag"]) if available else None,pareto=None))
            measured = [r for r in group if r["available"]]
            for r in measured:
                r["pareto"] = not any(
                    q["cold_ratio"] <= r["cold_ratio"] and q["lag_iterations"] <= r["lag_iterations"]
                    and (q["cold_ratio"] < r["cold_ratio"] or q["lag_iterations"] < r["lag_iterations"])
                    for q in measured)
            points.extend(group)
    save_csv(dest/"pareto_coordinates.csv",points)
    observed = [r for r in points if r["available"]]
    ratios = [r["cold_ratio"] for r in observed] + [1.3]
    lags = sorted({r["lag_iterations"] for r in observed} or {0})
    xspan = max(max(ratios)-min(ratios),.25)
    yspan = max(lags[-1]-lags[0],1)
    with plt.rc_context({"font.size":8,"axes.linewidth":.6,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False}):
        fig, axes = plt.subplots(3,2,figsize=(6.9,4.05),sharex=True,sharey=True)
        fig.subplots_adjust(left=.105,right=.978,top=.93,bottom=.16,hspace=.53,wspace=.17)
        for i,specimen in enumerate(("S1","S5","S9")):
            for k,n in enumerate((48,96)):
                ax = axes[i,k]
                ax.set_title(f"{specimen}, {n}³",loc="left",fontsize=9,fontweight="bold",pad=1)
                ax.set_xlim(min(ratios)-.07*xspan,max(ratios)+.07*xspan)
                ax.set_ylim(lags[0]-.3*yspan,lags[-1]+1.2*yspan)
                ax.set_yticks(lags)
                ax.xaxis.set_major_locator(MaxNLocator(5))
                ax.axvline(1.3,color=".55",linewidth=.7,linestyle=":")
                for y in lags:
                    ax.axhline(y,color=".85",linewidth=.6,zorder=0)
                group = sorted((r for r in observed if (r["n"],r["specimen"])==(n,specimen)),
                               key=lambda r:r["cold_ratio"])
                for pos,r in enumerate(group):
                    method = r["policy"]
                    xy = r["cold_ratio"],r["lag_iterations"]
                    label_x = (pos+.5)/len(group)
                    ax.annotate(labels[method],xy,xytext=(label_x,.78),textcoords="axes fraction",
                                fontsize=7,ha="center",va="center",color=colors[method],
                                arrowprops=dict(arrowstyle="-",lw=.65,color=colors[method],shrinkB=3))
                    ax.plot(*xy,marker=markers[method],linestyle="none",color=colors[method],
                            markerfacecolor=colors[method] if r["pareto"] else "white",ms=4.2)
                if not group:
                    ax.text(.5,.50,"No qualified pair",ha="center",transform=ax.transAxes)
                ax.tick_params(length=2.8,pad=2)
        fig.supxlabel("Median cold cost / median fixed-tolerance cost",x=.54,y=.065,fontsize=9)
        fig.supylabel("Lag (primal iterations)",x=.024,fontsize=9)
        fig.text(.54,.01,"Filled symbols are Pareto-efficient within a case. Dotted line marks 1.30× cost.",
                 ha="center",fontsize=7.5)
        fig.savefig(dest/"cost_vs_lag.pdf",metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)


def replay_cost(payload,dest):
    attempts=read_csv(payload,"attempts.csv")
    registration=json.loads(payload["freeze.json"])
    schedule=registration["slots"]
    key=lambda r:(r["specimen"],int(r["n"]),r["policy"],int(r["repeat"]))
    if [key(x) for x in attempts]!=[key(x) for x in schedule] or len(set(map(key,attempts)))!=90:
        raise ValueError("Scheduled slot inventory differs")
    checked=defaultdict(list)
    for row in read_csv(payload,"checkpoints.csv"):
        checked[key(row)].append(row)
    terminal=defaultdict(dict)
    for row in read_csv(payload,"terminal_outlets.csv"):
        terminal[key(row)][row["outlet"]]=row
    refs={}
    for source,signature in registration["input_sha256"].items():
        path=Path(source)
        if path.parent.name=="references" and path.suffix==".json":
            body=payload["references/"+path.name]
            if hashlib.sha256(body).hexdigest()!=signature:
                raise ValueError("Independent receipt differs from initial registration")
            ref=json.loads(body)
            refs[ref["specimen"],ref["n"]]=ref
    def verdict(lo,hi,allowance):
        if allowance>.05*TARGET: return "unresolved"
        if hi<=TARGET: return "pass"
        return "fail" if lo>TARGET else "unresolved"
    for r in attempts:
        values=checked[key(r)]
        ref=refs[r["specimen"],int(r["n"])]
        outcomes=terminal[key(r)]
        for v in outcomes.values():
            if verdict(float(v["independent_lower"]),float(v["independent_upper"]),float(v["uncertainty"]))!=v["verdict"]:
                raise ValueError("Terminal independent outlet classification differs")
        qualified=(set(outcomes)=={"lower","upper"} and r["solver_status"]=="accepted" and
                   all(v["verdict"]=="pass" for v in outcomes.values()) and
                   ref["delta_energy"]<=.05e-3 and bool(r["energy_upper"]) and float(r["energy_upper"])<=1e-3)
        if (r["qualified"]=="True")!=qualified:
            raise ValueError("Independent terminal qualification differs")
        if r["policy"]=="fixed10":
            if values or r["lag"]: raise ValueError("Fixed control has no certificate")
            continue
        steps=sorted(values,key=lambda x:int(x["step"]))
        cert=first=possible=None
        for v in steps:
            labels=[]
            for j in ("lower","upper"):
                f=ref["flux"][j]
                x=float(v[j+"_delivered"])
                error=abs(f["J_ref"]-x)
                allowance=nextafter(f["delta"]+float_info.epsilon*(abs(x)+abs(f["J_ref"])),inf)
                lo=max(0.,nextafter(error-allowance,-inf))
                hi=nextafter(error+allowance,inf)
                label=verdict(lo,hi,allowance)
                if ((lo,hi,allowance)!=(float(v[j+"_independent_lower"]),float(v[j+"_independent_upper"]),
                    float(v[j+"_reference_allowance"])) or label!=v[j+"_verdict"] or float(v[j+"_bound"])<lo):
                    raise ValueError("Reference enclosure inconsistent with observed checkpoint")
                labels.append(label)
            state=joint(labels)
            s=int(v["step"])
            if max(float(v[j+"_bound"]) for j in ("lower","upper"))<=TARGET and cert is None: cert=s
            if state=="pass" and first is None: first=s
            if state!="fail" and possible is None: possible=s
        lag=cert-first if cert is not None and first is not None and first==possible else None
        if (str(lag) if lag is not None else "")!=r["lag"]:
            raise ValueError("Lag differs from the stored observed checkpoints")
    components=("cold_seconds","assembly_seconds","setup_seconds","dual_seconds","primal_seconds","monitor_seconds","delivery_seconds")
    coords=[]
    for n in (48,96):
        for specimen in ("S1","S5","S9"):
            for method in MODES:
                group=[r for r in attempts if (int(r["n"]),r["specimen"],r["policy"])==(n,specimen,method)]
                timed=sum(bool(r["cold_seconds"]) for r in group)
                qualified=sum(r["qualified"]=="True" for r in group)
                distinct={r["lag"] for r in group}
                coords.append(dict(n=n,specimen=specimen,policy=method,timed=timed,qualified=qualified,
                    complete=all(r["monitor_status"]=="complete" and r["qualified"]=="True" for r in group),
                    **{k:median(float(r[k]) for r in group) if timed==3 else None for k in components},
                    lag=next(iter(distinct)) if len(distinct)==1 else None))
    save_csv(dest/"cost_coordinates.csv",coords)
    plot_cost_lag(coords,dest)
    resources = []
    for r in coords:
        group = [v for v in attempts if (r["specimen"],r["n"],r["policy"])==
                 (v["specimen"],int(v["n"]),v["policy"])]
        fixed = [v for v in attempts if (r["specimen"],r["n"],"fixed10")==
                 (v["specimen"],int(v["n"]),v["policy"])]
        fixed_complete = all(v["qualified"]=="True" and v["monitor_status"]=="complete" for v in fixed)
        wall = median(float(v["wall_seconds"]) for v in group)
        ref_wall = median(float(v["wall_seconds"]) for v in fixed)
        resources.append(dict(specimen=r["specimen"],n=r["n"],policy=r["policy"],scheduled=len(group),
            qualified=r["qualified"],median_wall_seconds=wall,
            wall_ratio_fixed10=wall/ref_wall if r["complete"] and fixed_complete else None,
            median_cold_seconds=r["cold_seconds"],median_dual_seconds=r["dual_seconds"],
            dual_fraction_of_case_medians=r["dual_seconds"]/r["cold_seconds"] if r["complete"] else None,
            max_peak_rss_bytes=max((int(v["peak_rss_bytes"]) for v in group if v["peak_rss_bytes"]),default=None),
            total_dual_corrections=sum(int(v["dual_corrections"]) for v in group)))
    save_csv(dest/"resource_coordinates.csv",resources)
    ratios=[]
    for n in (48,96):
        for method in MODES:
            for baseline in ("seq10","seq8","fixed10"):
                policy={r["specimen"]:r["cold_seconds"] for r in coords if r["n"]==n and r["complete"] and r["policy"]==method}
                other={r["specimen"]:r["cold_seconds"] for r in coords if r["n"]==n and r["complete"] and r["policy"]==baseline}
                paired={s:policy[s]/other[s] for s in sorted(policy.keys() & other.keys())}
                ratios.append(dict(n=n,policy=method,baseline=baseline,pairs=len(paired),by_specimen=paired,
                    median=median(paired.values()) if paired else None,minimum=min(paired.values(),default=None),
                    maximum=max(paired.values(),default=None),at_most_1p30=sum(v<=1.3 for v in paired.values()) if baseline=="fixed10" else None))
    result=dict(freeze_sha256=hashlib.sha256(payload["freeze.json"]).hexdigest(),enrolled=len(attempts),
                complete=sum(r["monitor_status"]=="complete" for r in attempts),qualified=sum(r["qualified"]=="True" for r in attempts),
                outcomes=dict(Counter(r["monitor_status"] for r in attempts)),
                fallback_slots=sum(r["block_fallback"]=="True" for r in attempts),ratios=ratios)
    save_json(dest/"summary.json",result)
    return result


def solve(args):
    import numpy as np
    from solver.inputs import volume_field
    from solver.fixed import fixed_policy
    from solver.fv import assemble
    from solver.policies import amg
    from solver.reference import build_reference, score
    from .adjoints import certificate
    specimen,field=volume_field(args.archive,args.grid)
    start=perf_counter()
    system=assemble(field)
    M,_=amg(system.A)
    if args.policy=="fixed10":
        trial=fixed_policy(system.A,system.b,system.goals,M.matvec,1e-10)
        x=trial.pop("x")
    else:
        x,trial=certificate(system,M.matvec,args.policy)
    end=perf_counter()
    result=dict(specimen=specimen,n=args.grid,policy=args.policy,status=trial["status"],
                cold_seconds=end-start,iterations=trial.get("iterations"),delivered=trial.get("delivered"),
                system_sha256=system.signature())
    if trial["status"]=="accepted" and args.policy!="fixed10":
        result.update(upper={j:d["upper"] for j,d in trial["checks"][-1]["bounds"].items()},adjoints=trial["adjoints"])
    if args.verify and x is not None:
        ref,cert=build_reference(system)
        scores=score(system,x,trial["delivered"],ref,cert)
        result["independent_energy_upper"]=float(scores["energy_upper"])
        result["independent_flux_verdicts"]={j:v["public"] for j,v in scores["flux"].items()}
        result["independently_qualified"]=bool(scores["energy_qualified"] and
            all(v=="pass" for v in result["independent_flux_verdicts"].values()) and trial["status"]=="accepted")
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    for action,bundle in (("summary","adjoints"),("reliability","reliability")):
        cmd=sub.add_parser(action)
        cmd.add_argument("--input",type=Path,default=Path(__file__).parent/"evidence"/(bundle+".zip"))
        cmd.add_argument("--output",type=Path,default=Path("results/round5")/bundle)
    exp=sub.add_parser("solve")
    exp.add_argument("--policy",choices=MODES,default="seq10")
    exp.add_argument("--grid",type=int,choices=(48,64,96),default=48)
    exp.add_argument("--archive",type=Path)
    exp.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    if args.action=="solve":
        from threadpoolctl import threadpool_limits
        # Import scientific libraries before entering the limit context.
        import pyamg
        with threadpool_limits(limits=1):
            result=solve(args)
    else:
        args.output.mkdir(parents=True,exist_ok=True)
        entry=replay_cost if args.action=="summary" else replay_reliability
        result=entry(read_bundle(args.input),args.output)
    print(json.dumps(result,indent=2,allow_nan=False))
