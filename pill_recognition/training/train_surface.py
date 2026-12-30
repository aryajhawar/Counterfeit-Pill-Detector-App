"""Train on existing pill images and select on validation controls only."""
import argparse
import csv
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from pill_recognition.models.imprint_screen import baseline, fuse
from pill_recognition.models.surface import COAT, HAND, MARKS, VERSION, describe, distances, interior, perturb
from pill_recognition.models.surface_screen import mark_scores, measurements, predict
from pill_recognition.training.anomaly_data import check_splits
from pill_recognition.training.surface_data import (
    BASE, MODEL, OUT, digest, evaluation, probes, setup, training,
)
from pill_recognition.training.train_anomaly import performance, save_json, shortcut_audit
from pill_recognition.training.train_imprint_anomaly import choose_threshold


def fit_head(x, y, cols=slice(None), weights=None):
    center, scale = x.mean(0), x.std(0).clip(.0001)
    z = np.clip((x-center)/scale,-6,6)
    model = LogisticRegression(C=.08, max_iter=600)
    model.fit(z[:,cols],y,sample_weight=weights)
    coef = np.zeros(z.shape[1])
    coef[cols] = model.coef_[0]
    np.testing.assert_allclose(model.decision_function(z[:,cols]), z@coef+model.intercept_[0],atol=1e-7)
    return dict(center=center.tolist(), scale=scale.tolist(), coef=coef.tolist(),
                bias=float(model.intercept_[0]))


def fit(data):
    q, ref = data.query, data.ref
    f,b = data.front, data.back
    n = len(q)
    labels = np.arange(3*n) >= n
    weights = np.where(labels,.5,1.)
    x = distances(q[f,0],q[b,1])
    end = 4+HAND-COAT
    heads = {name:fit_head(x,labels,cols,weights) for name,cols in (
        ("texture",slice(4,end)),("coating",slice(0,4)),("cnn",slice(end,None)),
        ("joint",slice(None)))}
    heads["hard"] = fit_head(x,labels,weights=np.repeat([1.,.15,.85],n))
    # Both faces train against their own catalog photographs and those from other products.
    # No catalog IDs or image metadata enter the model.
    r = distances(q[f],ref[b]).reshape(6*n,-1)
    heads["reference"] = fit_head(r,labels.repeat(2),weights=weights.repeat(2))
    original = q.reshape(n*2,-1)[:,COAT:HAND]
    altered = probes(data.paths)[:,COAT:HAND]
    heads["marks"] = fit_head(np.vstack([original,altered]),np.arange(4*n)>=2*n)
    return heads


def candidates():
    for key in ("texture","coating","cnn","reference","joint","hard","worst"):
        yield {"imprint":1,key:.35}
    for key in ("joint","hard","reference"):
        yield {"imprint":1,key:.7}
    for strength in (.12,.25,.45):
        yield {"imprint":1,"hard":.3,"worst":strength}
    for strength in (.1,.2,.3):
        yield {"imprint":1,"joint":.35,"reference":.25,"marks":strength}
    for key in ("cnn","hard","coating","joint"):
        yield {"imprint":1,"worst":.4,key:.5,"marks":.1}


def utility(metrics):
    return (4*metrics["lookalike_detected"] + metrics["random_detected"] -
            5*metrics["false_flags"], metrics["lookalike_detected"], metrics["auc"])


def scales_for(raw):
    scales = {}
    for key, values in raw.items():
        lo,mid,hi = np.percentile(values,[10,50,90])
        scales[key] = [float(mid),max(float(hi-lo)/3,.01)]
    return scales


def freeze(raw, old, log):
    """Export the strongest surface candidate even if it loses to the imprint baseline."""
    viable = [row for row in log if row["threshold"] is not None]
    if not viable:
        raise ValueError("No surface candidate met validation limits")
    best = max(viable, key=utility)
    scales = scales_for(raw)
    previous = performance(old,raw["imprint"])
    return dict(iteration=best["iteration"],weights=best["weights"],threshold=best["threshold"],
                scales={k:scales[k] for k in best["weights"]},
                beats_imprint_validation=utility(best)>utility(previous),
                mark_threshold=float(np.percentile(raw["marks"][:len(old)//3],95)))


def select(raw, old):
    """Use the imprint screen's 4:1 lookalike weighting and original as incumbent."""
    base = performance(old,raw["imprint"])
    n = len(old)//3
    scales = scales_for(raw)
    best_key = utility(base)
    best_iteration = 0
    log = []
    for i,weights in enumerate(candidates(),1):
        trial = dict(iteration=i,weights=weights,scales={k:scales[k] for k in weights})
        scores = fuse(raw,trial)
        cut = choose_threshold(scores,min(base["false_flags"],int(n*.1)),int(np.ceil(.95*n)))
        row = dict(iteration=i,weights=weights,threshold=cut)
        if cut is not None:
            metrics = performance(scores>=cut,scores)
            row.update(metrics)
            if utility(metrics) > best_key:
                best_iteration = i
                best_key = utility(metrics)
        log.append(row)
        print(i, weights, row.get("lookalike_detected"),row.get("false_flags"), flush=True)
        if i >= 12 and i-best_iteration >= 5:
            break
    return freeze(raw,old,log),log


def mark_audit(data, model):
    """Stress the separate mark check on held-out product photos without changing identity."""
    n = len(data.rows)//3
    original = mark_scores(data.query[:n],model["heads"]["marks"])
    cutoff = model["mark_threshold"]
    report = dict(n=n, original_flags=int((original.max(1)>=cutoff).sum()))
    for j,kind in enumerate(MARKS):
        # Use the same unmodified opposite face for each paired sensitivity comparison.
        modified = np.stack([describe(perturb(interior(pair[i%2]),kind,90000+j*n+i))
                             for i,pair in enumerate(data.paths[:n])])
        scores = original.copy()
        scores[np.arange(n),np.arange(n)%2] = mark_scores(modified,model["heads"]["marks"])
        before, after = original.max(1),scores.max(1)
        report[kind] = dict(flagged=int((after>=cutoff).sum()),
                            new_flags=int(((before<cutoff)&(after>=cutoff)).sum()),
                            auc=float(roc_auc_score(np.arange(2*n)>=n,np.r_[before,after])))
    return report


def report(split,data,model):
    rows, flags, scores = predict(data,model)
    before, old = baseline(data)
    result = dict(model_sha256=digest(MODEL), verified_counterfeit_accuracy=None,
                  verified_defect_accuracy=None)
    if split == "published":
        fields = ("example","source","product","label")
        examples = [dict(**{k:r[k] for k in fields},**out) for r,out in zip(data.rows,rows)]
        result["examples"] = examples
        result["decisions"] = {label:dict(Counter(r["research_label"] for r in examples
                                               if r["label"]==label))
                               for label in sorted({r["label"] for r in examples})}
    else:
        fields = ("condition","front","back","front_product","back_product")
        with (OUT/f"{split}.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,[*fields,*rows[0]],lineterminator="\n")
            writer.writeheader()
            for r,out in zip(data.rows,rows):
                writer.writerow(dict(**{k:r[k] for k in fields},**out))
        result.update(baseline=performance(old,before),selected=performance(flags,scores),
                      shortcut_audit=shortcut_audit(data.paths,flags))
        for group,idx in zip(("matched","random","lookalike"),np.split(np.arange(len(rows)),3)):
            result[group] = dict(new_flags=int((~old[idx]&flags[idx]).sum()),
                                 removed_flags=int((old[idx]&~flags[idx]).sum()),
                                 decisions=dict(Counter(rows[i]["research_label"] for i in idx)))
        if split=="test":
            result["simulated_marks"] = mark_audit(data,model)
    save_json(OUT/f"{split}.json",result)
    print(split,result.get("selected",result.get("decisions")),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate",action="store_true")
    args = parser.parse_args()
    setup()
    check_splits()
    if args.evaluate:
        from pill_recognition.scripts.screen_surface import load_model
        model = load_model(MODEL)
        for split in ("test","published"):
            report(split,evaluation(split),model)
        return
    train = training()
    heads = fit(train)
    val = evaluation("val")
    raw,_ = measurements(val,heads)
    best,log = select(raw,baseline(val)[1])
    model = dict(version=VERSION,imprint_sha256=digest(BASE/"selected.json"),
                 training_pairs=len(train.query),heads=heads,**best)
    save_json(MODEL,model)
    save_json(OUT/"iterations.json",log)
    print("Surface candidate",best,flush=True)
    report("val",val,model)


if __name__=="__main__":
    main()
