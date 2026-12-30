"""Product-grouped stacking and calibration of the adaptive visual screen."""
import argparse
import csv
import json
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression

from pill_recognition.models.adaptive import BRANCHES, VERSION, matrix, predict, standardize
from pill_recognition.models.pair_anomaly import research_label
from pill_recognition.training.adaptive_data import MODEL, OUT, dependencies, digest, joined, product_folds
from pill_recognition.training.anomaly_data import check_splits
from pill_recognition.training.train_anomaly import performance, save_json, shortcut_audit
from pill_recognition.training.train_imprint_anomaly import choose_threshold
from pill_recognition.training.train_surface import utility
from pill_recognition.training.v9_features import setup


def design(profile):
    pair = ["pair","ambiguity"]
    imprint = ["conflict","weak","drop","disagreement","exclusive"]
    surface = ["joint","worst","reference"]
    if profile in ("support","rich","overlap"):
        imprint += ["support","peak","rank","print_conflict","text_conflict"]
    if profile in ("overlap","rich"):
        imprint += ["shared","no_overlap"]
    if profile=="rich":
        imprint += ["tilt","print_weak","text_weak","strong"]
        surface += ["coating","texture","cnn"]
    return pair,imprint,surface


CONTEXT = {
    "quality": ["focus","contrast","focus_gap","support","margin","ambiguity"],
    "support": ["support","peak","margin","separation","ambiguity","disagreement"],
    "joint": ["focus","focus_gap","support","peak","ambiguity","separation",
              "disagreement","worst","conflict","pair"],
    "agreement": ["ambiguity","shared","support","focus","margin","tilt","reference"],
}


def candidates():
    for profile,context in (("basic","quality"),("support","support"),("overlap","agreement"),
                            ("rich","joint"),("overlap","joint")):
        for penalty in (.1,.025):
            yield dict(profile=profile,context=context,penalty=penalty,hard=.75)
    for hard in (.6,.9):
        for profile,context in (("basic","support"),("overlap","quality"),("rich","agreement"),
                                ("support","joint"),("overlap","support")):
            yield dict(profile=profile,context=context,penalty=.05,hard=hard)


def gate_objective(params, context, experts, labels, w, penalty):
    """Mean weighted log loss with a regularized softmax gate and one intercept."""
    gate = params[:-1].reshape(context.shape[1], len(BRANCHES))
    mixing = softmax(context @ gate,axis=1)
    blend = (mixing*experts).sum(1)
    logits = blend+params[-1]
    loss = w @ (np.logaddexp(0,logits)-labels*logits)
    delta = w*(expit(logits)-labels)
    gradient = context.T @ (delta[:,None]*mixing*(experts-blend[:,None]))
    return (loss+.5*penalty*(gate*gate).sum(),
            np.r_[(gradient+penalty*gate).ravel(),delta.sum()])


def fit(raw, group, ix, config):
    branches = design(config["profile"])
    context = CONTEXT[config["context"]]
    keys = sorted(set(context).union(*branches))
    x = matrix(raw,keys)[ix]
    center,scale = x.mean(0),x.std(0).clip(.01)
    z = standardize(x,center,scale)
    g = group[ix]
    labels = (g>0).astype(float)
    counts = np.bincount(g,minlength=3)
    if not counts.min():
        raise ValueError("Missing control group")
    hard = config["hard"]
    weights = (.5*np.array([1.,1-hard,hard])/counts)[g]
    coef = np.zeros((len(keys),len(branches)))
    bias = np.zeros(len(branches))
    for j,names in enumerate(branches):
        cols = [keys.index(k) for k in names]
        clf = LogisticRegression(C=.22, max_iter=500,tol=1e-8)
        # Keep regularization fixed when fitting more examples after cross-validation.
        clf.fit(z[:,cols],labels,sample_weight=weights*350)
        coef[cols,j] = clf.coef_[0]
        bias[j] = clf.intercept_[0]
    expert = z@coef+bias
    cols = [keys.index(k) for k in context]
    inputs = np.column_stack([z[:,cols],np.ones(len(ix))])
    solution = minimize(gate_objective,np.zeros(inputs.shape[1]*3+1),jac=True,method="L-BFGS-B",
                        args=(inputs,expert,labels,weights,config["penalty"]),
                        options=dict(maxiter=300,ftol=1e-11))
    if not solution.success:
        raise ValueError(solution.message)
    gate = np.zeros_like(coef)
    params = solution.x[:-1].reshape(-1,len(branches))
    gate[cols] = params[:-1]
    return dict(keys=keys,center=center.tolist(),scale=scale.tolist(),coef=coef.tolist(),
                bias=bias.tolist(),gate=gate.tolist(),prior=params[-1].tolist(),
                offset=float(solution.x[-1]))


def crossfit(raw, group, folds, config):
    result = np.zeros((len(group),1+len(BRANCHES)))
    count = np.zeros(len(group))
    for train, held in folds:
        model = fit(raw,group,train,config)
        scores,weights = predict({k:v[held] for k,v in raw.items()},model)
        result[held] += np.column_stack([scores,weights])
        count[held] += 1
    if not count.min():
        raise ValueError("Unscored development rows")
    result /= count[:,None]
    return result[:,0],result[:,1:]


def groups(rows):
    kinds = ["matched","random","lookalike"]
    group = np.array([kinds.index(r["condition"]) for r in rows])
    if not np.array_equal(group,np.repeat(np.arange(3),len(group)//3)):
        raise ValueError("Expected three ordered equal control groups")
    return group


def select(data):
    group = groups(data.rows)
    folds = list(product_folds(data.rows))
    n = len(group)//3
    previous = [sum(int(r[key]) for r in data.rows[:n]) for key in ("imprint_flag","flagged")]
    limit = min(previous)-1
    history,best = [],None
    for i,config in enumerate(candidates(),1):
        scores,weights = crossfit(data.raw,group,folds,config)
        cutoff = choose_threshold(scores,limit,int(np.ceil(.95*n)))
        row = dict(iteration=i,config=config,threshold=cutoff)
        if cutoff is not None:
            row.update(performance(scores>=cutoff,scores))
            if best is None or utility(row)>utility(best):
                best,held_scores,held_weights = row,scores,weights
        history.append(row)
        print(i,config,row.get("lookalike_detected"),row.get("false_flags"),
              row.get("random_detected"),row.get("balanced_accuracy"),flush=True)
        if i>=12 and best and i-best["iteration"]>=5:
            break
    if best is None:
        raise ValueError("No candidate met the validation limits")
    state = fit(data.raw,group,np.arange(len(group)),best["config"])
    model = dict(version=VERSION,depends=dependencies(),iteration=best["iteration"],
                 state=state,config=best["config"],threshold=best["threshold"],
                 false_flag_limit=limit,validation_folds=len(folds))
    return model,history,held_scores,held_weights


def report(split,data,model,scores,weights):
    flags = scores>=model["threshold"]
    result = dict(model_sha256=digest(MODEL),verified_counterfeit_accuracy=None,
                  scoring="cross_fitted" if split=="val" else "frozen")
    rows = []
    for i,r in enumerate(data.rows):
        fields = (("example","source","label","product") if split=="published" else
                  ("condition","front","back","front_product","back_product"))
        weak = bool(int(r["ambiguous_id"]))
        rows.append(dict(**{k:r[k] for k in fields},identified=r["identified"],
                         imprint_flag=int(r["imprint_flag"]),surface_flag=int(r["flagged"]),
                         anomaly_score=float(scores[i]),flagged=int(flags[i]),
                         ambiguous_id=int(weak),research_label=research_label(flags[i],weak),
                         **{name+"_weight":float(w) for name,w in zip(BRANCHES,weights[i])}))
    if split=="published":
        result["examples"] = rows
        result["decisions"] = {k:dict(Counter(r["research_label"] for r in rows if r["label"]==k))
                               for k in sorted({r["label"] for r in rows})}
    else:
        groups(data.rows)
        with (OUT/f"{split}.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        result.update(selected=performance(flags,scores),shortcut_audit=shortcut_audit(data.paths,flags))
        for name in ("imprint","surface"):
            old = np.array([bool(r[name+"_flag"]) for r in rows])
            result[name] = performance(old)
        for group,idx in zip(("matched","random","lookalike"),np.split(np.arange(len(rows)),3)):
            result[group] = dict(Counter(rows[i]["research_label"] for i in idx))
    save_json(OUT/f"{split}.json",result)
    print(split,result.get("selected",result.get("decisions")),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--evaluate",action="store_true")
    args = parser.parse_args()
    if args.workers<1:
        parser.error("Positive worker count required")
    setup()
    check_splits()
    if args.evaluate:
        from pill_recognition.scripts.screen_adaptive import load_model
        model = load_model(MODEL)
        for split in ("test","published"):
            data = joined(split,args.workers)
            report(split,data,model,*predict(data.raw,model["state"]))
        return
    data = joined("val",args.workers)
    model,history,scores,weights = select(data)
    save_json(OUT/"iterations.json",history)
    save_json(MODEL,model)
    print("Selected",model["iteration"],model["threshold"],flush=True)
    report("val",data,model,scores,weights)


if __name__=="__main__":
    main()
