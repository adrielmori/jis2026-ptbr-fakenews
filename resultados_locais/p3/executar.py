"""Prospective P3, with disjoint calibration and threshold-selection sets."""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import sys
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold, ParameterGrid, train_test_split
from sklearn.calibration import _SigmoidCalibration
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "extension"), str(HERE.parent / "p2")]
from common import load_config, load_encoder, load_best_params, build_pipeline, macro_f1, sigmoid
from executar_p2 import published_grids, svc_gpu_decisions, write_parquet
from gpu_svc import gpu_svc_enabled
from resumir import consolidate

SEED = 42
CFG = load_config()


def checkpoint(status, completed, **extra):
    p = HERE / "checkpoint.json"
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(status=status, completed=completed, expected=44,
        utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
        command=[sys.executable, *sys.argv], logs=["exec.stdout.log", "exec.stderr.log"], **extra),
        indent=2), encoding="utf-8")
    temp.replace(p)


def split(data, outer):
    strat = pd.Series(data.dataset).astype(str) + "|" + pd.Series(data.y).astype(str)
    if outer == "P1":
        train = np.flatnonzero(data.split == "train")
        pool = np.flatnonzero(data.split == "val")
        test = np.flatnonzero(data.split == "test")
        cal, val = train_test_split(pool, test_size=.5, stratify=strat.iloc[pool], random_state=SEED)
    else:
        test = np.flatnonzero(data.dataset == outer)
        pool = np.flatnonzero(data.dataset != outer)
        train, hold = train_test_split(pool, test_size=.30, stratify=strat.iloc[pool], random_state=SEED)
        cal, val = train_test_split(hold, test_size=.5, stratify=strat.iloc[hold], random_state=SEED)
    parts = {x: np.sort(y) for x, y in zip(("train","calibration","threshold_validation","test"), (train,cal,val,test))}
    assert len(np.unique(np.concatenate(list(parts.values())))) == len(data.idx) == sum(map(len, parts.values()))
    assert all(len(np.unique(data.y[p])) == 2 for p in parts.values())
    if outer != "P1":
        assert set(data.dataset[test]) == {outer}
        assert all(outer not in data.dataset[p] for name,p in parts.items() if name != "test")
    return parts


def decisions(data, classifier, candidates, fit, evaluate, gpu):
    if classifier == "svc_rbf" and gpu:
        return svc_gpu_decisions(CFG, candidates, data, fit, evaluate, HERE / "cache")
    scores = []
    for params in candidates:
        pipe = build_pipeline(classifier, params, SEED, rf_n_jobs=1)
        pipe.fit(data.X[fit], data.y[fit])
        scores.append(pipe.decision_function(data.X[evaluate]))
    return scores


def run_one(encoder, classifier, outer, cache, gpu, grids, original):
    key = f"{outer}__{encoder}__{classifier}"
    path = cache / f"{key}__scores.parquet"
    if path.exists():
        return
    data = load_encoder(CFG, encoder)
    parts = split(data, outer)
    train = parts["train"]
    rows = []
    for role, ix in parts.items():
        rows.append(pd.DataFrame(dict(outer=outer, encoder=encoder, classifier=classifier,
            idx=data.idx[ix], corpus=data.dataset[ix], original_split=data.split[ix],
            partition=role, true_label_id=data.y[ix])))
    write_parquet(pd.concat(rows, ignore_index=True), cache / f"{key}__partitions.parquet")
    cv_rows, memberships = [], []
    if outer == "P1":
        chosen = original[(encoder, classifier)]
    else:
        candidates = list(ParameterGrid(grids[classifier]))
        for fold, (a,b) in enumerate(GroupKFold(n_splits=3).split(train, groups=data.dataset[train]),1):
            fit, valid = train[a], train[b]
            assert not set(data.dataset[fit]) & set(data.dataset[valid])
            for role, indices in [("cv_train",fit),("cv_validation",valid)]:
                memberships.append(pd.DataFrame(dict(outer=outer, encoder=encoder,classifier=classifier,
                    fold=fold, role=role,idx=data.idx[indices],corpus=data.dataset[indices])))
            targets = data.y[valid]
            for i, score in enumerate(decisions(data,classifier,candidates,fit,valid,gpu)):
                cv_rows.append(dict(fold=fold,candidate=i,params=json.dumps(candidates[i],sort_keys=True),
                                    macro_f1=macro_f1(targets,(score>0).astype(int))))
        cv = pd.DataFrame(cv_rows)
        cv.to_csv(cache / f"{key}__cv.csv", index=False)
        write_parquet(pd.concat(memberships,ignore_index=True),cache / f"{key}__cv_ids.parquet")
        winner = int(cv.groupby("candidate").macro_f1.mean().idxmax())
        chosen = candidates[winner]
    evaluate = np.concatenate([parts[p] for p in ("calibration","threshold_validation","test")])
    score, = decisions(data,classifier,[chosen],train,evaluate,gpu)
    nc = len(parts["calibration"])
    ycal = data.y[parts["calibration"]]
    probabilities = {"raw": sigmoid(score),
        "sigmoid": _SigmoidCalibration().fit(score[:nc],ycal).predict(score),
        "isotonic": IsotonicRegression(out_of_bounds="clip").fit(score[:nc],ycal).predict(score)}
    tags = np.repeat(["calibration","threshold_validation","test"], [len(parts[p]) for p in ("calibration","threshold_validation","test")])
    results = []
    for condition,p in probabilities.items():
        results.append(pd.DataFrame(dict(outer=outer, scenario="indist" if outer=="P1" else "lodo",
            pipeline=f"{encoder} + {classifier}",encoder=encoder,classifier=classifier,
            partition=tags,original_split=data.split[evaluate],corpus=data.dataset[evaluate],idx=data.idx[evaluate],
            true_label_id=data.y[evaluate],condition=condition,decision_score=score,prob_real=p,
            params=json.dumps(chosen,sort_keys=True),backend="gpu_gram" if gpu and classifier=="svc_rbf" else "cpu")))
    write_parquet(pd.concat(results,ignore_index=True),path)
    print("Completed",key,chosen,flush=True)


def main():
    grids = published_grids()
    original = load_best_params(CFG)
    gpu = gpu_svc_enabled(CFG)
    files = [Path(__file__), HERE/"resumir.py", ROOT/"extension/config.yaml",
             ROOT/"extension/common.py", ROOT/"extension/gpu_svc.py", HERE.parent/"p2/executar_p2.py",
             ROOT/"codes/01-ml-approach.ipynb", ROOT/"codes/results/classical_models/classical_models_results.csv"]
    files += sorted(p for p in (ROOT/"codes/results/embeddings").rglob("*") if p.suffix in [".npy",".csv"])
    hashes = {}
    for file in files:
        with file.open("rb") as stream: hashes[str(file.relative_to(ROOT))] = hashlib.file_digest(stream,"sha256").hexdigest()
    manifest = dict(seed=SEED,gpu=gpu,sklearn=sklearn.__version__,hashes=hashes,
                    p1_validation=[.5,.5],cross_source=[.7,.15,.15],inner_folds=3,
                    grids={k:grids[k] for k in ("svc_rbf","logreg")})
    key = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:16]
    cache = HERE/"cache"/key
    cache.mkdir(exist_ok=True)
    (HERE/"manifesto.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    tasks=[(e,c,o) for o in ["P1",*CFG["datasets"]] for e,c in CFG["calibration"]["pipelines"]]
    try:
        for encoder,classifier,outer in tasks:
            n=len(list(cache.glob("*__scores.parquet")))
            checkpoint("running",n,cache=key,current=[encoder,classifier,outer])
            run_one(encoder,classifier,outer,cache,gpu,grids,original)
            n=len(list(cache.glob("*__scores.parquet")))
            checkpoint("running",n,cache=key)
            if n==4 or n==44: consolidate(cache)
        checkpoint("complete",44,cache=key)
    except Exception as exc:
        checkpoint("blocked",len(list(cache.glob("*__scores.parquet"))),cache=key,error=repr(exc))
        raise


if __name__ == "__main__":
    main()
