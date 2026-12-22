"""Nested grouped LODO on the published P2 data and search spaces."""
from __future__ import annotations

import argparse
import ast
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from tempfile import TemporaryDirectory

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "extension"))

from common import build_pipeline, load_config, load_encoder, macro_f1, model_scores, rpath, sigmoid


@lru_cache(maxsize=1)
def embeddings(encoder):
    return load_encoder(load_config(), encoder)


def published_grids():
    path = ROOT / "codes/01-ml-approach.ipynb"
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        code = "".join(cell["source"])
        if "CLASSICAL_MODELS = {" not in code:
            continue
        node = next(
            statement.value for statement in ast.parse(code).body
            if isinstance(statement, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "CLASSICAL_MODELS" for target in statement.targets)
        )
        return {
            ast.literal_eval(name): ast.literal_eval(
                next(value for key, value in zip(spec.keys, spec.values) if ast.literal_eval(key) == "param_grid")
            )
            for name, spec in zip(node.keys, node.values)
        }
    raise ValueError("Published classifier grids not found")


def write_parquet(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def splits(data, corpora, target):
    test = np.flatnonzero(data.dataset == target)
    train = np.flatnonzero(np.isin(data.dataset, corpora) & (data.dataset != target))
    groups = data.dataset[train]
    if not len(test) or set(groups) != set(corpora) - {target}:
        raise ValueError(f"Missing corpus in split for {target}")
    inner = []
    for fit, valid in GroupKFold(n_splits=3).split(train, groups=groups):
        if set(groups[fit]) & set(groups[valid]):
            raise ValueError("Intersecting inner folds")
        inner.append((train[fit], train[valid]))
    return train, test, inner


def svc_gpu_decisions(cfg, candidates, data, fit, valid, cache):
    """Share one standardized RBF Gram matrix across the published C grid."""
    import gc
    import psutil
    from gpu_svc import _resolve_gamma, rbf_kernel_gpu

    pipeline = build_pipeline("svc_rbf", candidates[0], cfg["random_state"])
    scaler = pipeline["scaler"]
    X_fit = scaler.fit_transform(data.X[fit]).astype(np.float64)
    X_valid = scaler.transform(data.X[valid]).astype(np.float64)
    kernel_bytes = 8 * len(fit) ** 2
    gamma = _resolve_gamma(candidates[0]["clf__gamma"], X_fit)
    if any(candidate["clf__gamma"] != candidates[0]["clf__gamma"] for candidate in candidates):
        raise ValueError("GPU Gram reuse requires a single gamma in the published grid")
    with TemporaryDirectory(prefix="gram-", dir=cache) as temporary:
        gram = None
        try:
            if psutil.virtual_memory().available < kernel_bytes + 3 * 2**30:
                gram = np.memmap(Path(temporary) / "gram.bin", dtype=np.float64,
                                 mode="w+", shape=(len(fit), len(fit)))
            gram = rbf_kernel_gpu(X_fit, X_fit, gamma, row_chunk=1024, out=gram)
            decisions = []
            for candidate in candidates:
                model = SVC(kernel="precomputed", C=candidate["clf__C"]).fit(gram, data.y[fit])
                vectors = X_fit[model.support_]
                chunks = []
                for start in range(0, len(valid), 1024):
                    kernel = rbf_kernel_gpu(X_valid[start:start + 1024], vectors, gamma, row_chunk=1024)
                    chunks.append(kernel @ model.dual_coef_[0] + model.intercept_[0])
                decisions.append(np.concatenate(chunks))
                del model
            return decisions
        finally:
            if isinstance(gram, np.memmap):
                del gram
                gc.collect()

def fold_predictions(cfg, classifier, candidates, data, fit, valid, gpu, cache):
    if gpu:
        yield from ((decision > 0).astype(int) for decision in svc_gpu_decisions(cfg, candidates, data, fit, valid, cache))
        return
    X_fit, y_fit = data.X[fit], data.y[fit]
    X_valid = data.X[valid]
    seed = cfg["random_state"]
    if classifier == "gradient_boosting":
        # With fixed random_state, earlier stages of the longer fit equal a separate short fit.
        largest = max(candidates, key=lambda candidate: candidate["clf__n_estimators"])
        model = build_pipeline(classifier, largest, seed).fit(X_fit, y_fit)["clf"]
        stages = {candidate["clf__n_estimators"] for candidate in candidates}
        saved = {n: pred for n, pred in enumerate(model.staged_predict(X_valid), 1) if n in stages}
        yield from (saved[candidate["clf__n_estimators"]] for candidate in candidates)
        return
    if classifier == "random_forest":
        # Extend each forest from 200 to 500 trees with the same random sequence.
        predictions = {}
        for depth in dict.fromkeys(candidate["clf__max_depth"] for candidate in candidates):
            indexes = sorted(
                (i for i, candidate in enumerate(candidates) if candidate["clf__max_depth"] == depth),
                key=lambda index: candidates[index]["clf__n_estimators"],
            )
            forest = build_pipeline(classifier, candidates[indexes[0]], seed, rf_n_jobs=1)
            forest.set_params(clf__warm_start=True)
            for index in indexes:
                forest.set_params(**candidates[index]).fit(X_fit, y_fit)
                predictions[index] = forest.predict(X_valid)
        yield from (predictions[index] for index in range(len(candidates)))
        return
    for candidate in candidates:
        model = build_pipeline(classifier, candidate, seed, rf_n_jobs=1, use_gpu=gpu)
        yield model.fit(X_fit, y_fit).predict(X_valid)


def run_task(cache, cfg, encoder, classifier, target, grid, gpu):
    key = f"{encoder}__{classifier}__{target}"
    pred_path = cache / f"{key}__pred.parquet"
    if pred_path.exists():
        return
    started = time.perf_counter()
    data = embeddings(encoder)
    train, test, inner = splits(data, cfg["datasets"], target)
    candidates = list(ParameterGrid(grid))
    results = []
    for fold, (fit, valid) in enumerate(inner, 1):
        fold_path = cache / f"{key}__cv{fold}.parquet"
        if not fold_path.exists():
            y_valid = data.y[valid]
            scores = [
                {"candidate": i, "macro_f1": macro_f1(y_valid, pred)}
                for i, pred in enumerate(fold_predictions(cfg, classifier, candidates, data, fit, valid, gpu, cache))
            ]
            write_parquet(pd.DataFrame(scores).assign(fold=fold), fold_path)
        results.append(pd.read_parquet(fold_path))
    scoring = pd.concat(results).groupby("candidate").macro_f1.mean()
    winner = int(scoring.idxmax())
    if gpu:
        decision, = svc_gpu_decisions(cfg, [candidates[winner]], data, train, test, cache)
        pred, prob, kind = (decision > 0).astype(int), sigmoid(decision), "sigmoid_of_decision_function"
    else:
        final = build_pipeline(classifier, candidates[winner], cfg["random_state"], rf_n_jobs=1)
        final.fit(data.X[train], data.y[train])
        pred, prob, kind = model_scores(final, data.X[test])
    predictions = pd.DataFrame({
        "encoder": encoder, "classifier": classifier, "held_out_dataset": target,
        "idx": data.idx[test], "split": data.split[test], "true_label_id": data.y[test],
        "pred_label_id": pred, "prob_real": prob.astype(np.float32), "score_kind": kind,
        "n_train": len(train), "n_test": len(test), "candidate": winner,
        "cv_macro_f1": scoring.loc[winner], "params": json.dumps(candidates[winner], sort_keys=True),
        "backend": "gpu_gram_matrix" if gpu else "cpu",
    })
    write_parquet(predictions, pred_path)
    print(f"OK {key}: CV={scoring.loc[winner]:.4f}, {time.perf_counter()-started:.1f}s", flush=True)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--mode", choices=["cpu", "svc", "all"], default="all")
    parser.add_argument("--svc-backend", choices=["gpu", "cpu"], default="cpu")
    parser.add_argument("--target", action="append")
    parser.add_argument("--encoder", action="append")
    parser.add_argument("--classifier", action="append")
    args = parser.parse_args()
    cfg = load_config()
    if args.svc_backend == "gpu" and args.mode != "cpu":
        from gpu_svc import torch_cuda_available
        if not torch_cuda_available():
            parser.error("GPU requested, but CUDA is unavailable")
    grids = published_grids()
    if set(grids) != set(cfg["classifiers"]):
        raise ValueError("Notebook grids and experiment configuration disagree")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    for values, allowed in ((args.target, cfg["datasets"]), (args.encoder, cfg["encoders"]),
                            (args.classifier, cfg["classifiers"])):
        if values and not set(values) <= set(allowed):
            parser.error(f"Unknown selection: {set(values) - set(allowed)}")

    paths = [Path(__file__), ROOT / "extension/config.yaml", ROOT / "extension/common.py",
             ROOT / "extension/gpu_svc.py", ROOT / "codes/01-ml-approach.ipynb"]
    paths += sorted(p for p in rpath(cfg, "embeddings_dir").rglob("*")
                    if p.suffix in {".npy", ".csv"})
    manifest = {
        "inputs_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths},
        "seed": cfg["random_state"], "inner_folds": 3, "scoring": "mean fold macro-F1",
        "tie_break": "first candidate in ParameterGrid order", "grids": grids,
        "svc_backend": args.svc_backend, "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
    }
    serialized = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    version = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
    cache = HERE / "cache" / version
    cache.mkdir(parents=True, exist_ok=True)
    # CPU and SVC invocations can work on disjoint tasks in the same cache.
    (cache / f"manifesto_{args.mode}.json").write_text(serialized, encoding="utf-8")

    corpora = args.target or cfg["datasets"]
    encoders = args.encoder or cfg["encoders"]
    classifiers = args.classifier or [
        "gradient_boosting", "gaussian_nb", "random_forest", "logreg", "decision_tree",
        "linearsvc", "knn", "svc_rbf",
    ]
    tasks = [(e, c, d) for c in classifiers for d in corpora for e in encoders
             if args.mode == "all" or (c == "svc_rbf") == (args.mode == "svc")]
    priority = {name: i for i, name in enumerate(classifiers)}
    tasks.sort(key=lambda task: (
        0 if task[1] == "gaussian_nb" else 1,
        (corpora.index(task[2]) * len(encoders) + encoders.index(task[0])) // 4,
        priority[task[1]],
    ))
    cpu, gpu = [], []
    for encoder, classifier, target in tasks:
        use_gpu = args.svc_backend == "gpu" and classifier == "svc_rbf"
        items = gpu if use_gpu else cpu
        items.append((cache, cfg, encoder, classifier, target, grids[classifier], use_gpu))
    print(f"{cache.name}: {len(cpu)} CPU tasks and {len(gpu)} GPU tasks", flush=True)
    Parallel(n_jobs=args.jobs, pre_dispatch=args.jobs, batch_size=1, verbose=5)(
        delayed(run_task)(*task) for task in cpu
    )
    for task in gpu:
        run_task(*task)


if __name__ == "__main__":
    main()
