import os, json, random, itertools
from time import perf_counter
from importlib import import_module
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (confusion_matrix, accuracy_score, f1_score, precision_score,
                             recall_score, cohen_kappa_score, roc_auc_score,
                             average_precision_score, brier_score_loss)

# ================= SETTINGS (change these) =================
dbName      = "Database.csv"      # features, last column = label (0/1)
OPTIMIZER   = "gwo"               # gwo, hho, pso, woa, ga
results_dir = "/content/drive/MyDrive/nested_CPB_gwo"   # new folder for every run type
SEEDS       = [42, 123, 2024, 777, 999]
N_SPLITS    = 10
INNER_CV    = 10                  # CV used inside the fitness function
N, T        = 10, 10              # wolves, iterations (as written in the paper)
# ===========================================================

os.makedirs(results_dir, exist_ok=True)
jfs = import_module(f"FS.{OPTIMIZER}").jfs

ds = pd.read_csv(dbName)
X = ds.iloc[:, :-1].values.astype(np.float32)
y = ds.iloc[:, -1].astype(int).values
print("Images:", len(y), "| per class:", np.bincount(y))   # check against your paper


def evaluate(model, X_train, y_train, X_test, y_test):
    start = perf_counter()
    model.fit(X_train, y_train)
    fit_s = perf_counter() - start
    start = perf_counter()
    y_pred = model.predict(X_test)
    ms_per_image = 1000 * (perf_counter() - start) / len(y_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    metrics = dict(
        Accuracy=accuracy_score(y_test, y_pred),
        F1=f1_score(y_test, y_pred, zero_division=0),
        Precision=precision_score(y_test, y_pred, zero_division=0),
        Recall=recall_score(y_test, y_pred, zero_division=0),
        Specificity=tn / (tn + fp),
        Kappa=cohen_kappa_score(y_test, y_pred),
        ROC_AUC=roc_auc_score(y_test, y_prob),
        AP=average_precision_score(y_test, y_prob),
        Brier=brier_score_loss(y_test, y_prob),
        TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
        Fit_s=fit_s, Classifier_ms_per_image=ms_per_image)
    return {k: float(v) for k, v in metrics.items()}, y_prob


def run_fold(seed, fold, train_idx, test_idx):
    path = os.path.join(results_dir, f"seed{seed}_fold{fold}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    random.seed(seed)
    np.random.seed(seed)

    # 1) scaler learns from training data only
    scaler = MinMaxScaler().fit(X[train_idx])
    X_train, X_test = scaler.transform(X[train_idx]), scaler.transform(X[test_idx])
    y_train, y_test = y[train_idx], y[test_idx]

    # 2) feature selection sees training data only
    opts = {"N": N, "T": T, "k": 5, "CFName": "SVM", "cv": INNER_CV}
    start = perf_counter()
    result = jfs(X_train, y_train, opts)
    select_s = perf_counter() - start
    selected = np.asarray(result["sf"], dtype=int).reshape(-1)
    d = len(selected)

    # 3) all models use the same split
    A, B = X_train[:, selected], X_test[:, selected]
    rand = np.random.default_rng(1000 * seed + fold).choice(X.shape[1], d, replace=False)
    pca = PCA(min(d, len(train_idx) - 1), random_state=seed).fit(X_train)

    def svm():
        return SVC(kernel="linear", probability=True, random_state=seed)

    runs = {
        "RGS":        (svm(), A, B),
        "LR":         (LogisticRegression(max_iter=1000), A, B),
        "DT":         (DecisionTreeClassifier(random_state=seed), A, B),
        "NB":         (GaussianNB(), A, B),
        "Full_SVM":   (svm(), X_train, X_test),
        "Random_SVM": (svm(), X_train[:, rand], X_test[:, rand]),
        "PCA_SVM":    (svm(), pca.transform(X_train), pca.transform(X_test)),
    }
    record = dict(seed=seed, fold=fold, n_train=len(train_idx), n_test=len(test_idx),
                  n_features=d, select_s=select_s, selected=selected.tolist(),
                  curve=np.asarray(result["c"]).reshape(-1).tolist(),
                  test_idx=test_idx.tolist(), y_true=y_test.tolist(), models={}, probs={})
    for name, (model, tr, te) in runs.items():
        record["models"][name], prob = evaluate(model, tr, y_train, te, y_test)
        record["probs"][name] = prob.tolist()

    with open(path, "w") as f:
        json.dump(record, f)
    print(f"seed {seed} fold {fold}: {d} features, "
          f"accuracy {record['models']['RGS']['Accuracy']:.4f}, selection {select_s:.0f}s")
    return record


records = []
for seed in SEEDS:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        records.append(run_fold(seed, fold, train_idx, test_idx))

rows = pd.DataFrame([dict(Seed=r["seed"], Fold=r["fold"], Model=m, Features=r["n_features"],
                          Select_s=r["select_s"], **v)
                     for r in records for m, v in r["models"].items()])
rows.to_csv(os.path.join(results_dir, "per_fold.csv"), index=False)

# mean and SD over folds, for each seed; then across seeds
by_seed = rows.drop(columns="Fold").groupby(["Model", "Seed"]).mean()
rows.drop(columns="Fold").groupby(["Model", "Seed"]).agg(["mean", "std"]).to_csv(
    os.path.join(results_dir, "summary_by_seed.csv"))
by_seed.groupby("Model").agg(["mean", "std"]).to_csv(
    os.path.join(results_dir, "summary_across_seeds.csv"))

# corrected resampled t-test (seeds averaged inside each fold number) + Holm
acc = rows.groupby(["Model", "Fold"])["Accuracy"].mean().unstack().T
ratio = np.mean([r["n_test"] / r["n_train"] for r in records])
tests = []
for m in acc.columns.drop("RGS"):
    diff = acc["RGS"] - acc[m]
    se = np.sqrt((1 / N_SPLITS + ratio) * diff.var())
    half = stats.t.ppf(0.975, N_SPLITS - 1) * se
    p = 2 * stats.t.sf(abs(diff.mean() / se), N_SPLITS - 1) if se > 0 else np.nan
    tests.append(dict(vs=m, diff=diff.mean(), ci_low=diff.mean() - half,
                      ci_high=diff.mean() + half, p_raw=p))
tests = pd.DataFrame(tests).sort_values("p_raw")
tests["p_holm"] = np.minimum(1, np.maximum.accumulate(
    tests["p_raw"] * np.arange(len(tests), 0, -1)))
tests.to_csv(os.path.join(results_dir, "tests.csv"), index=False)

# how similar are the features chosen by different seeds? (same fold number)
jaccard = []
for fold in range(1, N_SPLITS + 1):
    sets = [set(r["selected"]) for r in records if r["fold"] == fold]
    jaccard += [len(a & b) / max(1, len(a | b)) for a, b in itertools.combinations(sets, 2)]

print(by_seed.groupby("Model")[["Accuracy", "F1", "ROC_AUC"]].mean())
print(tests.to_string(index=False))
if jaccard:
    print(f"Jaccard: {np.mean(jaccard):.3f} +/- {np.std(jaccard):.3f}")
