"""Writes notebooks/02_model.ipynb (Task 2b + E1 + effort-aware methods from the literature)."""
import sys
import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("""# 02. 예측 모델 (Task 2b) + 실험 E1 + 논문 방식 비교

데이터 역할 (SWE402_plan.md "평가 설계"):

| 데이터 | 연도 | 용도 |
|---|---|---|
| 학습 | 2003–2012 | 모델 학습 (비교: 2010–2012만) |
| 튜닝 | 2013–2014 | 모델·하이퍼파라미터·순위 방식 고르기 |
| 검증 | 2015–2016 | 확률 보정, 게이트 임계값 정하기 (튜닝에 쓰지 않음) |
| 테스트 | 2017–2019 | **마지막에 한 번만.** `RUN_TEST = False`로 잠가 둔다 |

- 모델 피처: `la ld nf nd ns` (5개). `ent`는 binary 파일 커밋(약 2%)에서 재현되지 않고(`docs/FEATURE_CONTRACT.md`), 빼도 튜닝 AUC가 같아서 뺐다(4절 민감도 표에 6개 피처 결과도 남긴다).
- `fix`, `project`는 누수 성격이라 쓰지 않는다(01 노트북 7–8절).
- `EXCLUDED_PROJECTS`에 지정된 프로젝트는 라벨 구조 이상으로 학습·튜닝·검증·테스트 모든 분할에서 제외한다(01 노트북 7절; 4절 민감도 표에 포함 시 결과도 남긴다)."""),
    code("""import hashlib, json, platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             matthews_corrcoef, roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42
RUN_TEST = False                                  # 테스트 구간은 설계를 고정한 뒤 한 번만 연다
FEATURES_ALL = ["la", "ld", "nf", "nd", "ns", "ent"]
FEATURES = ["la", "ld", "nf", "nd", "ns"]          # 모델 피처 (ent 제외)
TEST_START = 2017
DATA = "../data/apachejit_total.csv"

df = pd.read_csv(DATA)
assert df["buggy"].dtype == bool
df["y"] = df["buggy"].astype(int)
df["effort"] = df["la"] + df["ld"]                 # 논문들과 같은 churn (LA+LD)
df["lines_per_file"] = df["effort"] / df["nf"]      # 파생 피처 (4절에서 효과 확인)
df["add_ratio"] = df["la"] / df["effort"].clip(lower=1)
assert (df["effort"] > 0).all()                     # churn = 0인 커밋 없음 (1/effort 순위가 공짜로 앞서는 문제 없음)

EXCLUDED_PROJECTS = ["apache/hadoop", "apache/hadoop-hdfs", "apache/hadoop-mapreduce"]  # 라벨 구조 이상 프로젝트 제외 (01 노트북 7절)
dev_all = df[df["year"] < TEST_START].copy()        # 4절 민감도 분석(구 설정 비교) 전용
assert set(EXCLUDED_PROJECTS).issubset(set(dev_all["project"].unique()))
assert (dev_all["project"] == "apache/hadoop").any() and dev_all.loc[dev_all["project"] == "apache/hadoop", "y"].sum() == 0
df = df[~df["project"].isin(EXCLUDED_PROJECTS)].copy()

dev = df[df["year"] < TEST_START].copy()
test = df[df["year"] >= TEST_START].copy()        # 라벨을 보지 않는다
print(f"Excluded projects ({len(EXCLUDED_PROJECTS)}): removed {len(dev_all) - len(dev):,} dev rows ({len(dev_all):,} -> {len(dev):,})")

def years(a, b, frame=dev):
    return frame[frame["year"].between(a, b)]

train_full, train_2010 = years(2003, 2012), years(2010, 2012)
tune, val = years(2013, 2014), years(2015, 2016)
pd.DataFrame({
    "rows": [len(train_full), len(train_2010), len(tune), len(val), len(test)],
    "buggy_rate": [train_full.y.mean(), train_2010.y.mean(), tune.y.mean(), val.y.mean(), np.nan],
}, index=["train 2003-12", "train 2010-12", "tune 2013-14", "val 2015-16", "test 2017-19"]).round(3)"""),
    md("""## 1. 평가 지표
- 순위 지표(임계값 불필요): **AUC**, **PR-AUC**(불균형에 민감).
- 확률 품질: **Brier**(낮을수록 좋음).
- 임계값 0.5 기준: F1, MCC (JIT 논문 관행).
- **노력 대비 지표** (effort = `la + ld`, Kamei 2013 · Yang 2016 · Huang 2019의 정의):
  - **Recall@20%E**: 순위대로 검토해 누적 변경 줄 수가 전체의 20%에 처음 닿을 때까지 찾은 버그 커밋 비율 (그 커밋 포함).
  - **Precision@20%E**: 그때까지 검토한 커밋 중 버그 비율.
  - **PCI@20%E**: 그때까지 검토한 커밋 수 / 전체 커밋 수. 높으면 작은 커밋을 엄청 많이 열어 봐야 한다는 뜻.
  - **IFA**: 첫 버그 커밋을 찾기 전까지 본 깨끗한 커밋 수.
  - **Popt**: 최적 순서 대비 면적 비율(정규화형, Yang 2016). 무작위 ≈ 0.5.
- 순위가 같으면 **불리한 쪽으로** 정렬한다(실제로 깨끗한 커밋 먼저, 그다음 큰 커밋 먼저; Yang 2016의 worst-case 규칙). 이산값 순위(예: `nf`)가 운으로 좋아 보이는 것을 막는다."""),
    code("""def rank_order(y, score, effort):
    \"\"\"점수 내림차순. 동점이면 실제 밀도 오름차순, 그다음 큰 커밋 먼저 (worst case).\"\"\"
    y, e, s = np.asarray(y), np.asarray(effort, float), np.asarray(score, float)
    return np.lexsort((-e, y / (e + 1), -s))

def effort_metrics(y, effort, order, inspect_limit=None, frac=0.2):
    \"\"\"order: 검토 순서(인덱스). inspect_limit: CBS처럼 목록 앞 inspect_limit개만 검토하고 나머지는 순위를 정하지 않을 때.
    그때 IFA는 후보 안에서만 세고(후보에 버그가 없으면 NaN), Popt는 전체 순위가 없으므로 NaN.\"\"\"
    y, e = np.asarray(y)[order], np.asarray(effort, float)[order]
    cum = np.cumsum(e) / e.sum()
    k = int(np.argmax(cum >= frac)) + 1             # 20%에 처음 닿는 커밋까지 포함
    seen = y if inspect_limit is None else y[:inspect_limit]
    if inspect_limit is not None:
        k = min(k, inspect_limit)
    found = y[:k].sum()
    first_hit = int(np.argmax(seen == 1)) if seen.any() else (len(y) if inspect_limit is None else np.nan)
    popt = _popt_from_order(y, e) if inspect_limit is None else np.nan
    return {"R@20%E": found / max(y.sum(), 1), "P@20%E": found / max(k, 1),
            "PCI@20%E": k / len(y), "IFA": first_hit, "Popt": popt}

def _area(y, e):
    x = np.concatenate([[0], np.cumsum(e) / e.sum()])
    d = np.concatenate([[0], np.cumsum(y) / max(y.sum(), 1)])
    return np.trapezoid(d, x)

def _popt_from_order(y_sorted, e_sorted):
    o_opt = np.lexsort((e_sorted, -y_sorted))         # 버그 먼저, 그 안에서 작은 커밋 먼저 (밀도 내림차순)
    o_w = np.lexsort((-e_sorted, y_sorted))           # 깨끗한 커밋 먼저, 버그는 큰 커밋 먼저
    a_m, a_opt, a_w = _area(y_sorted, e_sorted), _area(y_sorted[o_opt], e_sorted[o_opt]), _area(y_sorted[o_w], e_sorted[o_w])
    return 1 - (a_opt - a_m) / (a_opt - a_w)

def evaluate(y, p, effort):
    pred = (np.asarray(p) >= 0.5).astype(int)
    em = effort_metrics(y, effort, rank_order(y, p, effort))
    return {"AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p), "F1@0.5": f1_score(y, pred), "MCC@0.5": matthews_corrcoef(y, pred),
            "R@20%E": em["R@20%E"], "Popt": em["Popt"], "mean_p": float(np.mean(p)), "base_rate": float(np.mean(y))}

# 자기 점검: 완벽한 순서면 Popt = 1, 정반대면 0, 첫 커밋이 버그면 IFA = 0
_y = np.array([1, 0, 1, 0, 0]); _e = np.array([5, 1, 2, 8, 3])
assert abs(effort_metrics(_y, _e, rank_order(_y, _y + 1e-3 / _e, _e))["Popt"] - 1) < 1e-9
assert abs(effort_metrics(_y, _e, rank_order(_y, -(_y - 1e-3 * _e), _e))["Popt"]) < 1e-9
assert effort_metrics(_y, _e, np.array([2, 0, 1, 3, 4]))["IFA"] == 0"""),
    md("""## 2. 모델 정의
- 전처리: `log1p` → `StandardScaler` (01 노트북 13절). Pipeline 안에서 학습 구간에만 fit된다.
- **기준선**: `la` 하나 + 로지스틱 회귀 (LApredict, ISSTA 2021).
- **LR**: 5개 피처 로지스틱 회귀, `class_weight="balanced"`.
- **RF**: 랜덤 포레스트, `class_weight="balanced_subsample"`."""),
    code("""log_scale = lambda: [("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("scale", StandardScaler())]

def make_lr(C=1.0, class_weight="balanced"):
    return Pipeline(log_scale() + [("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=2000))])

def make_rf(max_depth=None, min_samples_leaf=1, max_features="sqrt", class_weight="balanced_subsample"):
    return Pipeline(log_scale() + [("clf", RandomForestClassifier(
        n_estimators=300, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        max_features=max_features, class_weight=class_weight, n_jobs=-1, random_state=SEED))])

def fit_eval(model, tr, te, feats=FEATURES):
    m = clone(model).fit(tr[feats], tr["y"])
    p = m.predict_proba(te[feats])[:, 1]
    return m, evaluate(te["y"], p, te["effort"]), p"""),
    md("""## 3. 시간순 튜닝 (학습 → 튜닝 구간에서 평가)
학습 시작 연도 두 가지(2003, 2010)를 시험한다(2003–2009 라벨 과소 가능성, 01 노트북 6절). 1차 기준은 튜닝 구간 **AUC**, 차이가 신뢰구간 안이면 더 단순한 모델을 고른다(5절)."""),
    code("""grid, preds = [], {}
for start, tr in [("2003", train_full), ("2010", train_2010)]:
    _, r, p = fit_eval(make_lr(), tr, tune, ["la"]); grid.append({"start": start, "model": "baseline_la_LR", "params": "-", **r}); preds[(start, "baseline")] = p
    for C in [0.01, 0.1, 1, 10]:
        _, r, p = fit_eval(make_lr(C=C), tr, tune); grid.append({"start": start, "model": "LR", "params": f"C={C}", **r}); preds[(start, f"LR C={C}")] = p
    for depth in [None, 12, 20]:
        for leaf in [1, 5, 20]:
            _, r, p = fit_eval(make_rf(max_depth=depth, min_samples_leaf=leaf), tr, tune)
            grid.append({"start": start, "model": "RF", "params": f"depth={depth},leaf={leaf}", **r}); preds[(start, f"RF depth={depth},leaf={leaf}")] = p
grid = pd.DataFrame(grid)
grid.loc[grid.groupby(["start", "model"])["AUC"].idxmax()].sort_values("AUC", ascending=False).round(3)"""),
    md("""## 4. 민감도 분석 (튜닝 구간)
- `ent` 포함(6개 피처), 파생 피처(`lines_per_file`, `add_ratio`) 추가.
- `EXCLUDED_PROJECTS` 포함(구 설정): 라벨 구조 이상 프로젝트(01 노트북 7절)를 제외하기 전 `dev_all`과 비교."""),
    code("""lr_best_row = grid[grid.model == "LR"].sort_values("AUC", ascending=False).iloc[0]
lr_start, lr_params = int(lr_best_row["start"]), lr_best_row["params"]
lr_C = float(lr_params.split("=")[1])
tr_lr = years(lr_start, 2012)
rows = []
for name, feats, tr_, te_ in [("LR, 5 features", FEATURES, tr_lr, tune),
                              ("LR, + ent (6)", FEATURES_ALL, tr_lr, tune),
                              ("LR, + derived", FEATURES + ["lines_per_file", "add_ratio"], tr_lr, tune),
                              ("LR, incl. excluded projects (old setup)", FEATURES, years(lr_start, 2012, dev_all), years(2013, 2014, dev_all))]:
    _, r, _ = fit_eval(make_lr(C=lr_C), tr_, te_, feats); rows.append({"variant": name, **r})
pd.DataFrame(rows).set_index("variant")[["AUC", "PR_AUC", "Brier", "F1@0.5", "MCC@0.5"]].round(3)"""),
    md("""## 5. 모델 선택: 차이가 진짜인가 (짝지은 bootstrap, 튜닝 구간 1,000회)
같은 튜닝 커밋을 다시 뽑아 두 모델의 AUC 차이와 95% 신뢰구간을 구한다. 구간이 0을 포함하면 "구분되지 않음"이다.
- 이 구간이 담는 것: 학습된 두 모델을 **고정**한 채 튜닝 커밋만 다시 뽑았을 때의 흔들림.
- 담지 않는 것: 모델을 고르는 과정 자체의 불확실성, 같은 프로젝트·같은 시기 커밋끼리의 의존성. 그래서 구간은 실제보다 좁을 수 있다."""),
    code("""rng = np.random.default_rng(SEED)
y_t = tune["y"].values
boot_idx = [rng.integers(0, len(y_t), len(y_t)) for _ in range(1000)]

def paired(a, b):
    d = [roc_auc_score(y_t[i], a[i]) - roc_auc_score(y_t[i], b[i]) for i in boot_idx]
    return round(float(np.mean(d)), 4), round(float(np.quantile(d, .025)), 4), round(float(np.quantile(d, .975)), 4)

rf_best_row = grid[grid.model == "RF"].sort_values("AUC", ascending=False).iloc[0]
lr_key = (str(lr_start), f"LR {lr_params}")
rf_key = (rf_best_row["start"], f"RF {rf_best_row['params']}")
cmp = {
    f"LR {lr_key} vs RF {rf_key}": paired(preds[lr_key], preds[rf_key]),
    "LR 5 features vs la-only baseline": paired(preds[lr_key], preds[(str(lr_start), "baseline")]),
    "LR start 2010 vs start 2003 (same C)": paired(preds[("2010", f"LR {lr_params}")], preds[("2003", f"LR {lr_params}")]),
}
pd.DataFrame(cmp, index=["mean_diff", "ci_low", "ci_high"]).T"""),
    code("""lr_vs_rf_ci = cmp[f"LR {lr_key} vs RF {rf_key}"]
chosen = "LR" if lr_vs_rf_ci[1] <= 0 <= lr_vs_rf_ci[2] or lr_vs_rf_ci[0] > 0 else "RF"
best_start = lr_start if chosen == "LR" else int(rf_best_row["start"])
if chosen == "LR":
    best_model = make_lr(C=lr_C)
    print(f"LR과 RF가 구분되지 않거나 LR이 낫다 → 단순하고 설명 가능한 LR({lr_params}, 학습 시작 {best_start})을 고른다.")
else:
    kv = dict(p.split("=") for p in rf_best_row["params"].split(","))
    best_model = make_rf(max_depth=None if kv["depth"] == "None" else int(kv["depth"]), min_samples_leaf=int(kv["leaf"]))
    print("RF가 신뢰구간 밖으로 낫다 → RF", rf_best_row["params"])"""),
    code("""_, _, p_best = fit_eval(best_model, years(best_start, 2012), tune)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for name, p in [("model", p_best), ("la-only", preds[(str(best_start), "baseline")])]:
    fpr, tpr, _ = roc_curve(tune.y, p); axes[0].plot(fpr, tpr, label=f"{name} AUC={roc_auc_score(tune.y, p):.3f}")
    pr, rc, _ = precision_recall_curve(tune.y, p); axes[1].plot(rc, pr, label=f"{name} AP={average_precision_score(tune.y, p):.3f}")
axes[0].plot([0, 1], [0, 1], "k--"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].set_title("ROC (tune 2013-14)")
axes[1].axhline(tune.y.mean(), color="k", linestyle="--"); axes[1].set_xlabel("recall"); axes[1].set_ylabel("precision"); axes[1].set_title("PR (tune 2013-14)")
for a in axes: a.legend()
plt.tight_layout()"""),
    md("""## 6. 실험 E1: 분할 방식과 불균형 처리
- **분할**: 같은 커밋(튜닝 구간 2013–14)만 채점해서 비교한다. 무작위 5-fold는 `best_start`–2014 전체를 섞어 나누고, 그중 2013–14 커밋의 예측(out-of-fold)만 모은다. 시간순은 `best_start`–2012로 학습해 2013–14를 맞힌다. 무작위 쪽은 미래 커밋으로도 학습하므로 낙관적일 것으로 예상된다(Tan et al. 2015).
- 무작위 5-fold는 fold마다 학습 커밋이 시간순보다 많다(`best_start`–2014의 80%). 그래서 **학습량을 시간순과 같게 줄인 무작위** 줄도 함께 둔다. 두 무작위 줄의 차이는 학습량 효과, 학습량을 맞춘 무작위와 시간순의 차이는 미래 커밋을 섞은 효과로 읽는다.
- 이 차이는 **이 데이터·이 두 평가 절차에서 관측한 차이**다. 일반적인 효과 크기로 쓰지 않는다.
- **불균형 처리**: `class_weight` 없음 / `balanced` / 50:50 언더샘플링. 확률이 얼마나 부풀려지는지 본다(보정 전)."""),
    code("""pool = years(best_start, 2014)
n_time = len(years(best_start, 2012))              # 시간순 학습 커밋 수
in_tune = pool["year"].between(2013, 2014).values
y_tt = pool.loc[in_tune, "y"].values
_, r_time, p_time = fit_eval(best_model, years(best_start, 2012), tune)

def random_oof(match_size):
    rng_s = np.random.default_rng(SEED)
    oof, sizes = np.zeros(len(pool)), []
    for tr_i, te_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(pool, pool["y"]):
        if match_size:
            tr_i = rng_s.choice(tr_i, size=min(n_time, len(tr_i)), replace=False)
        sizes.append(len(tr_i))
        m = clone(best_model).fit(pool.iloc[tr_i][FEATURES], pool.iloc[tr_i]["y"])
        oof[te_i] = m.predict_proba(pool.iloc[te_i][FEATURES])[:, 1]
    return oof[in_tune], int(np.mean(sizes))

e1_rows = {}
for label, match in [("random 5-fold, full train", False), ("random 5-fold, train size = time-ordered", True)]:
    p_r, n_r = random_oof(match)
    d = [roc_auc_score(y_tt[i], p_r[i]) - roc_auc_score(y_tt[i], p_time[i]) for i in boot_idx]
    print(f"{label}: 학습 커밋 {n_r:,} / 시간순 {n_time:,} → 무작위 - 시간순 AUC {np.mean(d):+.4f} (95% CI {np.quantile(d, .025):+.4f} ~ {np.quantile(d, .975):+.4f})")
    e1_rows[label] = evaluate(y_tt, p_r, pool.loc[in_tune, "effort"].values)
e1_rows["time-ordered"] = r_time
pd.DataFrame(e1_rows).T[["AUC", "PR_AUC", "F1@0.5", "MCC@0.5"]].round(3)"""),
    code("""def undersample(frame, seed=SEED):
    pos, neg = frame[frame.y == 1], frame[frame.y == 0]
    return pd.concat([pos, neg.sample(len(pos), random_state=seed)])

def with_cw(model, cw):
    m = clone(model); m.set_params(clf__class_weight=cw); return m

tr = years(best_start, 2012)
e1_imb = []
for name, model, frame in [("class_weight=None", with_cw(best_model, None), tr),
                           ("class_weight=balanced", best_model, tr),
                           ("undersample 50:50", with_cw(best_model, None), undersample(tr))]:
    p = clone(model).fit(frame[FEATURES], frame["y"]).predict_proba(tune[FEATURES])[:, 1]
    e1_imb.append({"setting": name, "AUC": roc_auc_score(tune.y, p), "Brier": brier_score_loss(tune.y, p),
                   "mean_p": p.mean(), "actual_rate": tune.y.mean(), "share_p>=0.5": (p >= 0.5).mean()})
pd.DataFrame(e1_imb).set_index("setting").round(3)"""),
    md("""## 7. 논문 방식 비교: 적은 검토량으로 버그를 많이 찾기 (튜닝 구간)
확률이 높은 순서로 보면 큰 커밋이 먼저 와서 줄 수 예산을 빨리 써 버린다. 논문들은 순위 방식 자체를 바꿔서 이 문제를 다뤘다. 여기서는 **각 논문의 순위 원리를 ApacheJIT 조건에 적용**해 같은 학습(`best_start`–2012) → 튜닝(2013–14) 조건에서 비교한다. 원문 그대로의 재현이 아니다. ApacheJIT에는 피처가 6개뿐이라 원문의 14개 지표(Kamei 2013) 대신 **축소 피처**를 쓴다.

| 방법 | 출처 | 순위 기준 |
|---|---|---|
| 무작위 | – | 무작위 (50회 평균) |
| SBS / ManualUp | Huang 2019, Yang 2016 | 작은 커밋부터: `1/(effort+1)` |
| 단일 지표 비지도 (`nf`, `nd`, `ns`, `ent`) | Yang 2016 방식 | 지표 하나로 `1/(M+1)`. 원문에서 강했던 LT(변경 전 파일 크기)는 ApacheJIT에 없어서 위 4개만 시험 |
| OneWay | Fu & Menzies 2017 방식 | 학습 데이터에서 위 4개 지표 중 (Popt, R@20, P@20, F1) 단순평균이 가장 좋은 것 하나. 원문의 후보군·선택 기준과 같은지는 확인 안 함 |
| EALR (축소 피처) | Kamei 2013 | 언더샘플링 → `nf, ns, ent`만 사용(`la, ld`는 effort의 구성요소, `nd`는 공선성으로 제외) → `log1p` → **선형회귀로 밀도 y/effort 예측** → 예측 밀도 순 |
| CBS (축소 피처) | Huang 2017 | 위와 같은 피처의 LR로 p ≥ 0.5만 남기고 작은 커밋부터. 나머지는 검토 안 함 → **Popt는 계산하지 않음(NaN)**, IFA는 후보 안에서만 |
| CBS+ (축소 피처) | Huang 2019 | p ≥ 0.5 묶음 먼저, 나머지는 뒤에. 각 묶음 안에서 `p/effort` 순 |
| EA-Z | Guo et al. 2024 순위식 | `(p(1−ζ)+ζ)/effort`, ζ = 0.05. p는 **우리 LR의 보정 전 점수** (원문 모델이 아님) |

동점 규칙: 모든 방법에서 점수가 같으면 **깨끗한 커밋을 먼저** 둔다(최악 조건, Yang 2016의 관례). 그래서 표의 수치는 실제 운영보다 보수적이다. 특히 `1/ns`처럼 값의 종류가 적은 지표는 동점이 많아서 IFA가 크게 나온다(운영 예상치로 읽지 않는다).
| 우리 모델: 확률 순 | – | p (게이트가 쓰는 순서) |
| 우리 모델: p/effort | JITLine식 | p / effort |
| EALTR / EALTR\* | Yu et al. 2024 | DE로 학습 Recall@20%E를 직접 최대화한 선형 점수 (7b) |"""),
    code("""tr_e, te_e = years(best_start, 2012), tune
y_e, eff_e = te_e["y"].values, te_e["effort"].values

def unsup(frame, metric):
    return 1 / (frame[metric].values + 1)

def kamei_X(frame):                               # Kamei/Huang: la, ld(=effort 구성), nd(공선성) 제외, log 변환
    return np.log1p(frame[["nf", "ns", "ent"]].values)

methods = {}
rng_r = np.random.default_rng(SEED)
rand = [effort_metrics(y_e, eff_e, rank_order(y_e, rng_r.random(len(y_e)), eff_e)) for _ in range(50)]
methods["random (mean of 50)"] = pd.DataFrame(rand).mean().to_dict()
methods["SBS / ManualUp: 1/effort"] = effort_metrics(y_e, eff_e, rank_order(y_e, unsup(te_e, "effort"), eff_e))
for mtr in ["nf", "nd", "ns", "ent"]:
    methods[f"unsupervised 1/{mtr}"] = effort_metrics(y_e, eff_e, rank_order(y_e, unsup(te_e, mtr), eff_e))

# OneWay: 학습 데이터에서 지표 하나를 고른다
def oneway_score(frame, mtr):
    em = effort_metrics(frame["y"].values, frame["effort"].values, rank_order(frame["y"].values, unsup(frame, mtr), frame["effort"].values))
    f1 = 2 * em["P@20%E"] * em["R@20%E"] / max(em["P@20%E"] + em["R@20%E"], 1e-9)
    return np.mean([em["Popt"], em["R@20%E"], em["P@20%E"], f1])
ow_pick = max(["nf", "nd", "ns", "ent"], key=lambda m_: oneway_score(tr_e, m_))
methods[f"OneWay (picked {ow_pick} on train)"] = effort_metrics(y_e, eff_e, rank_order(y_e, unsup(te_e, ow_pick), eff_e))

# EALR
us = undersample(tr_e)
ealr = LinearRegression().fit(kamei_X(us), us["y"].values / us["effort"].values)
methods["EALR (reduced: nf, ns, ent)"] = effort_metrics(y_e, eff_e, rank_order(y_e, ealr.predict(kamei_X(te_e)), eff_e))

# CBS / CBS+ (Kamei식 로지스틱 회귀, 언더샘플링)
kam_lr = LogisticRegression(max_iter=2000).fit(kamei_X(us), us["y"].values)
p_k = kam_lr.predict_proba(kamei_X(te_e))[:, 1]
D = p_k >= 0.5
# 후보(p >= 0.5) 안에서 작은 커밋부터. 동점은 다른 방법과 같은 규칙(rank_order: 버그를 뒤로 = 최악 조건).
# 후보 밖은 검토하지 않으므로 순서를 정하지 않는다 → Popt는 NaN, IFA는 후보 안에서만.
cbs_order = np.concatenate([np.where(D)[0][rank_order(y_e[D], 1 / (eff_e[D] + 1), eff_e[D])], np.where(~D)[0]])
methods["CBS (theta=0.5)"] = effort_metrics(y_e, eff_e, cbs_order, inspect_limit=int(D.sum()))
dens_k = p_k / eff_e
def cbs_plus_order(theta, p=p_k, dens=dens_k):
    Dm = p >= theta
    a = np.where(Dm)[0][rank_order(y_e[Dm], dens[Dm], eff_e[Dm])]
    b = np.where(~Dm)[0][rank_order(y_e[~Dm], dens[~Dm], eff_e[~Dm])]
    return np.concatenate([a, b])
methods["CBS+ (theta=0.5)"] = effort_metrics(y_e, eff_e, cbs_plus_order(0.5))

# 우리 모델
_, _, p_ours = fit_eval(best_model, tr_e, te_e)
methods["EA-Z (our p, zeta=0.05)"] = effort_metrics(y_e, eff_e, rank_order(y_e, (p_ours * 0.95 + 0.05) / eff_e, eff_e))
methods["ours: probability"] = effort_metrics(y_e, eff_e, rank_order(y_e, p_ours, eff_e))
methods["ours: p/effort"] = effort_metrics(y_e, eff_e, rank_order(y_e, p_ours / eff_e, eff_e))
effort_tbl = pd.DataFrame(methods).T[["R@20%E", "P@20%E", "PCI@20%E", "IFA", "Popt"]]
effort_tbl.round(3)"""),
    code("""# CBS+의 임계값 θ를 바꾸면 검토할 커밋 수(PCI)와 찾는 버그(Recall)가 어떻게 바뀌나
sweep = []
for th in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7]:
    sweep.append({"theta": th, **effort_metrics(y_e, eff_e, cbs_plus_order(th))})
sweep = pd.DataFrame(sweep).set_index("theta")[["R@20%E", "P@20%E", "PCI@20%E", "IFA", "Popt"]]
sweep.round(3)"""),
    md("""### 7b. 최근 방법 (2022–2026)
- **EALTR / EALTR\*** (Yu et al., IST 2024): 피처의 선형 점수 `w·x`의 계수를 **differential evolution**으로 찾아서, 학습 데이터의 Recall@20%E를 **직접 최대화**한다(원문: 해 100개 × 100세대). EALTR\*는 학습 데이터에서 첫 커밋이 깨끗하거나 Precision@20%E < 0.1이면, 테스트 순위 상위 q = 40개 중 변경량이 작은 커밋(깨끗한 학습 커밋 변경량의 하위 p = 1/8 지점 미만)을 맨 뒤로 보내 IFA를 줄인다. 원문은 composite DE를 썼고, 여기서는 scipy의 DE(best1bin)를 쓴다.
- **Bludau & Pretschner 2024의 평가 방식**: "상위 20% LOC만 본다" 대신, **버그 커밋의 95%(또는 80%)를 계속 검토하도록** 임계값을 정하고, 그때 **건너뛸 수 있는 깨끗한 커밋 비율**과 **아낄 수 있는 깨끗한 변경 줄 비율**을 본다. 임계값은 학습 데이터에서 정하고 튜닝 구간에 적용한다. RiskGate의 하위 구간(자동 저장)이 바로 "건너뛰는 커밋"이므로, 게이트 하한을 평가하는 방식과 같다."""),
    code("""from scipy.optimize import differential_evolution

Xtr_l = np.log1p(tr_e[FEATURES].values); Xte_l = np.log1p(te_e[FEATURES].values)
mu, sd = Xtr_l.mean(0), Xtr_l.std(0)
Xtr_s, Xte_s = (Xtr_l - mu) / sd, (Xte_l - mu) / sd
y_tr, eff_tr = tr_e["y"].values, tr_e["effort"].values

def neg_recall20(w):
    s = Xtr_s @ w
    return -effort_metrics(y_tr, eff_tr, rank_order(y_tr, s, eff_tr))["R@20%E"]

de = differential_evolution(neg_recall20, bounds=[(-1, 1)] * len(FEATURES), popsize=20, maxiter=100,
                            seed=SEED, polish=False, tol=0)
w_ealtr = de.x
print("EALTR 계수:", dict(zip(FEATURES, w_ealtr.round(3))), "/ 학습 Recall@20%E:", round(-de.fun, 3))

s_te = Xte_s @ w_ealtr
order_ealtr = rank_order(y_e, s_te, eff_e)
methods["EALTR (Yu 2024, DE on train R@20%E)"] = effort_metrics(y_e, eff_e, order_ealtr)

# EALTR*: 학습 데이터에서 IFA 위험이 있으면 상위 q개 중 작은 커밋을 뒤로
tr_order = rank_order(y_tr, Xtr_s @ w_ealtr, eff_tr)
tr_em = effort_metrics(y_tr, eff_tr, tr_order)
need_rerank = (y_tr[tr_order[0]] == 0) or (tr_em["P@20%E"] < 0.1)
order_star = order_ealtr.copy()
if need_rerank:
    thr = np.sort(eff_tr[y_tr == 0])[int(len(eff_tr[y_tr == 0]) * (1 / 8))]
    top, rest = order_ealtr[:40], order_ealtr[40:]
    small = top[eff_e[top] < thr]
    order_star = np.concatenate([top[eff_e[top] >= thr], rest, small])
print("EALTR* 재정렬 조건 충족:", bool(need_rerank))
methods["EALTR* (with re-ranking)"] = effort_metrics(y_e, eff_e, order_star)
effort_tbl = pd.DataFrame(methods).T[["R@20%E", "P@20%E", "PCI@20%E", "IFA", "Popt"]]
effort_tbl.round(3)"""),
    code("""# Bludau 2024 방식: 버그 커밋의 X%를 계속 검토할 때 건너뛸 수 있는 깨끗한 커밋과 아끼는 변경 줄
def skip_eval(score_tr, score_te, recall_target):
    thr = np.quantile(score_tr[y_tr == 1], 1 - recall_target)        # 학습 데이터에서 임계값 결정
    review = score_te >= thr
    clean = y_e == 0
    return {"recall_target": recall_target,
            "bug_recall_on_tune": y_e[review].sum() / y_e.sum(),
            "clean_commits_skipped": (~review & clean).sum() / clean.sum(),
            "clean_effort_saved": eff_e[~review & clean].sum() / eff_e[clean].sum(),
            "commits_reviewed": review.mean()}

m_tr = clone(best_model).fit(tr_e[FEATURES], tr_e["y"])
p_tr_ours = m_tr.predict_proba(tr_e[FEATURES])[:, 1]
rows_b = []
for name, s_tr_, s_te_ in [("ours: probability", p_tr_ours, p_ours),
                           ("size only: effort (bigger = review)", eff_tr.astype(float), eff_e.astype(float))]:
    for rt in [0.95, 0.80]:
        rows_b.append({"method": name, **skip_eval(s_tr_, s_te_, rt)})
pd.DataFrame(rows_b).set_index(["method", "recall_target"]).round(3)"""),
    md("""**읽는 법**
- 1/effort(작은 커밋부터)만으로도 Recall@20%E가 높게 나온다. 대신 **PCI@20%E가 높다** = 전체 커밋의 대부분을 열어 봐야 한다. 논문들(Huang 2019)도 이 때문에 "Recall만 보면 크기 순서를 이기기 어렵고, 실용성은 PCI·IFA·Precision으로 봐야 한다"고 결론냈다.
- 모델의 기여는 같은 Recall에서 **PCI를 줄이거나 IFA·Precision을 개선하는지**로 봐야 한다. 그런데 이 표의 방법들은 Recall이 서로 달라서(예: CBS+ 기본값은 Recall이 훨씬 낮다) 한 줄씩 비교해서는 "어느 방법이 낫다"고 결론낼 수 없다. 같은 Recall에서의 비교는 CBS+의 θ 표와 7b 마지막 표(Bludau 방식)로 본다.
- 이 절에서 확실히 말할 수 있는 것은 **검토 예산의 단위가 결과를 바꾼다**는 점이다. 변경 줄 수로 예산을 잡으면 작은 커밋을 많이 여는 방법이 유리하고, 커밋 수로 잡으면 반대가 된다.
- 최근 연구(Ni 2022, Yu 2023)에서도 크기 순서(SBS)가 Recall@20%·Popt에서 자주 이긴다. 그래서 최근 연구는 지표 자체를 바꾸자고 한다: Çarka 2022(크기로 정규화한 지표), Lavazza 2025(기존 지표는 'size-aware'에 가깝다), Bludau 2024(버그 95%를 검토하면서 아끼는 양, 7b 마지막 표).
- RiskGate의 게이트는 줄 수가 아니라 **커밋 수** 예산(상위 10%)으로 자른다. 그래서 게이트 성능은 8절의 구간별 표(커밋 수 기준)로 판단하고, 이 절은 "크기 기반 위험 점수는 줄 수 기준으로는 비싸다"는 한계와 대안 순위 방식의 근거로 쓴다."""),
    md("""## 8. 최종 모델: `best_start`–2014로 다시 학습 → 검증 구간에서 보정
- 튜닝이 끝났으므로 학습+튜닝 구간 전체로 다시 학습한다.
- 보정 방법은 **2015년으로 보정 → 2016년에서 평가**해서 고른다. 차이가 작으면 단순한 sigmoid를 쓴다. 고른 방법은 검증 구간 전체(2015–16)로 다시 fit한다."""),
    code("""final_raw = clone(best_model).fit(years(best_start, 2014)[FEATURES], years(best_start, 2014)["y"])
v15, v16 = years(2015, 2015), years(2016, 2016)
cal_rows, curves = [], {}
p16_raw = final_raw.predict_proba(v16[FEATURES])[:, 1]
cal_rows.append({"method": "none (raw)", "Brier_2016": brier_score_loss(v16.y, p16_raw), "mean_p": p16_raw.mean(), "actual": v16.y.mean()})
curves["raw"] = calibration_curve(v16.y, p16_raw, n_bins=10, strategy="quantile")
for method in ["sigmoid", "isotonic"]:
    cal = CalibratedClassifierCV(FrozenEstimator(final_raw), method=method).fit(v15[FEATURES], v15["y"])
    p = cal.predict_proba(v16[FEATURES])[:, 1]
    cal_rows.append({"method": method, "Brier_2016": brier_score_loss(v16.y, p), "mean_p": p.mean(), "actual": v16.y.mean()})
    curves[method] = calibration_curve(v16.y, p, n_bins=10, strategy="quantile")
cal_tbl = pd.DataFrame(cal_rows).set_index("method")
print("2015→2016 연도 이동: la 중앙값", int(v15.la.median()), "→", int(v16.la.median()), "/ 버그 비율", round(v15.y.mean(), 3), "→", round(v16.y.mean(), 3))
cal_tbl.round(4)"""),
    code("""fig, ax = plt.subplots(figsize=(5, 5))
for name, (frac_pos, mean_pred) in curves.items():
    ax.plot(mean_pred, frac_pos, marker="o", label=name)
ax.plot([0, 1], [0, 1], "k--", label="perfect")
ax.set_xlabel("predicted probability"); ax.set_ylabel("actual bug-inducing rate")
ax.set_title("Reliability on 2016 (calibrated on 2015)")
ax.legend(); plt.tight_layout()"""),
    code("""b_sig, b_iso = cal_tbl.loc["sigmoid", "Brier_2016"], cal_tbl.loc["isotonic", "Brier_2016"]
cal_method = "isotonic" if b_iso < b_sig - 0.002 else "sigmoid"     # 차이가 작으면 단순한 sigmoid
final_cal = CalibratedClassifierCV(FrozenEstimator(final_raw), method=cal_method).fit(val[FEATURES], val["y"])
print("선택한 보정 방법:", cal_method)"""),
    md("""## 9. 게이트 임계값 (검증 구간 2015–16에서 정해 고정)
앱에서는 커밋이 하나씩 들어오므로 순위가 아니라 **점수 값**으로 자른다. 임계값은 원점수(보정 전)로 정하고, 화면 표시용 보정 확률 값도 함께 저장한다.
- **상한** = 리뷰어 용량: 검증 구간 커밋의 상위 10% 지점 (결정 로그 D12; Meta 연구는 5%).
- **하한** = 자동 저장 구간에서 놓치는 버그를 20% 이하로: 검증 구간 버그 커밋의 80%가 이 점수 이상.
- 주의: "80%"는 **사람 또는 LLM 판정기가 볼 수 있는 범위**다. 실제로 사람이 보는 버그는 상위 구간 + LLM이 추가한 만큼(전체 커밋의 +5% 예산)뿐이다. 아래 표에 함께 적는다."""),
    code("""def zones(s, up, lo):
    return np.where(s >= up, "high", np.where(s >= lo, "gray", "low"))

def zone_table(y, s, eff, up, lo):
    z = zones(s, up, lo)
    t = pd.DataFrame({"zone": z, "y": y, "effort": eff}).groupby("zone").agg(
        commits=("y", "size"), buggy_rate=("y", "mean"), bugs=("y", "sum"), effort=("effort", "sum"))
    t["share"] = t["commits"] / t["commits"].sum()
    t["share_of_bugs"] = t["bugs"] / t["bugs"].sum()
    t["share_of_effort"] = t["effort"] / t["effort"].sum()
    return t.loc[[c for c in ["high", "gray", "low"] if c in t.index], ["share", "buggy_rate", "share_of_bugs", "share_of_effort"]]

s_val = final_raw.predict_proba(val[FEATURES])[:, 1]
yv, ev = val["y"].values, val["effort"].values
TOP_SHARE, RECALL_TARGET, LLM_BUDGET = 0.10, 0.80, 0.05
upper = float(np.quantile(s_val, 1 - TOP_SHARE))
lower = float(np.quantile(s_val[yv == 1], 1 - RECALL_TARGET))
print(f"상한(원점수) = {upper:.4f}, 하한(원점수) = {lower:.4f}")
zone_table(yv, s_val, ev, upper, lower).round(3)"""),
    code("""# 사람이 실제로 보는 버그: 상위 구간 + 회색지대에서 LLM이 추가하는 +5%
hi = s_val >= upper
gray_idx = np.where((s_val < upper) & (s_val >= lower))[0]
n_add = int(LLM_BUDGET * len(s_val))
rule_add = gray_idx[np.argsort(-s_val[gray_idx])][:n_add]            # 판정기가 없을 때: 상한 바로 아래 5%
perfect_add = gray_idx[np.argsort(-yv[gray_idx], kind="stable")][:n_add]  # 판정기가 완벽할 때(상한선)
tot = yv.sum()
pd.DataFrame({
    "high only": [hi.mean(), yv[hi].sum() / tot],
    "high + rule fallback (+5%)": [hi.mean() + n_add / len(yv), (yv[hi].sum() + yv[rule_add].sum()) / tot],
    "high + perfect judge (+5%, upper bound)": [hi.mean() + n_add / len(yv), (yv[hi].sum() + yv[perfect_add].sum()) / tot],
}, index=["human_review_share", "bugs_seen_by_human"]).T.round(3)"""),
    code("""# 임계값 안정성: 2015년으로 정한 임계값을 2016년에 적용
s15, s16 = final_raw.predict_proba(v15[FEATURES])[:, 1], final_raw.predict_proba(v16[FEATURES])[:, 1]
up15 = np.quantile(s15, 1 - TOP_SHARE); lo15 = np.quantile(s15[v15.y.values == 1], 1 - RECALL_TARGET)
z16 = zones(s16, up15, lo15)
print("2015 임계값을 2016에 적용한 구간 비율:", {k: round(float((z16 == k).mean()), 3) for k in ["high", "gray", "low"]})

# 하한 민감도: 회색지대 크기와 자동 저장 구간에서 놓치는 버그
sens = []
for rt in [0.6, 0.7, 0.8]:
    lo_ = np.quantile(s_val[yv == 1], 1 - rt)
    z_ = zones(s_val, upper, lo_)
    sens.append({"recall_target": rt, "gray_share": (z_ == "gray").mean(), "low_share": (z_ == "low").mean(),
                 "bugs_in_low": yv[z_ == "low"].sum() / tot})
pd.DataFrame(sens).set_index("recall_target").round(3)"""),
    md("""## 9b. Conformal 예측으로 게이트 구간 다시 정하기 (비교 실험)

- **예측집합(prediction set)**: split conformal prediction(CP)은 원점수 `s`로 라벨 하나만 단정하는 대신, 2015년 보정셋(calibration set)의 비적합도(nonconformity) 분포를 기준으로 정답 후보들의 집합(`{0}`, `{1}`, `{0, 1}`, `{}`)을 출력한다(기존 모델과 임계값은 바꾸지 않는 비교 실험).
- **유의수준 `eps`**: 허용하는 오분류(미포함) 비율로, `eps`가 작을수록 보수적으로 큰 집합을 만들고 클수록 단일 예측 비율이 늘어난다.
- **유한표본 커버리지 보장**: 아래 전제가 맞으면, 실제 정답 `y`가 예측집합에 들어갈 확률이 **평균적으로** `1 - eps` 이상이다(Marginal CP는 전체 커밋 기준, Mondrian CP는 `y=1`과 `y=0` 클래스별 기준). 보장 대상은 집합의 정답 포함률이다. 단일 라벨 예측 하나하나가 맞다는 보장은 아니다.
- **전제 조건과 한계**: 이 보장은 보정셋(2015)과 새 커밋(2016)이 교환 가능(exchangeable)할 때 성립하므로, 연도 변화로 분포가 이동(distribution shift)하면 실제 커버리지가 목표 `1 - eps`와 달라질 수 있다.
- **3개 게이트 구간 매핑**: `{1}`은 `high`(사람 리뷰 필수), `{0}`은 `low`(자동 통과), `{0, 1}`은 불확실하므로 `gray`(LLM judge 검토)로 연결한다.
- **공집합 `{}` 처리**: 어느 라벨 기준도 충족하지 못하는 `{}`가 발생하면 안전하게 `gray`로 보내되, 표에서는 `{0, 1}`과 구분해 별도로 집계한다.
- **필터링 정의(이 노트북)**: 점수 0.5 기준으로 틀린 예측(FN, FP) 중 예측집합이 단일 라벨이 아닌 비율. 논문 원문의 정의와 같은지는 PDF로 확인해야 한다. RiskGate 게이트는 0.5를 쓰지 않으므로 이 값은 논문과 비교하기 위한 참고용이다.
- 출처: An Empirical Study on Just-in-time Conformal Defect Prediction (MSR 2024). 원문은 DeepJIT/CC2Vec와 Qt/OpenStack에 적용했고, 여기서는 같은 원리를 우리 LR 점수에 적용한다."""),
    code("""# 2015 보정셋, 2016 평가셋 준비
y15, y16 = v15["y"].to_numpy(), v16["y"].to_numpy()
EPS_LIST = [0.05, 0.10, 0.20]

def cp_quantile(alphas, eps):
    # 유한표본 보정: ceil((n+1)(1-eps))번째 비적합도
    arr = np.sort(alphas)
    k = int(np.ceil((len(arr) + 1) * (1.0 - eps)))
    return np.inf if k > len(arr) else float(arr[k - 1])

def fit_cp(s_cal, y_cal, eps, mode):
    # 비적합도: y=1은 1-s, y=0은 s
    a = np.where(y_cal == 1, 1.0 - s_cal, s_cal)
    if mode == "marginal":
        q = cp_quantile(a, eps)
        return q, q
    return cp_quantile(a[y_cal == 0], eps), cp_quantile(a[y_cal == 1], eps)

def eval_cp(s_ev, y_ev, q0, q1):
    # 예측집합과 게이트 구간별 지표 계산
    in1, in0 = (1.0 - s_ev) <= q1, s_ev <= q0
    is_1, is_0, is_01, is_emp = in1 & ~in0, in0 & ~in1, in1 & in0, ~in1 & ~in0
    single = is_1 | is_0
    cov = np.where(y_ev == 1, in1, in0)
    bugs = y_ev == 1
    pred1 = s_ev >= 0.5
    fn, fp = bugs & ~pred1, ~bugs & pred1
    z = np.where(is_1, "high", np.where(is_0, "low", "gray"))
    return {
        "set_{1}": is_1.mean(), "set_{0}": is_0.mean(),
        "set_{0,1}": is_01.mean(), "set_{}": is_emp.mean(),
        "cov_all": cov.mean(), "cov_y1": cov[bugs].mean(), "cov_y0": cov[~bugs].mean(),
        "single_share": single.mean(),
        "single_acc": cov[single].mean() if single.any() else np.nan,
        "fn_filtered": (~single)[fn].mean() if fn.any() else np.nan,
        "fp_filtered": (~single)[fp].mean() if fp.any() else np.nan,
        "share_high": (z == "high").mean(), "share_gray": (z == "gray").mean(),
        "share_low": (z == "low").mean(),
        "bugs_in_low": (z[bugs] == "low").mean(), "bugs_in_high": (z[bugs] == "high").mean(),
    }

rows = []
for mode in ["marginal", "mondrian"]:
    for eps in EPS_LIST:
        q0, q1 = fit_cp(s15, y15, eps, mode)
        rows.append({"variant": mode, "eps": eps, **eval_cp(s16, y16, q0, q1)})

# 비교용 현재 게이트(2015 임계값) 행 추가. 같은 대응(high = 라벨 0 제외, low = 라벨 1 제외)으로 커버리지도 채운다.
z_cur, bugs16 = zones(s16, up15, lo15), y16 == 1
rows.append({
    "variant": "current gate (2015 thresholds)",
    "cov_y1": (s16[bugs16] >= lo15).mean(), "cov_y0": (s16[~bugs16] < up15).mean(),
    "share_high": (z_cur == "high").mean(), "share_gray": (z_cur == "gray").mean(),
    "share_low": (z_cur == "low").mean(),
    "bugs_in_low": (z_cur[bugs16] == "low").mean(), "bugs_in_high": (z_cur[bugs16] == "high").mean(),
})
cp_df = pd.DataFrame(rows)

# 표본 수와, 현재 게이트가 2015년에서 클래스별로 몇 eps에 해당하는지
print(f"2015: 커밋 {len(y15):,} (버그 {y15.sum():,}, 비율 {y15.mean():.3f}) / 2016: 커밋 {len(y16):,} (버그 {y16.sum():,}, 비율 {y16.mean():.3f})")
print(f"현재 게이트를 CP로 읽으면 (2015 기준): 버그 클래스 eps = {(s15[y15 == 1] < lo15).mean():.3f}, "
      f"깨끗한 클래스 eps = {(s15[y15 == 0] >= up15).mean():.3f}")
cp_df.round(3)"""),
    code("""# Mondrian 임계값과 현재 게이트(2015) 임계값 비교
print(f"현재 게이트 (2015)  | lo15 = {lo15:.4f} (low 경계)     | up15 = {up15:.4f} (high 경계)")
for eps in EPS_LIST:
    q0, q1 = fit_cp(s15, y15, eps, "mondrian")
    t1, t0 = 1.0 - q1, q0
    flag = " (공집합 구간 발생)" if t1 > t0 else ""
    print(f"Mondrian eps={eps:.2f} | 1 포함: s >= {t1:.4f} ({t1 - lo15:+.4f}) | 0 포함: s <= {t0:.4f} ({t0 - up15:+.4f}){flag}")

# 연도 이동 진단: 깨끗한 커밋과 버그 커밋의 점수 분위수, 2015 vs 2016
qs = [0.5, 0.9, 0.95]
for name, m15, m16 in [("clean (y=0)", y15 == 0, y16 == 0), ("bug (y=1)", y15 == 1, y16 == 1)]:
    print(f"{name:12s} 점수 분위수 {qs}: 2015 {np.quantile(s15[m15], qs).round(3)} / 2016 {np.quantile(s16[m16], qs).round(3)}")"""),
    code("""# Mondrian CP의 eps별 사람 검토 비율(high)과 low 구간 버그 누락률, 리뷰어 용량선과 비교
m_df = cp_df[cp_df["variant"] == "mondrian"]
cur = cp_df[cp_df["variant"] == "current gate (2015 thresholds)"].iloc[0]
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(m_df["eps"], m_df["share_high"], "o-", color="tab:blue", label="Mondrian share_high (human)")
ax.axhline(cur["share_high"], color="tab:blue", ls="--", label="Current gate share_high")
ax.plot(m_df["eps"], m_df["bugs_in_low"], "s-", color="tab:orange", label="Mondrian bugs_in_low")
ax.axhline(cur["bugs_in_low"], color="tab:orange", ls="--", label="Current gate bugs_in_low")
ax.axhline(TOP_SHARE, color="gray", ls=":", label="Reviewer capacity 10%")
ax.axhline(TOP_SHARE + LLM_BUDGET, color="black", ls=":", label="10% + LLM budget 5%")
ax.set(xticks=EPS_LIST, ylim=(0, 0.5), xlabel="Significance level (eps)", ylabel="Share (2016 validation)", title="Mondrian CP vs. Current Gate (2016)")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()"""),
    md("""### 결과 해석 (실제 수치, 2015 보정 → 2016 평가)

- **현재 하한(0.4557)은 Mondrian CP의 버그 클래스 경계(eps = 0.20, s >= 0.4556)와 수치상 거의 같지만, 계산 방식은 다르다.** 둘 다 2015년 버그 점수의 하위 20% 부근이지만, 현재 게이트 하한은 일반 분위수(`quantile`)를 쓰고 Mondrian CP는 유한표본 보장을 위한 conformal rank를 쓴다. 표본이 커서 두 경계가 0.4557 대 0.4556으로 거의 겹치고, 그 결과 2016년 `share_low` 0.471, `bugs_in_low` 0.184가 두 행에서 똑같이 나온다. 즉 실험으로 찾은 우연한 일치가 아니라 같은 20% 꼬리를 겨냥한 근접한 계산이다.
  - 이 계산이 주는 것: 2015와 2016의 버그 커밋이 교환 가능하다는 가정 아래, **conformal rank 경계(0.4556)**는 버그 중 low(자동 저장)로 빠지는 비율이 평균 20% 이하라는 유한표본 보장을 준다. 현재 게이트 하한(0.4557)은 일반 분위수라 그 자체로는 유한표본 CP 보장을 주지 않으며(보장이 필요하면 conformal rank로 바꿔야 한다), 다만 이 표본 크기에서는 거의 같은 경계로 작동해 2016 관측값이 둘 다 18.4%였다.
  - 주지 않는 것: low 구간 커밋이 안전하다는 것(low에도 버그가 있다), 커밋 하나하나에 대한 보장, 2017–19에서도 성립한다는 것, SZZ 라벨이 아닌 실제 버그에 대한 보장, 그 80%를 사람이 본다는 것(사람이 실제로 보는 버그는 9절 표 참고).
- **현재 상한(0.8068)을 2015년 기준 CP로 대응시켜 읽으면 깨끗한 클래스 eps = 0.027이다.** 즉 지금 게이트는 사후적으로 "클래스마다 eps가 다른 Mondrian CP"(버그 0.200, 깨끗함 0.027)에 근사시켜 해석할 수 있다(단, 두 경계 모두 conformal rank로 정한 것이 아니므로 유한표본 CP 보장이 그대로 붙는 것은 아니다). 반대로 단일 eps(0.05–0.20)를 쓰는 Marginal·Mondrian CP에서는 high가 19.4–41.8%(Marginal 0.194 / 0.280 / 0.418, Mondrian 0.197 / 0.286 / 0.417)가 되어 리뷰어 용량(10%, LLM 추가분 포함 15%)을 넘는다. CP는 오류율을 정할 뿐 구간 크기(사람이 볼 커밋 수)는 정하지 않기 때문이다.
- **2016년에 깨끗한 클래스 커버리지가 기준에 못 미쳤다.** Mondrian 0.916 / 0.849 / 0.729 (목표 0.95 / 0.90 / 0.80), 현재 게이트 0.951 (2015 기준 0.973 = 1 - 0.027). 반면 버그 클래스 커버리지는 모두 기준을 넘었다(Mondrian 0.963 / 0.914 / 0.816, 현재 게이트 0.816). 2016년 깨끗한 커밋의 점수 분포가 2015년보다 위로 이동했다(중앙값 0.333 → 0.382, 90% 지점 0.655 → 0.718, 95% 지점 0.742 → 0.805). 이 방향은 연도에 따른 점수 분포 이동과 맞지만, 2016년 SZZ 라벨이 덜 채워져 숨은 버그가 y=0에 섞였을 가능성과는 이 데이터만으로 구분할 수 없다. 영향은 안전이 아니라 비용이다: 기준을 벗어난 깨끗한 커밋은 high로 가서 리뷰어 용량을 쓴다(현재 게이트 high 10% → 13.7%).
- **Marginal과 Mondrian의 결과는 거의 같다.** 2016년 `cov_y0`(Marginal 0.917 / 0.852 / 0.727 대 Mondrian 0.916 / 0.849 / 0.729)와 `share_high` 모두 차이가 작다. 버그 비율이 30% 정도라 이 데이터에서는 클래스별 보정의 효과가 작았다.
- `single_acc` 0.726–0.832: 단일 라벨 예측도 틀릴 수 있다. `fn_filtered` / `fp_filtered`는 게이트가 쓰지 않는 0.5 기준이라 참고용이며, 논문 결과를 재현한 것이 아니다(모델·데이터가 다르고 정의 미확인).
- **설계에 주는 의미**: 상한은 라벨 없이 점수만으로 정하므로 최근 커밋 점수로 주기적으로 다시 맞출 수 있다. 하한은 SZZ 라벨이 필요해서(라벨은 늦게 채워진다) 그렇게 할 수 없다. 이 비대칭이 운영에서 관리할 점이다."""),
    md("""## 10. 모델 설명용 정보
에이전트가 "위험을 올린 피처"를 말하려면 피처별 기여가 필요하다. 모델과 상관없이 쓰려고, 각 피처가 학습 데이터에서 몇 번째 백분위인지 계산할 기준표를 저장한다(예: `la`가 상위 5%면 "추가 줄 수가 매우 많음"). 이산 피처(`ns`는 74%가 1)는 같은 값이 많으므로, 앱에서는 "그 값 이하인 비율"로 계산한다. LR 계수는 공선성(`nf–nd` 0.84) 때문에 부호를 해석하지 않는다."""),
    code("""clf = final_raw.named_steps["clf"]
importance = (pd.Series(clf.feature_importances_, index=FEATURES, name="RF importance") if hasattr(clf, "feature_importances_")
              else pd.Series(clf.coef_[0], index=FEATURES, name="LR coefficient (scaled; do not read signs)"))
ref = years(best_start, 2014)
percentile_ref = {f: np.quantile(ref[f], np.linspace(0, 1, 101)).tolist() for f in FEATURES}
importance.sort_values(ascending=False).round(3)"""),
    md("""## 11. 저장
`/predict`가 그대로 불러 쓰도록 보정 모델, 원점수 모델, 피처 순서, 임계값(원점수와 보정 확률 두 단위), 백분위 기준표를 한 파일에 저장한다. **`/predict`는 반드시 `X = df[bundle["features"]]` 순서로 넣어야 한다**(순서를 바꾸면 오류 없이 다른 값이 나온다). 범위 밖 커밋은 예측 전에 `in_training_scope`로 걸러야 한다. 지표와 임계값은 `models/model_card.json`에도 저장한다."""),
    code("""p_val_cal = final_cal.predict_proba(val[FEATURES])[:, 1]
thresholds_cal = {"upper": float(np.quantile(p_val_cal, 1 - TOP_SHARE)), "lower": float(np.quantile(p_val_cal[yv == 1], 1 - RECALL_TARGET))}
data_sha = hashlib.sha256(Path(DATA).read_bytes()).hexdigest()
Path("../models").mkdir(exist_ok=True)
bundle = {
    "model_calibrated": final_cal, "model_raw": final_raw, "features": FEATURES,
    "excluded_projects": EXCLUDED_PROJECTS,
    "thresholds_raw": {"upper": upper, "lower": lower, "top_share": TOP_SHARE, "recall_target": RECALL_TARGET},
    "thresholds_calibrated": thresholds_cal, "llm_budget": LLM_BUDGET,
    "percentile_ref": percentile_ref,
    "train_years": [best_start, 2014], "calibration": {"method": cal_method, "years": [2015, 2016]},
    "data_sha256": data_sha, "sklearn_version": sklearn.__version__, "python": platform.python_version(),
}
joblib.dump(bundle, "../models/riskgate_model.joblib")
card = {k: v for k, v in bundle.items() if k not in ("model_calibrated", "model_raw", "percentile_ref")}
card.update(
    model=chosen, params=(lr_params if chosen == "LR" else rf_best_row["params"]),
    tune_metrics_trained_until_2012=evaluate(tune.y, p_best, tune.effort) | {},
    val_metrics_saved_model={"AUC_raw": roc_auc_score(yv, s_val), "PR_AUC_raw": average_precision_score(yv, s_val),
                             "Brier_calibrated_in_sample": brier_score_loss(yv, p_val_cal)},
    val_zones=zone_table(yv, s_val, ev, upper, lower).round(4).to_dict(orient="index"),
    effort_aware_note="Probability order is costly per changed line; see notebook section 7 for 1/effort, CBS+ and EA-Z.",
)
card = json.loads(json.dumps(card, default=float))
Path("../models/model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")

# 다시 불러서 같은 점수가 나오는지 확인 (원점수, 보정 확률 둘 다)
# joblib(pickle)은 불러올 때 코드가 실행될 수 있으므로, 이 노트북이 직접 만든 파일에만 쓴다.
b = joblib.load("../models/riskgate_model.joblib")
x = val[b["features"]].head(5)
assert np.allclose(b["model_raw"].predict_proba(x)[:, 1], final_raw.predict_proba(x)[:, 1])
assert np.allclose(b["model_calibrated"].predict_proba(x)[:, 1], final_cal.predict_proba(x)[:, 1])
print(json.dumps({k: card[k] for k in ["model", "params", "train_years", "thresholds_raw", "thresholds_calibrated", "val_metrics_saved_model", "val_zones"]}, indent=1))"""),
    md("""## 12. 테스트 구간 (2017–2019) — 아직 열지 않음
모든 설계(모델, 보정, 임계값, E3 규칙)를 고정한 뒤 `RUN_TEST = True`로 바꿔 **한 번만** 실행한다.
- 순위 지표와 구간 비율은 **원점수 + 고정 임계값**, Brier만 보정 확률로 계산한다.
- 연도별로도 보고한다(라벨 지연 때문에 2019는 따로 해석). 실제로 상위 구간에 걸린 비율이 10%에서 얼마나 벗어나는지도 본다."""),
    code("""if RUN_TEST:
    s_test = final_raw.predict_proba(test[FEATURES])[:, 1]
    p_test = final_cal.predict_proba(test[FEATURES])[:, 1]
    res = {}
    for label, m_ in [("all", np.ones(len(test), bool))] + [(str(y_), (test["year"] == y_).values) for y_ in [2017, 2018, 2019]]:
        yt, st, et = test["y"].values[m_], s_test[m_], test["effort"].values[m_]
        r_ = evaluate(yt, st, et); r_["Brier_calibrated"] = brier_score_loss(yt, p_test[m_])
        z_ = zones(st, upper, lower)
        r_.update({f"share_{k}": float((z_ == k).mean()) for k in ["high", "gray", "low"]})
        r_["bugs_in_high"] = yt[z_ == "high"].sum() / max(yt.sum(), 1)
        res[label] = r_
    display(pd.DataFrame(res).T.round(3))
else:
    print("RUN_TEST = False: 테스트 구간은 아직 잠겨 있다.")"""),
    md("""## 13. 정리 (직접 쓰기)
- 어떤 모델을 왜 골랐나 (5절 신뢰구간):
- 기준선(`la` 하나) 대비 얼마나 나아졌나:
- E1: 무작위 분할과 불균형 처리가 결과를 어떻게 바꿨나:
- 7절: 논문 방식 중 무엇이 효율이 높았고, 왜 RiskGate는 커밋 수 기준 게이트를 쓰나:
- 보정 방법과 임계값을 그렇게 정한 이유, 사람이 실제로 보는 버그 비율:"""),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, out)
print("wrote", out)
