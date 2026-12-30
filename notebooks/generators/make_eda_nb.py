"""Writes notebooks/01_eda.ipynb (Task 2a). Run with the project venv python."""
import sys
import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("""# 01. 데이터 준비와 EDA (Task 2a)

- 데이터: ApacheJIT `apachejit_total.csv` (출처와 해시는 `data/SOURCE.md`)
- 분할 계획 (SWE402_plan.md "평가 설계"): 학습 2003–2012 / 튜닝 2013–2014 / 검증 2015–2016 / **테스트 2017–2019**
- **규칙: 테스트 구간(2017–2019)의 라벨 통계는 이 노트북에서 계산하지 않는다.** 불러오자마자 `dev`(≤2016)와 `test`를 나누고, 이후 라벨·분포 통계는 `dev`에서만 낸다. 테스트 정보가 설계 결정에 새어 들어가는 것을 막기 위해서다.
- 검증 구간(2015–2016)도 `dev`에 들어 있으므로, 이 노트북의 숫자를 보정이나 임계값 결정에 직접 쓰지 않는다."""),
    code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42
np.random.seed(SEED)
pd.set_option("display.max_columns", 30)

DATA = "../data/apachejit_total.csv"
TEST_START = 2017          # 테스트 구간 시작 연도 (고정)
SINGLE_COMMIT = ["la", "ld", "nf", "nd", "ns", "ent"]          # 커밋 하나로 계산되는 피처
HISTORY = ["ndev", "age", "nuc", "aexp", "arexp", "asexp"]     # 저장소 이력이 필요한 피처 (비교용)"""),
    md("## 1. 불러오기, 타입 확인, 구간 나누기"),
    code("""df = pd.read_csv(DATA)
print(df.shape)

# buggy, fix는 bool로 읽혀야 한다. 문자열이면 astype(bool)이 "False"도 True로 바꾸므로 확인만 한다.
assert df["buggy"].dtype == bool and df["fix"].dtype == bool, df[["buggy", "fix"]].dtypes

df["author_dt"] = pd.to_datetime(df["author_date"], unit="s", utc=True)   # author date (분할에는 쓰지 않음)

dev = df[df["year"] < TEST_START].copy()     # 2003–2016: 라벨 통계는 여기서만
test = df[df["year"] >= TEST_START].copy()   # 2017–2019: 라벨을 보지 않는다
assert dev["year"].max() == 2016 and test["year"].min() == TEST_START
print(f"dev {len(dev):,}  test {len(test):,}")
df.head()"""),
    code("df.dtypes"),
    md("""## 2. `year` 컬럼의 뜻
`year`와 `author_date`의 연도가 약 1.2% 다르다. 표본을 GitHub API로 확인하면 `year`는 **커미터 날짜(저장소에 들어온 시점)의 연도**다(rebase나 늦은 머지 때문에 작성일보다 늦다). 오류가 아니며, "저장소에 들어온 시점"으로 나누는 것이 시간 순서에 맞으므로 분할은 `year` 기준으로 한다."""),
    code("""diff = df["author_dt"].dt.year != df["year"]
print(f"불일치 비율: {diff.mean():.2%}  (year > author 연도: {(df['year'] > df['author_dt'].dt.year).sum():,}건)")
print("dev인데 author 연도가 2017 이상:", int((dev['author_dt'].dt.year >= TEST_START).sum()))
print("test인데 author 연도가 2017 미만:", int((test['author_dt'].dt.year < TEST_START).sum()))"""),
    md("## 3. 결측치"),
    code("df.isna().sum()"),
    md("""## 4. 중복
행 전체 중복과 `commit_id` 중복을 따로 센다. 피처 12개가 모두 같은 행 묶음도 센다(체리픽 추정)."""),
    code("""print("완전 중복 행:", df.duplicated().sum())
print("commit_id 중복 행:", df["commit_id"].duplicated().sum())
feat_groups = dev.groupby(SINGLE_COMMIT + HISTORY)["buggy"].agg(["size", "nunique"])
same = feat_groups[feat_groups["size"] > 1]
print(f"(dev) 피처 12개가 같은 묶음: {len(same):,}개, 그중 라벨이 엇갈리는 묶음: {(same['nunique'] > 1).sum():,}개")"""),
    md("## 5. 연도별 커밋 수 (전 구간, 커밋 수만)"),
    code("""counts = df.groupby("year").size()
ax = counts.plot(kind="bar", figsize=(10, 3), color=["tab:blue" if y < TEST_START else "tab:gray" for y in counts.index])
ax.set_title("Commits per year (gray = test years, labels hidden)")
ax.set_ylabel("commits")
plt.tight_layout()
counts.to_frame("commits").T"""),
    md("""## 6. 연도별 버그 비율 (dev만)
2010년 전후로 버그 비율이 크게 뛴다. ApacheJIT는 이슈를 2010년부터 수집했으므로, 2003–2009년 커밋은 버그가 있어도 연결되지 않았을 가능성이 크다(라벨 과소)."""),
    code("""rate = dev.groupby("year")["buggy"].mean()
ax = rate.plot(marker="o", figsize=(10, 3))
ax.axvline(2009.5, color="red", linestyle="--")
ax.text(2009.6, rate.max() * 0.95, "issue collection starts (2010)", color="red")
ax.set_title("Bug-inducing rate per year (development years only)")
ax.set_ylabel("buggy rate")
plt.tight_layout()
print(f"dev 전체 버그 비율: {dev['buggy'].mean():.3f}  (n={len(dev):,})")
print(f"학습 구간(≤2012) 중 2003–2009년 비중: {(dev['year'] <= 2009).sum() / (dev['year'] <= 2012).sum():.0%}")
rate.round(3).to_frame("buggy_rate").T"""),
    md("""## 7. 데이터 품질 문제 ① `apache/hadoop`의 버그 비율 0
- `apache/hadoop`만 버그 비율이 0이고, `hadoop-hdfs`·`hadoop-mapreduce`는 비정상적으로 높다.
- 세 이름의 커밋 수 합(16,192)이 논문 Table 2의 HDFS + MapReduce 합과 같다. 즉 **같은 모집단**이다.
- 버그 이슈는 HDFS·MapReduce Jira에서만 수집됐고, 이슈에 연결된 커밋만 그 이름을 받았다. 나머지 clean 커밋이 전부 `apache/hadoop`으로 들어갔다.
- **처리:** 이 01 EDA 노트북에서는 세 이름을 `hadoop` 하나로 합쳐서 계속 보고한다. `project`는 피처로 쓰지 않는다(이름이 라벨링 구조 인공물을 드러낸다). Common/YARN 커밋의 clean 라벨은 "라벨 없음"에 가깝고, `hadoop-hdfs`·`hadoop-mapreduce`에는 이슈에 연결된 커밋만 남아 라벨 생성 과정이 프로젝트 이름에 반영되기 때문이다. 따라서 02 노트북부터는 **hadoop 계열 세 이름을 학습·튜닝·검증·테스트 모두에서 제외**하고(결정 로그 D15), 전체를 포함한 결과는 민감도 분석으로 유지한다."""),
    code("""hd = dev[dev["project"].str.startswith("apache/hadoop")]
pd.crosstab([hd["project"], hd["buggy"], hd["fix"]], hd["year"])"""),
    code("""dev["project_group"] = dev["project"].where(~dev["project"].str.startswith("apache/hadoop"), "apache/hadoop*")
dev.groupby("project_group").agg(commits=("buggy", "size"), buggy_rate=("buggy", "mean")).sort_values("commits", ascending=False).round(3)"""),
    md("""## 8. 데이터 품질 문제 ② `fix` 컬럼은 쓰지 않는다
- `fix=True`인 커밋은 2010년(이슈 수집 시작) 이전에 0건이다.
- 논문 4.4절에 따르면 clean 집합에서 "버그 유발 커밋과 연결된 수정 커밋"을 뺐다. 그래서 `fix`와 `buggy`의 강한 관계는 **표본을 만든 방식에서 생긴 인공물**이고, `fix`는 "수집된 Jira 버그에 연결됨"이라는 사후 정보에 가깝다.
- **처리:** `fix`는 모델 피처에서 뺀다(누수 성격)."""),
    code("""print(pd.crosstab(dev["fix"], dev["buggy"], normalize="index").round(3))
dev.groupby("year")["fix"].mean().round(3).to_frame("fix_rate").T"""),
    md("""## 9. 데이터 품질 문제 ③ `ns > nd`
Kamei 정의로는 하위 시스템 수(`ns`)가 디렉터리 수(`nd`)보다 클 수 없는데, 그런 행이 있다. ApacheJIT의 계산식이 다를 수 있다는 신호이므로, 커밋 20개 재계산 대조 때 `ns`, `nd`를 먼저 확인한다."""),
    code("""print("ns > nd 행:", int((dev["ns"] > dev["nd"]).sum()))
print("필터 확인: nf ≤ 100", bool(dev["nf"].max() <= 100), "| la+ld ≤ 10,000", bool((dev["la"] + dev["ld"]).max() <= 10000), "| la+ld = 0 행", int(((dev["la"] + dev["ld"]) == 0).sum()))"""),
    md("## 10. 분할 미리보기 (커밋 수, 테스트 라벨은 비움)"),
    code("""def role(y):
    if y <= 2012: return "1_train"
    if y <= 2014: return "2_tune"
    if y <= 2016: return "3_val"
    return "4_test"

summary = df.assign(role=df["year"].map(role)).groupby("role").agg(years=("year", lambda s: f"{s.min()}-{s.max()}"), commits=("year", "size"))
summary["buggy_rate"] = dev.assign(role=dev["year"].map(role)).groupby("role")["buggy"].mean().round(3)
summary  # 4_test의 buggy_rate는 일부러 비워 둔다 (NaN)"""),
    md("## 11. 요약 통계와 클래스 불균형 (dev)"),
    code("""print(f"클래스 비율: buggy {dev['buggy'].mean():.1%} / clean {1 - dev['buggy'].mean():.1%}")
dev[SINGLE_COMMIT + HISTORY].describe().T.round(2)"""),
    md("""## 12. 상관분석 (데이터 마이닝 기법, dev)
피처끼리, 그리고 피처와 `buggy`의 Spearman 상관. 분포가 치우쳐 있어 순위 기반인 Spearman을 쓴다."""),
    code("""corr = dev[SINGLE_COMMIT + HISTORY + ["buggy"]].astype(float).corr("spearman")
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=60)
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im)
ax.set_title("Spearman correlation (development years)")
plt.tight_layout()"""),
    code("""# 피처-buggy 상관이 구간마다 안정적인가 (train / tune / val)
by_role = {r: g[SINGLE_COMMIT].corrwith(g["buggy"].astype(float), method="spearman")
           for r, g in dev.assign(role=dev["year"].map(role)).groupby("role")}
pd.DataFrame(by_role).round(2)"""),
    code("""# 다중공선성: |상관| > 0.8인 피처 쌍
pairs = corr.drop(index="buggy", columns="buggy").where(lambda m: np.triu(np.ones(m.shape, bool), 1)).stack()
pairs[pairs.abs() > 0.8].round(2)"""),
    md("""## 12b. 클러스터링 (데이터 마이닝 기법 ②, dev) — Week 7 강의 방법
강의 Week 7(Unsupervised Learning and Clustering)의 방법을 그대로 따른다.
1. **K-Means**를 K = 1~10으로 학습하고 **WCSS**(군집 안 거리 제곱합, `inertia_`)를 기록한다.
2. **엘보 방법**: WCSS가 K에 따라 줄어드는 그래프에서 꺾이는 지점을 K로 고른다. 눈으로 고르는 대신, 첫 점과 끝 점을 잇는 직선에서 가장 멀리 떨어진 점을 꺾이는 지점으로 계산한다.
3. 고른 K로 최종 모델을 학습하고, 군집 크기·중심·산점도를 본다.
4. **계층적 군집**(complete linkage, 덴드로그램)으로 같은 K를 만들어 K-Means 결과와 비교한다.

강의 예제(Mall Customers)와 다른 점: 피처가 6개이고 분포가 심하게 치우쳐 있어서, Week 6의 스케일링 방법대로 `log1p` 후 `StandardScaler`를 적용한다. 라벨(`buggy`)은 군집을 만들 때 쓰지 않고, 만든 **뒤에** 군집별 버그 비율을 설명하는 데만 쓴다."""),
    code("""from sklearn.cluster import KMeans, AgglomerativeClustering
import seaborn as sns

X_clu = StandardScaler().fit_transform(np.log1p(dev[SINGLE_COMMIT]))

# 1. K = 1~10으로 학습하고 WCSS 기록 (Week 7 Code Example 2)
wcss = []
for k in range(1, 11):
    model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
    model.fit(X_clu)
    wcss.append(model.inertia_)
pd.DataFrame({"K": range(1, 11), "WCSS": wcss}).round(1).T"""),
    code("""# 2. 엘보: WCSS 그래프와 꺾이는 지점
ks = np.arange(1, 11)
w = np.array(wcss)
p1, p2 = np.array([ks[0], w[0]]), np.array([ks[-1], w[-1]])
d = p2 - p1
dist = np.abs(d[0] * (p1[1] - w) - (p1[0] - ks) * d[1]) / np.linalg.norm(d)   # 점과 직선 사이 거리
best_k = int(ks[np.argmax(dist)])

sns.lineplot(x=ks, y=w, marker="o")
plt.axvline(best_k, color="red", linestyle="--", label=f"elbow K = {best_k}")
plt.xticks(ks); plt.xlabel("Number of clusters (K)"); plt.ylabel("WCSS"); plt.legend()
plt.title("Elbow method (development years)")
plt.show()
print("엘보로 고른 K:", best_k)"""),
    code("""# 3. 최종 K-Means (Week 7 Code Example 1) 와 군집별 프로필
kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=SEED)
dev["cluster"] = kmeans.fit_predict(X_clu)
print(dev["cluster"].value_counts().sort_index().to_dict())
profile = dev.groupby("cluster").agg(
    commits=("buggy", "size"), buggy_rate=("buggy", "mean"),
    la_median=("la", "median"), ld_median=("ld", "median"), nf_median=("nf", "median"),
    nd_median=("nd", "median"), ns_median=("ns", "median"), ent_median=("ent", "median"),
).sort_values("buggy_rate")
profile["share"] = profile["commits"] / profile["commits"].sum()
profile.round(3)"""),
    code("""# 6차원이라 그대로 그릴 수 없으므로 주성분 2개(PCA)로 투영해서 군집과 중심을 그린다
from sklearn.decomposition import PCA
pca = PCA(n_components=2, random_state=SEED).fit(X_clu)
pc = pca.transform(X_clu)
cent = pca.transform(kmeans.cluster_centers_)
idx = np.random.default_rng(SEED).choice(len(pc), 5_000, replace=False)
sns.scatterplot(x=pc[idx, 0], y=pc[idx, 1], hue=dev["cluster"].values[idx], palette="tab10", s=8)
sns.scatterplot(x=cent[:, 0], y=cent[:, 1], marker="X", s=200, color="black", label="Centroid")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)"); plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
plt.legend(title="Cluster", loc="upper left", bbox_to_anchor=(1, 1))
plt.title("K-Means clusters on PCA projection (5k sample)")
plt.show()"""),
    code("""# 4. 계층적 군집 (Week 7 Code Example 3): 7.6만 개는 거리 행렬이 너무 커서 2,000개 표본으로 한다
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.metrics import adjusted_rand_score, roc_auc_score

h_idx = np.random.default_rng(SEED).choice(len(X_clu), 2_000, replace=False)
Z = linkage(X_clu[h_idx], method="complete")
dendrogram(Z, no_labels=True)
plt.ylabel("Distance"); plt.title("Hierarchical clustering, complete linkage (2,000 sample)")
plt.show()

for link in ["complete", "ward"]:          # complete = 강의 예제 설정, ward = 비교용
    agg = AgglomerativeClustering(n_clusters=best_k, linkage=link).fit_predict(X_clu[h_idx])
    print(f"{link:>8} linkage: 군집 크기 {np.bincount(agg).tolist()}, K-Means와 ARI {adjusted_rand_score(dev['cluster'].values[h_idx], agg):.3f}")"""),
    md("""계층적 군집 결과: complete linkage(강의 예제 설정)는 표본 대부분을 한 군집에 넣고, 극단적으로 큰 커밋 몇십 개만 따로 떼어 낸다. 치우친 데이터에서 complete linkage는 가장 먼 점끼리의 거리로 합치기 때문에 극단값에 민감하다. 그래서 K-Means와 거의 일치하지 않는다(ARI 0.08). ward linkage는 크기가 고른 군집을 만든다. 이 데이터에서는 **K-Means(또는 ward)가 변경 크기 구간을 나누는 데 더 맞고**, complete linkage는 극단값 탐지에 가깝다."""),
    md("""**군집이 정말 "유형"인가, 크기 축 하나를 자른 것인가?** 첫 주성분(PC1)은 여섯 피처가 모두 같은 방향으로 커지는 "변경 크기" 축이다. 군집을 PC1 평균 순서로 늘어놓았을 때 버그 비율도 같은 순서로 커진다면, 군집은 크기 축을 몇 구간으로 자른 것에 가깝다."""),
    code("""print("주성분 설명 분산 비율:", pca.explained_variance_ratio_.round(3))
print("PC1 적재량:", {k: round(float(v), 2) for k, v in zip(SINGLE_COMMIT, pca.components_[0])})
size_axis = pd.DataFrame({"cluster": dev["cluster"].values, "pc1": pc[:, 0], "buggy": dev["buggy"].values}).groupby("cluster").agg(
    mean_pc1=("pc1", "mean"), buggy_rate=("buggy", "mean"), share=("buggy", "size")).sort_values("mean_pc1")
size_axis["share"] = size_axis["share"] / size_axis["share"].sum()
print(f"버그 예측력 AUC: 군집(군집별 버그 비율) {roc_auc_score(dev['buggy'], dev['cluster'].map(profile['buggy_rate'])):.3f} / PC1 {roc_auc_score(dev['buggy'], pc[:, 0]):.3f}")
size_axis.round(3)"""),
    code("""ax = profile["buggy_rate"].plot(kind="bar", figsize=(6, 3), color="tab:purple")
ax.axhline(dev["buggy"].mean(), color="gray", linestyle="--", label="dev overall")
ax.set_title("Bug-inducing rate by K-Means cluster (dev)")
ax.set_ylabel("buggy rate")
ax.legend()
plt.tight_layout()"""),
    md("""해석 (실제 수치, 엘보 K = 3):
- **작은 단일 파일 변경**: 커밋의 44%, 버그 비율 13.3% (`la` 중앙값 7, 파일 1개)
- **중간 변경**: 39%, 34.1% (`la` 중앙값 72, 파일 4개)
- **크고 여러 곳에 퍼진 변경**: 17%, 59.2% (`la` 중앙값 291, 파일 15개)

군집의 버그 비율 순서가 PC1(변경 크기) 순서와 똑같다. 즉 **dev(2003–2016)에서는 변경 규모가 큰 군집일수록 SZZ 양성(버그 유발) 비율이 높았다.** 군집은 별개의 '유형'이라기보다 크기 축을 세 구간으로 나눈 것에 가깝다.
- 주의 1: PC1의 66.2%는 **입력 피처 분산**을 설명한 비율이다. 버그를 66% 설명한다는 뜻이 아니다.
- 주의 2: 군집별 버그 비율과 위의 AUC(군집 0.710, PC1 0.742)는 같은 dev 데이터에서 만들고 같은 데이터에서 잰 값이다. 새 데이터에서의 성능은 02 노트북의 시간순 평가로 본다.

이것은 02 노트북에서 `la` 하나만으로 AUC 0.754가 나오는 것과 맞는 결과다. 앱 설명에서는 이 세 구간을 "작은 / 중간 / 큰 변경"으로 쓴다."""),
    md("""## 12c. 피처 분포: 버그 커밋 vs 깨끗한 커밋 (dev)"""),
    code("""fig, axes = plt.subplots(1, len(SINGLE_COMMIT), figsize=(16, 3.5))
for ax_, c in zip(axes, SINGLE_COMMIT):
    data = [np.log1p(dev.loc[~dev["buggy"], c]), np.log1p(dev.loc[dev["buggy"], c])]
    ax_.boxplot(data, showfliers=False)
    ax_.set_xticks([1, 2], ["clean", "buggy"])
    ax_.set_title(f"log1p({c})")
plt.suptitle("Single-commit features by label (development years)")
plt.tight_layout()"""),
    md("""## 13. 이상치 처리와 전처리
- 행을 지우지 않는다(큰 변경도 실제 커밋이고, 위험한 커밋일 가능성이 높다).
- 치우친 피처는 `log1p`로 변환한다. `ent`는 이미 고르게 퍼져 있어 변환 효과가 작다. `ns`는 74%가 1이라 log로도 치우침이 남는다.
- 스케일링(`StandardScaler`)은 **학습 구간(≤2012)에만 fit**한다. 전처리는 모델과 함께 `Pipeline`으로 저장한다(SWE402_plan.md)."""),
    code("""q1, q3 = dev[SINGLE_COMMIT].quantile(.25), dev[SINGLE_COMMIT].quantile(.75)
iqr_out = ((dev[SINGLE_COMMIT] < q1 - 1.5 * (q3 - q1)) | (dev[SINGLE_COMMIT] > q3 + 1.5 * (q3 - q1))).mean()
skew_tbl = pd.DataFrame({
    "IQR_outlier_rate": iqr_out,
    "skew_raw": dev[SINGLE_COMMIT].skew(),
    "skew_log1p": np.log1p(dev[SINGLE_COMMIT]).skew(),
})
skew_tbl.round(3)"""),
    code("""fig, axes = plt.subplots(2, len(SINGLE_COMMIT), figsize=(16, 5))
for i, c in enumerate(SINGLE_COMMIT):
    axes[0, i].hist(dev[c], bins=50)
    axes[0, i].set_title(c)
    axes[1, i].hist(np.log1p(dev[c]), bins=50, color="tab:orange")
    axes[1, i].set_title(f"log1p({c})")
plt.tight_layout()"""),
    code("""# 전처리 Pipeline 시연: 학습 구간에만 fit
train = dev[dev["year"] <= 2012]
pre = Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("scale", StandardScaler())])
pre.fit(train[SINGLE_COMMIT])
scaled = pd.DataFrame(pre.transform(train[SINGLE_COMMIT]), columns=SINGLE_COMMIT)
scaled.describe().loc[["mean", "std"]].round(3)   # 학습 구간에서 평균 0, 표준편차 1"""),
    md("""## 14. 인코딩과 피처 엔지니어링
- `buggy`(타깃)는 bool → 0/1.
- `project`, `commit_id`는 인코딩하지 않는다. `commit_id`는 식별자이고, `project`는 hadoop 사례처럼 이름이 라벨을 드러낸다.
- `fix`는 뺀다(8절).
- `effort = la + ld`를 만든다. Recall@20%Effort, Popt 계산에 쓴다(모델 피처가 아님)."""),
    code("""dev["target"] = dev["buggy"].astype(int)
dev["effort"] = dev["la"] + dev["ld"]
dev[["target", "effort"]].describe().round(2)"""),
    md("""## 15. 정리: 발견 → 처리 결정

| 발견 | 처리 |
|---|---|
| 결측 0건, 중복 0건 | 처리 불필요 (확인 결과 기록) |
| `year`는 커미터 연도 | `year` 기준 분할 유지 |
| `apache/hadoop` 버그 비율 0 (라벨링 구조 인공물) | 01 EDA에서는 세 이름 합쳐서 계속 보고, `project` 피처 금지. 02 노트북부터 학습·튜닝·검증·테스트에서 세 이름 제외(D15; 전체 포함 결과는 민감도 분석 유지) |
| `fix`는 표본 구성에서 생긴 사후 정보 | 피처에서 제외 |
| 2003–2009년 라벨 과소 (이슈 수집이 2010년부터) | 튜닝 구간에서 "학습 시작 2010년" 안과 비교 |
| `la`, `ld` 등 심한 치우침 | 행 삭제 없이 `log1p` + 학습 구간 fit `StandardScaler` |
| `ns > nd` 행 존재 | 커밋 20개 재계산 때 `ns`, `nd` 먼저 확인 |
| 다중공선성 (nf–ent 등) | LR에서는 계수 해석 주의, RF는 영향 적음 |
| K-Means 3군집(엘보, Week 7 방법): 작은 13.3% / 중간 34.1% / 큰 59.2%, 순서가 크기 축(PC1)과 같음. complete linkage는 극단값만 분리 (12b) | 크기가 지배적 신호라는 근거. 앱 설명은 "작은/큰 변경" 수준으로만 |
| 피처 12개가 같은데 라벨이 엇갈리는 묶음 114개 (4절) | 그대로 둔다. 같은 변경 크기라도 버그 여부가 갈리는 것은 정상이고(체리픽 추정), 지우면 데이터를 임의로 고르는 셈이다 |

## 다음 단계
- 커밋 피처 재계산 대조: 완료 (`docs/FEATURE_CONTRACT.md`, 홀드아웃 210개)
- 02 노트북: 기준선 → LR, RF 비교 → 튜닝 → 보정 → 논문 방식 비교 (Task 2b)"""),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, out)
print("wrote", out)
