# RiskGate 피처 데이터 계약 (ApacheJIT 단일 커밋 피처)

- 대상 피처: `la`, `ld`, `nf`, `nd`, `ns`, `ent`
- 참조 구현: `backend/features.py`의 `compute_features(files)`와 `in_training_scope(files)`. 입력은 GitHub REST API `GET /repos/{owner}/{repo}/commits/{sha}` 응답의 `files[]`이다.
- 검증 범위: 개발 구간(year <= 2016) 데이터만 사용했다. `buggy` 컬럼은 어떤 검증에도 쓰지 않았다.

## 0. 출처와 검증 방법

- ApacheJIT 원본 저장소(github.com/hosseinkshvrz/apachejit)와 Zenodo 5907002에는 피처를 계산하는 코드가 **없다**. `notebooks/dataset_construction.ipynb`는 미리 계산된 `data/apache_metrics_kamei.csv`를 merge할 뿐이다. 논문 4.5절도 "Kamei et al.과 같은 방식"이라고만 쓴다.
- 그래서 정의는 데이터에서 역산했다. 순서는 다음과 같다.
  1. 샘플 20개 커밋에서 정의 후보들을 비교했다.
  2. 샘플과 겹치지 않는 홀드아웃에서 검증했다. 프로젝트 15개마다 14개씩 뽑은 210개다(`random_state=2026`).
  3. 적대적 세트로 추가 검증했다. rename 커밋, binary 파일 커밋, 대형 커밋, 루트 파일이 여러 개인 커밋이 들어 있다.
  4. 개발 커밋 약 7.2만 개를 tree-only로 전수 검사했다.
- 가장 가까운 공개 구현은 Commit Guru(`CAS_CodeRepoAnalyzer/ingester/git.py`)다. la, ld, nf, ent는 같지만 nd와 ns의 키 처리가 다르다.

## 1. 공통 규칙 (모든 피처)

1. **모든 파일을 센다.** `.java`, 테스트, 확장자 필터를 걸지 않는다. CHANGES.txt, pom.xml, .xml, .q.out도 포함한다.
2. **rename 감지를 켠다.** git 기본값 `-M`(유사도 50%)을 쓰며, 이는 GitHub `files[]`와 같다. rename된 파일은 delete+add 두 개가 아니라 항목 하나다. `--no-renames`로 계산하면 rename 커밋에서 la, ld, nf, ent가 모두 틀린다.
3. **binary 파일**은 항목으로는 세고(nf, nd, ns), 줄 수는 0으로 둔다(la, ld, ent). numstat은 `-`를, GitHub는 0/0을 준다.
4. **파일 키**(nd, ns에서 사용): git numstat이 표시하는 경로를 쓴다.
   - rename이 아닌 파일: `filename`
   - rename된 파일(`previous_filename`이 있음): git `diff.c pprint_rename` 문자열을 `previous_filename`과 `filename`으로 다시 만든다. 형식은 `pfx{old => new}sfx`이고, 두 경로가 공통 접두사나 접미사를 공유하지 않으면 `old => new`이다.
   - **깨끗한 새 경로(`filename`)를 그대로 쓰면 안 된다.**
5. 머지 커밋은 데이터셋에 없다(nf == 0인 행 0개). 앱은 머지 커밋을 거부해야 한다.

## 2. 피처별 계약

| 피처 | 정의 (GitHub `files[]` 기준) | 홀드아웃 일치율 | 모델 사용 | 주의 |
|---|---|---|---|---|
| la | `sum(f.additions)` | 210/210 (100%), 적대적 79/79 | 사용 | rename 감지가 git과 다르면 틀어진다 |
| ld | `sum(f.deletions)` | 210/210 (100%), binary 세트 30/30 | 사용 | la와 같다 |
| nf | `len(files)` | 209/209 (100%, 1개는 로컬 저장소에 없음), 전수 72,518/72,518 | 사용 | rename 1건을 2건으로 세면 +1씩 틀린다 |
| nd | 파일 키의 `split('/')[-2]`(상위 디렉터리 **이름**) 고유 개수. 루트 파일은 파일명 자체가 키 | 210/210 (100%), rename 세트 60/60, 전수 72,515/72,515 | 조건부 사용 | rename 문자열 재구성이 필수다. 정의 자체가 비직관적이다 |
| ns | 파일 키의 `split('/')[0]` 고유 개수. 루트 파일 하나하나가 별도 서브시스템 | 210/210 (100%), tree-only 4,748/4,748, 최상위 디렉터리 간 rename 16/16 | 사용 | 루트 파일을 'root' 하나로 합치면 틀린다 |
| ent | `m_i = additions_i + deletions_i`, `T = Σm_i`일 때 `-Σ (m_i/T)·log2(m_i/T)` (m_i>0만 합산, 정규화하지 않음, T==0이면 0) | 206/210 (98.1%). binary 없는 커밋은 206/206 | 조건부 사용 | binary 파일이 있는 커밋(약 2%)에서 데이터셋 값을 재현할 수 없다 |

### la (추가된 줄 수)
- **정의:** 커밋 안 모든 파일의 `additions` 합계. binary 파일은 0이다.
- **검증:** 샘플 20/20, 홀드아웃 210/210, 적대적 세트 79/79(binary 30, delete+add 42, la 5,570~9,945인 대형 커밋 7). 실제 GitHub API 응답 11/11.
- **기각된 대안:** `--no-renames`는 96.2%, `.java`만 세면 49%.
- **결론:** 사용한다.

### ld (삭제된 줄 수)
- **정의:** 모든 파일의 `deletions` 합계. 규칙은 la와 같다.
- **검증:** 샘플 20/20, 홀드아웃 210/210, binary 세트 30/30, API 11/11.
- **기각된 대안:** `--no-renames` 202/210, `.java`만 158/210, 테스트 제외 121/210.
- **결론:** 사용한다.

### nf (수정된 파일 수)
- **정의:** `len(files)`. rename은 1개로 센다. 0/0인 순수 rename, binary, 모드만 바뀐 파일, symlink도 모두 센다.
- **검증:** 홀드아웃 209/209. rename 불가능한 개발 커밋 전수 72,518/72,518(binary 포함 커밋 250개 포함). rename 프로브 40/40. API 11/11.
- **기각된 대안:** `--no-renames` 201/209(rename 커밋에서만 실패), binary 제외 0/250, `.java`만 99/209.
- **결론:** 사용한다.

### nd (수정된 디렉터리 수)
- **정의:**
  - 각 파일 키에서 바로 위 디렉터리의 **이름만** 꺼낸다. 전체 경로는 쓰지 않는다. `key.split('/')[-2]`이다.
  - 경로에 `/`가 없는 루트 파일은 파일명 자체가 키다.
  - 그 고유 개수가 nd다.
  - 예: `a/x/util/A.java`와 `b/y/util/B.java`는 nd=1이다.
  - rename 키에서 생기는 `{a`, `store}` 같은 조각도 그대로 키가 된다.
- **검증:**
  - 홀드아웃 210/210
  - rename 커밋 세트 60/60. 이 중 40개는 디렉터리를 넘나드는 rename이다.
  - tree-only 전수 72,515/72,515
  - API 11/11
- **기각된 대안:**
  - Kamei/Commit Guru의 전체 경로 기준: 119/210
  - 깨끗한 새 경로 + 루트 파일을 'root' 하나로 합침(제안 1·3): 207/210. 루트 파일이 2개 이상인 커밋 463개에서 모두 실패했고, rename 세트에서는 42/60이었다.
- **결론:** 조건부로 사용한다.
- **주의:**
  1. 앱은 반드시 `git_rename_str(previous_filename, filename)`으로 키를 다시 만들어야 한다. 그러지 않으면 rename 커밋(전체의 약 5%) 중 약 30%에서 nd가 틀린다.
  2. 이 값은 "디렉터리 수"라는 이름과 의미가 다르다(같은 이름의 디렉터리가 합쳐진다). 해석할 때나 설명 가능성을 이야기할 때 그대로 "디렉터리 수"라고 부르면 안 된다.
  3. 최상위 경로가 루트인 rename(키가 `old => new`)은 홀드아웃에 없어서 검증하지 못했다.

### ns (수정된 서브시스템 수)
- **정의:** 각 파일 키의 첫 경로 구성요소 `key.split('/')[0]`의 고유 개수.
  - 루트 파일(CHANGES.txt, pom.xml 등)은 파일 하나하나가 별도 서브시스템이다. CHANGES.txt와 pom.xml이면 2가 된다.
  - 최상위 디렉터리를 넘는 rename은 `{src`, `F.java => sub` 같은 키를 만든다.
- **검증:**
  - 홀드아웃 210/210
  - 추가 5,000개를 tree-only로 검사해 4,748/4,748(rename 불가능한 커밋)
  - 최상위 디렉터리 간 rename 16/16
  - API 11/11
- **기각된 대안:** 루트 파일을 하나로 합치면 루트 파일이 여러 개인 커밋에서 0/23이다. 깨끗한 새 경로는 최상위 디렉터리 간 rename에서 2/16, `.java`만 세면 74%다.
- **결론:** 사용한다.
- **주의:** nd와 같은 rename 키 재구성이 필요하다. 실패 패턴(루트 파일 여러 개 약 0.5%, 최상위 간 rename 약 0.3%)은 드물지만 체계적이다.

### ent (변경 엔트로피)
- **정의:** 파일별 변경 줄 수 `m_i = additions_i + deletions_i`에 대한 Shannon 엔트로피(밑 2). `log2(nf)`로 **나누지 않는다**. m_i = 0인 파일은 건너뛴다. nf == 1이면 0이다.
- **검증:**
  - 홀드아웃 206/210(98.1%, 오차 < 1e-4)
  - binary 파일이 없는 커밋 206/206, binary 파일이 있는 커밋 0/4
  - rename 6/6
  - API 11/11
  - 전체 개발 데이터 기준 nf == 2인 행의 99.98%(14,751/14,754)가 정수 k에 대해 `H(k/T)`와 일치한다.
  - ent > log2(nf)인 행 0개, nf == 1인데 ent ≠ 0인 행 0개.
- **기각된 대안:** 정규화 `H/log2(nf)` 44%, `--no-renames` 95.2%.
- **결론:** 조건부로 사용한다.
- **주의:**
  1. 데이터셋에서 binary 파일의 가중치는 같은 커밋 안 **다른 파일의 줄 수**(또는 0)로 들어가 있다. 원본 추출기에서 이전 반복의 카운터가 남는 버그를 해시 순서로 돌린 결과로 보인다. 순서가 정해져 있지 않으므로 재현할 수 없다.
  2. 앱은 binary를 0으로 두는 위 정의를 따른다. 홀드아웃 기준 커밋의 약 1.9%에서 ent 오차가 생긴다(관측치: 0.16, 0.27, 1.0, 1.14).
  3. 확장자 없는 binary(스냅샷, 로그 파일)도 있어서, 확장자로 binary를 찾는 추정(약 0.5%)은 실제보다 낮다.
  4. ent를 쓰는 모델은 binary가 포함된 커밋에서 예측이 조금 흔들릴 수 있다. 모델 성능 비교 때 ent를 뺀 버전도 함께 확인하길 권한다.

## 3. 학습 범위 판정 (`in_training_scope`)

ApacheJIT은 다음 커밋만 남겼다(원본 `src/gumtree.py is_filtered()`). 이 범위를 벗어난 커밋에서는 예측을 신뢰할 수 없으므로 앱이 경고해야 한다.

- `.java` 파일을 하나 이상 건드린 커밋. 앱 구현에서는 rename의 이전 경로가 `.java`인 경우도 인정한다.
- 파일 수 100개 이하
- 변경 줄 수(`la + ld`) 10,000 이하
- 추가로, 파일이 0개인 커밋(머지 커밋 등)은 범위 밖으로 처리한다.

GitHub `files[]`는 한 커밋에 최대 300개까지만 준다. 100개 초과는 어차피 범위 밖이라 이 상한은 영향이 없다.

## 4. GitHub API 값과 git numstat은 같은가?

**같다(rename 감지를 켠 `git show --numstat -M` 기준).**

- API `files[]`가 있는 11개 커밋(파일 103개)에서 파일별 `(filename, additions, deletions)`가 git `-M` numstat과 103/103 일치했다.
- 그중 rename 2건(hbase 5e7e626e, ignite 7c1a29be)도 GitHub가 `status: renamed` 단일 항목으로 주고 줄 수도 같았다.
- 이 11개 커밋의 API `files[]`로 직접 계산한 6개 피처는 데이터셋과 11/11 일치했다.
- `--no-renames` numstat은 rename이 있는 커밋에서 API와 **다르다**(delete+add 두 항목이 된다).

**남은 위험(관측되지 않음):**
- 아주 큰 커밋이나 유사도가 경계선에 걸린 커밋에서 GitHub의 rename 감지가 git의 50% 기준과 다를 수 있다. 직접 비교한 rename은 2건뿐이다.
- GitHub `status: copied`와 C-quote되는 경로(비ASCII, 따옴표, 백슬래시)는 검증하지 못했다. 개발 커밋에는 C-quote 경로가 없었다.

## 5. 데이터셋에 ns > nd인 행이 있는 이유

- 개발 커밋 925개에서 ns > nd이다. Kamei의 원래 정의(디렉터리 = 전체 경로)라면 서브시스템 하나 안에 디렉터리가 최소 하나는 있으므로 불가능한 일이다.
- 원인은 ApacheJIT의 nd가 디렉터리의 **전체 경로가 아니라 바로 위 디렉터리 이름만** 세기 때문이다.
- 그래서 서로 다른 모듈(서브시스템) 아래에 같은 이름의 디렉터리가 있으면 하나로 합쳐진다. Java 프로젝트는 패키지 구조가 모듈마다 반복되므로 이런 일이 흔하다.
- 예: `hbase-client/.../hbase/filter/FilterList.java`와 `hbase-server/.../hbase/filter/TestFilterList....java`
  - 최상위 디렉터리가 둘이므로 ns = 2이다.
  - 둘 다 상위 디렉터리 이름이 `filter`이므로 nd = 1이다.
  - 데이터셋 커밋 05c1309b가 바로 이 경우다.
- 반대로 nd > nf, ns > nf인 행은 0개다. 이는 이 정의와 일관된다.
- 따라서 앱이 "올바른" Kamei 정의로 nd를 계산하면 오히려 학습 데이터와 어긋난다. ApacheJIT의 특이한 정의를 그대로 따라야 한다.

## 6. 자기 점검 결과

`python -I features.py`를 실행해 확인했다.
- 샘플 20개 커밋의 numstat(`-M`)을 API 형태로 바꿔 계산한 결과, 6개 피처 모두 20/20 일치했다.
- 실제 GitHub API `files[]` 11개도 11/11 일치했다.
