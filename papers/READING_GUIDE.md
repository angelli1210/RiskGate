# 논문 읽기 가이드 (커밋 위험도 앱용)

이 가이드는 논문 내용을 요약하지 않는다. 어디를 펴서 어떤 질문에 답할지만 적는다. 답은 직접 읽고 아래 메모 칸에 쓴다.

## 읽는 순서

| 언제 읽나 | 논문 | 파일 |
|---|---|---|
| 이번 주, 2a 전 | 1. ApacheJIT | `01_ApacheJIT_MSR2022.pdf` |
| 이번 주, 2b 전 | 2. LApredict | `02_LApredict_ISSTA2021.pdf` |
| 2주차, E1 전 | 3. McIntosh & Kamei | `03_McIntosh_Kamei_TSE2018.pdf` |
| 2주차, 보정 전 | 4. Shahini 보정 | `04_Shahini_Calibration_2025.pdf` |
| 4주차, 에이전트 전 | 5. Agentic Code Review | `05_Agentic_Code_Review_Vision_2026.pdf` |

- 같은 PDF가 Zotero 컬렉션 "SWE402 Data Mining"에 들어가 있다. NotebookLM에는 PDF 5개와 `NotebookLM_project_context.md`를 직접 올린다. 하이라이트는 Zotero에, 질문은 NotebookLM에 하면 된다. NotebookLM 답은 반드시 아래 표의 PDF 페이지에서 원문을 확인한다.
- 페이지 번호는 모두 PDF 뷰어의 페이지 순번이다. 2번 논문은 인쇄된 쪽 번호(427~438)와 다르니 주의한다.

## 읽는 법 (공통 3단계)

처음부터 끝까지 순서대로 읽지 않는다.

1. **훑기 (10분)**: 제목, 초록, 그림과 표 제목, 결론만 본다.
   - 머릿속 질문: "이 논문이 주장하는 한 문장은 뭐지?" 이 한 문장을 못 쓰면 다음 단계로 가지 않고 초록을 다시 읽는다.
2. **필요한 곳만 정독 (20~40분)**: 아래 각 논문 표의 위치만 읽는다. 머릿속 질문 3개를 계속 들고 있는다.
   - "내가 이걸 그대로 따라 할 수 있나?" (어떤 데이터를, 어떻게 나눠서, 무엇으로 쟀나)
   - "이게 내 앱의 어떤 결정을 바꾸나?"
   - "저자가 말하지 않은 약점은 뭐지?"
3. **메모 3줄 (5분)**: 덮고 나서 보지 않고 쓴다. 안 써지면 그 부분을 다시 본다.

팁
- Zotero 하이라이트 색을 3개로 고정한다. 노랑 = 내 앱에 쓸 것, 빨강 = 한계·약점, 파랑 = 모르는 용어.
- 막히는 문장은 그 문장만 복사해서 묻는다.
- NotebookLM 답은 반드시 PDF의 그 쪽을 펴서 원문을 확인한다.

## 이번 주 2편: 읽으면서 머릿속에 둘 생각

### 1번 ApacheJIT (30분)
관통하는 생각: "내가 쓸 데이터는 어떻게 만들어졌고, 어디를 믿으면 안 되나?"

| 순서 | 어디 | 머릿속에 둘 생각 |
|---|---|---|
| 1 | p.2, 3절 왼쪽 단 아래 (컬럼 목록) | "내 CSV 헤더와 똑같나? `fix`는 어디 있지?" CSV를 열어 놓고 대조한다 |
| 2 | p.2, "explanation … Kamei et al." 문장 | "정의는 여기 없구나. 2번 논문 Table 7에서 확인하자" 표시만 하고 넘어간다 |
| 3 | p.2~3, 4.1~4.2절 | "어떤 버그를 빼버렸지? 빠진 버그는 내 데이터에서 '깨끗한 커밋'으로 둔갑했겠네" |
| 4 | p.3~4, 4.3절 (SZZ와 필터 6개) | "이 필터는 진짜 버그를 놓치게 할까, 가짜 버그를 넣게 할까?" 필터 옆에 "놓침"/"가짜"를 적는다 |
| 5 | p.3, Table 2 | "프로젝트마다 버그 비율이 이렇게 다르면 임계값 하나로 괜찮을까?" (보정과 연결) |
| 6 | p.4, 4.4절 | "수집 마감 직전 커밋은 정말 깨끗한가, 아직 버그가 안 밝혀졌을 뿐인가?" (2019년 문제) |
| 7 | p.4, 5절 (한계) | "저자가 인정한 한계 중 내 보고서 비판적 평가에 쓸 것은?" |

다 읽고 답할 것: "이 데이터의 '버그 있음' 라벨은 어떻게 붙었고, 왜 100% 믿으면 안 되나?"

### 2번 LApredict (60분)
관통하는 생각: "복잡한 딥러닝이 정말 필요한가? 내 기준선은 무엇이어야 하나?"

| 순서 | 어디 | 머릿속에 둘 생각 |
|---|---|---|
| 1 | p.3~4, 3.1절 + Table 1 | "최근 데이터를 왜 잘랐지? 나도 2019년을 따로 봐야 하는 이유가 이거구나" |
| 2 | p.6 오른쪽 단 위, 3.3.2절 첫 부분 | "시간순으로 나눴나? 비율은? 내 2014/2016 경계와 비교하면?" |
| 3 | p.7, Table 5 + Finding 5 | "딥러닝이 이기는 프로젝트와 지는 프로젝트가 섞여 있나? '딥러닝이 낫다'는 어디까지 맞지?" |
| 4 | p.7~8, Figure 6 + Finding 6 | "오래된 데이터를 더 넣으면 좋아지나 나빠지나? 2003년부터 다 쓰는 게 맞나?" |
| 5 | p.8, Table 7 | 1번 논문 컬럼 목록을 옆에 펴고, 내 앱이 커밋 하나로 계산할 수 있는 피처에 동그라미 친다 |
| 6 | p.8~9, Figure 7 + Finding 8 | "la가 1등인 이유는? 이 순위를 어떤 데이터로 매겼지? (data leakage 문장)" |
| 7 | p.9~10, Table 8 + "AUC is calculated only based on the relative ranking" 문장 | "AUC는 순서만 본다. 확률 0.8이 진짜 80%인지는 AUC로 모른다 → 보정이 따로 필요하다" |

다 읽고 답할 것:
- "내 노트북의 첫 모델이 왜 'la 하나 + 로지스틱 회귀'여야 하나?"
- "AUC가 높아도 확률을 바로 믿으면 안 되는 이유는?"

3~5번 논문의 "머릿속 생각"은 그 주에 추가한다.

---

## 1. ApacheJIT

- 서지: Hossein Keshavarz, Meiyappan Nagappan. "ApacheJIT: A Large Dataset for Just-In-Time Defect Prediction." MSR '22 (19th International Conference on Mining Software Repositories), 2022. 파일 `01_ApacheJIT_MSR2022.pdf` (5쪽)
- 답할 질문: 피처 14개는 각각 무엇이고, 버그 라벨은 어떻게 붙였나?
- 예상 읽기 시간: 30분

| 순서 | 위치 | 여기서 볼 것 | 우리 프로젝트에서 쓰는 곳 |
|---|---|---|---|
| 1 | Section 3 "ApacheJIT Dataset & Usage", p.2 왼쪽 단 아래 | 데이터 컬럼 목록을 세어 보면 몇 개이고, 우리가 쓰는 la, ld, nf, nd, ns, ent, fix가 이 목록 어디에 있나? (fix가 목록에 있는지 직접 확인한다) | 2a 피처 정의 |
| 2 | Section 3 같은 쪽, "explanation of each metric is presented in Kamei et al. [12]" 문장, p.2 | 피처 정의를 이 논문이 직접 하지 않는다면, 정의는 어디서 확인해야 하나? (2번 논문 Table 7, 3번 논문 Table 2와 대조) | 2a 피처 정의 |
| 3 | Section 4.1 Bug Report Collection, 4.2 Fixing Commit Collection, p.2~3 | 어떤 JIRA 이슈만 남겼고, 한 이슈에 수정 커밋이 여러 개면 무엇을 골랐나? 그 선택이 FP와 FN 중 무엇을 늘린다고 했나? | 2a 라벨, 보고서 비판적 평가 |
| 4 | Section 4.3.1 Git Annotate, 4.3.2 Filtering (1)~(6), p.3~4 | SZZ로 후보를 찾은 뒤 어떤 필터 6개를 적용했나? fixcount 임계값을 원래 방법(upper MAD)에서 왜 바꿨나? | 2a 라벨 |
| 5 | Table 2, p.3 | 프로젝트마다 bug-inducing 비율이 얼마나 다른가? 전체 비율은? | 2a 클래스 불균형, 보정(기준 확률) |
| 6 | Section 4.4 Finding Clean Commits, p.4 | clean 커밋은 어떻게 정했고, 수집 기간의 시작일과 끝일은? 끝 무렵 커밋의 clean 라벨은 믿을 만한가? | 2b 시간 분할(test 2017~19), 보고서 |
| 7 | Section 5 Limitations, p.4 | 저자가 인정한 SZZ 한계와 "intrinsic bug" 범위 제한은 무엇인가? | 보고서 비판적 평가 |

- 건너뛰어도 되는 부분: Section 2 Related Work(p.1~2)는 다른 데이터셋 소개라서 넘긴다. 참고문헌(p.5)도 넘긴다.
- 모를 수 있는 용어
  - SZZ: 버그 수정 커밋에서 지워진 줄을 거슬러 올라가 그 줄을 마지막으로 바꾼 커밋을 "버그 유발"로 표시하는 알고리즘이다.
  - git annotate (blame): 파일의 각 줄을 마지막으로 수정한 커밋을 보여 주는 명령이다.
  - fixcount / MAD: 수정 커밋 하나가 연결된 버그 유발 커밋 수, 그리고 중앙값 기준 퍼짐 정도(Median Absolute Deviation)다. 의심 커밋을 거르는 임계값에 쓴다.
  - FP / FN 트레이드오프: clean을 버그로 잘못 붙이는 오류와 버그를 clean으로 놓치는 오류 중 어느 쪽을 감수할지의 선택이다.
- 메모
  - 이 논문이 한 말:
  - 우리 프로젝트에 쓰는 곳:
  - 동의 안 하거나 한계라고 본 점:

---

## 2. LApredict

- 서지: Zhengran Zeng, Yuqun Zhang, Haotian Zhang, Lingming Zhang. "Deep Just-in-Time Defect Prediction: How Far Are We?" ISSTA '21 (30th ACM SIGSOFT International Symposium on Software Testing and Analysis), 2021. 파일 `02_LApredict_ISSTA2021.pdf` (12쪽)
- 답할 질문: 왜 "추가된 줄 수(la) 하나 + 로지스틱 회귀"가 딥러닝(DeepJIT, CC2Vec)만큼 잘 맞히나? 데이터 분할은 어떻게 했나?
- 예상 읽기 시간: 60분

| 순서 | 위치 | 여기서 볼 것 | 우리 프로젝트에서 쓰는 곳 |
|---|---|---|---|
| 1 | Section 3.1 Dataset Collection, Table 1, p.3~4 | 라벨을 어떻게 붙였고, 최근 데이터를 왜, 무엇을 기준으로 잘라냈나? ("Median Defect Fix Delay" 열) | 2b 분할, test 2017~19 라벨 지연 |
| 2 | Section 3.3.2 RQ2 첫 부분, p.6 오른쪽 단 위 | 학습/테스트를 어떤 순서와 비율로 나눴고, 프로젝트별로 어느 기간을 썼나? | 2b 시간 분할 |
| 3 | Table 5, Finding 5, p.7 | DeepJIT·CC2Vec와 전통 방법(LR-JIT, DBN-JIT)의 AUC 차이는 프로젝트마다 일관된가? WP와 CP는 각각 무엇인가? | 2a 기준선 비교 |
| 4 | Figure 6, Finding 6, p.7~8 | 학습 데이터를 과거 쪽으로 더 늘리면 AUC가 좋아졌나? | 2b 학습 기간(≤2014) 선택 근거, E1 |
| 5 | Table 7 "Studied 14 basic change features", p.8 | 14개 피처의 이름과 한 줄 정의는? 1번 논문 컬럼 목록과 무엇이 다른가? | 2a 피처 정의 |
| 6 | Section 3.3.3 RQ3, Figure 7, Finding 8, p.8~9 | 피처 하나씩만 써서 AUC를 쟀을 때 la는 몇 등인가? 이 분석은 어떤 데이터 안에서 했고, 왜 그렇게 했나? (data leakage 문장) | 2a 피처 선택 |
| 7 | Section 3.3.4 RQ4, Table 8, p.9~10 | la 하나짜리 모델이 WP와 CP에서 AUC가 똑같이 나온 이유를 저자는 어떻게 설명하나? ("AUC is calculated only based on the relative ranking" 문장) | 보고서 비판적 평가, 보정(AUC는 확률 정확도를 안 본다) |

- 건너뛰어도 되는 부분: Section 2.2와 Figure 2(CC2Vec 구조, p.3), RQ1의 Grad-CAM 분석(Table 3, Figure 4, p.5~6), Table 9 시간 비교(p.10)는 넘긴다.
- 모를 수 있는 용어
  - AUC: 무작위로 고른 버그 커밋 하나가 clean 커밋 하나보다 높은 점수를 받을 확률이다. 순위만 보고 임계값이나 확률 크기는 보지 않는다.
  - WP / CP: within-project(같은 프로젝트 과거로 학습)와 cross-project(다른 프로젝트로 학습) 예측이다.
  - 검증 지연(verification latency): 버그가 나중에 발견되기 때문에 최근 커밋은 아직 clean으로 잘못 표시돼 있는 문제다. 논문에서는 "authentication latency issue"라고 썼다.
  - data leakage: 테스트 정보가 학습이나 모델 선택에 새어 들어가 성능이 부풀려지는 것이다.
- 메모
  - 이 논문이 한 말:
  - 우리 프로젝트에 쓰는 곳:
  - 동의 안 하거나 한계라고 본 점:

---

## 3. McIntosh & Kamei

- 서지: Shane McIntosh, Yasutaka Kamei. "Are Fix-Inducing Changes a Moving Target? A Longitudinal Case Study of Just-In-Time Defect Prediction." IEEE Transactions on Software Engineering 44(5), 2018. PDF는 2017년 저자 사전 공개본이다. 파일 `03_McIntosh_Kamei_TSE2018.pdf` (18쪽, 본문 15쪽)
- 답할 질문: 시간이 지나면 JIT 모델 성능이 왜, 얼마나 떨어지나? 어떻게 나눠서 측정했나?
- 예상 읽기 시간: 70분 (아래 표 범위만)

| 순서 | 위치 | 여기서 볼 것 | 우리 프로젝트에서 쓰는 곳 |
|---|---|---|---|
| 1 | Abstract, Section 1의 RQ1 Results, p.1 | 1년 뒤 AUC와 Brier가 각각 몇 퍼센트포인트 나빠졌다고 했나? | E1 가설 |
| 2 | Table 2 (속성 가족 분류), p.5 | 6개 가족(Size, Diffusion, History, Author/Reviewer Experience, Review) 중 우리 피처는 어디에 속하고, 우리가 안 쓰는 가족은 무엇인가? | 2a, 보고서 한계 |
| 3 | Section 3.2 DE4의 F6 "Period" 부분, Figure 3, p.7 | 기간을 몇 개월 단위로 잘랐고, 마지막 기간들을 왜 뺐나? (SZZ가 미래 데이터를 필요로 한다는 문장) | 2b, E1 기간 설계, test 2019 라벨 |
| 4 | Section 3.4 (MA1) Analyze Model Performance, p.8 | 왜 precision/recall 대신 AUC와 Brier를 썼나? 둘은 각각 무엇을 재나? | E1 지표, 보정 |
| 5 | Section 4 RQ1 Approach, Figure 4, p.8~9 | short-period 모델과 long-period 모델은 학습 데이터가 어떻게 다르고, 어느 기간에서 테스트하나? | E1 실험 설계 |
| 6 | Figure 5, Figure 6, RQ1 Results, p.9~11 | 히트맵의 행과 열은 무엇인가? 학습 시점에서 4기간(1년) 뒤 칸을 읽으면 성능이 얼마나 떨어지나? long-period가 항상 나았나? (OPENSTACK 문단) | E1 결과 비교 |
| 7 | Section 5 Practical Suggestions, Section 6.1 끝 "sensitive to the period length", p.14~15 | 재학습 주기를 얼마로 권했나? 기간 길이 선택이 결론에 주는 위협을 어떻게 다뤘나? | 보고서 비판적 평가, E1 |

- 건너뛰어도 되는 부분: Section 3.1.1 Gerrit 리뷰 절차(p.4), Section 3.3 모델 구성(spline 세부, p.7~8), RQ2·RQ3(Figure 7·8, p.11~14)은 피처 중요도 변화 이야기라서 E1 전에는 넘긴다. 시간이 남으면 RQ2 결과 첫 문단(p.11)만 본다.
- 모를 수 있는 용어
  - Brier score: 예측 확률과 실제 라벨(0/1)의 차이를 제곱해 평균한 값이다. 낮을수록 좋고, 확률이 잘 맞는지(calibration)를 본다.
  - short-period / long-period 모델: 한 기간 데이터만으로 학습한 모델과, 그 기간까지 쌓인 데이터 전부로 학습한 모델이다.
  - fix-inducing change: 나중에 수정 커밋을 불러온 변경이다. 1번 논문의 bug-inducing과 같은 뜻이다.
  - Wald χ² 중요도: 회귀 모델에서 피처 묶음이 설명력에 얼마나 기여하는지 재는 통계량이다(RQ2용).
- 메모
  - 이 논문이 한 말:
  - 우리 프로젝트에 쓰는 곳:
  - 동의 안 하거나 한계라고 본 점:

---

## 4. Shahini 보정

- 서지: Xhulja Shahini, Jone Bartel, Klaus Pohl. "On the calibration of Just-in-time Defect Prediction." arXiv:2504.12051, 2025. PDF에 학회 표기는 없다. 파일 `04_Shahini_Calibration_2025.pdf` (12쪽)
- 답할 질문: JIT 결함 예측 확률은 얼마나 틀어져 있고(ECE 등), 어떤 보정 방법을 썼고 효과는?
- 예상 읽기 시간: 50분

| 순서 | 위치 | 여기서 볼 것 | 우리 프로젝트에서 쓰는 곳 |
|---|---|---|---|
| 1 | Section I Introduction의 RQ1, RQ2 답, p.2 | 세 모델(DeepJIT, LApredict, CodeBERT4JIT)의 ECE는 각각 몇 %이고, 어떤 보정이 어디에 효과가 있었다고 미리 밝혔나? | 보정 목표 설정 |
| 2 | Section II-A Calibration metrics, p.3 | reliability diagram, ECE, MCE, Brier는 각각 어떻게 계산하나? equiwidth와 adaptive 구간 나누기는 무엇이 다른가? | 보정 평가 지표 |
| 3 | Section II-B Calibration methods, 식 (2)·(3), p.3~4 | Platt scaling과 Temperature scaling은 각각 파라미터가 몇 개인가? 보정 모델을 학습 데이터가 아닌 별도 세트로 맞춰야 하는 이유는? | 보정(validation 2015~16에서 맞추기) |
| 4 | Section III-B Subject Datasets, III-C Methodology, p.4~5 | 어떤 데이터셋을 썼고, 학습·보정·검증 세트를 시간 순으로 나눴나, 섞어서 나눴나? | 보고서 비판적 평가(우리 시간 분할과 비교) |
| 5 | Table II, Figure 2, Figure 3, p.7~8 | LApredict는 ECE가 낮은데 MCE가 높은 이유를 저자는 무엇으로 설명하나? 예측 확률이 어느 구간에 몰리고, recall은 얼마인가? | 보정, 임계값 선택 |
| 6 | Table I, Table III, Section IV-B RQ2, p.6~10 | Platt 적용 뒤 DeepJIT·CodeBERT4JIT의 ECE·Brier는 얼마나 바뀌었고, LApredict에서는 왜 거의 안 바뀌었나? | 보정 방법 선택 |
| 7 | Section V Discussion, p.10~11 | Platt가 결함 클래스 확률을 0.5 아래로 눌러 버린다면 임계값은 어떻게 해야 한다고 했나? 구간 수(B=15/50) 선택은 결과를 어떻게 바꾸나? | 임계값을 validation에서 고르기, 회색지대 경계 |

- 건너뛰어도 되는 부분: III-E3 통계 검정 절차(p.6)는 결과만 보고 넘긴다. Section VII Related Work(p.11) 중 rejection·conformal prediction 문단은 Jev 회색지대 설계와 닿아 있으니 여유가 있으면 읽는다.
- 모를 수 있는 용어
  - ECE (Expected Calibration Error): 확률을 구간으로 나눠 각 구간의 "평균 예측 확률"과 "실제 정답 비율"의 차이를 가중 평균한 값이다.
  - MCE (Maximum Calibration Error): 위 차이 중 가장 큰 구간의 값이다.
  - Platt scaling: 모델 출력(logit)에 로지스틱 회귀를 한 번 더 맞춰 확률을 다시 매기는 사후 보정이다.
  - Temperature scaling: logit을 하나의 값 T로 나눠 확률 분포를 펴거나 좁히는 사후 보정이다.
- 메모
  - 이 논문이 한 말:
  - 우리 프로젝트에 쓰는 곳:
  - 동의 안 하거나 한계라고 본 점:

---

## 5. Agentic Code Review 비전

- 서지: Hüseyin Özgür Kamali, Erdem Tuna, Vahid Haratian, Eray Tüzün. "Rethinking Code Review in the Age of AI: A Vision for Agentic Code Review." arXiv:2605.17548v2, 2026. PDF에 학회 표기는 없다. 파일 `05_Agentic_Code_Review_Vision_2026.pdf` (45쪽, 본문 31쪽)
- 답할 질문: 제안하는 agentic code review 구조는 무엇이고, JIT 위험도·RAG·사람 게이트는 어디에 나오나? 평가는 있나?
- 예상 읽기 시간: 60분 (아래 표 범위만)

| 순서 | 위치 | 여기서 볼 것 | 우리 프로젝트에서 쓰는 곳 |
|---|---|---|---|
| 1 | Abstract, Section 1 마지막 두 문단 ("three conceptual contributions"), p.1~2 | 이 논문의 기여는 실험인가, 개념 제안인가? 이것이 인용할 때 어떤 제약이 되나? | 보고서 비판적 평가 |
| 2 | Section 4 도입 문단, 4.1 Overview, Figure 2, p.11~13 | 5단계는 무엇이고, Figure 2 범례의 "Human Control Points"는 어느 단계에 있나? HITL quality gate를 왜 둔다고 했나? | 에이전트 전체 구조, 사람 승인(웹 우선, 텔레그램 보조) |
| 3 | Section 4.2.2 Issue Linking, p.14 | RAG는 무엇을 검색하는 데 쓰나? 검색 방식(hybrid, re-ranking)과 relevance threshold를 못 넘으면 어떻게 하나? 코드 리뷰 지침 검색에도 쓰나? | 에이전트 RAG(리뷰 지침 검색) |
| 4 | Section 4.2.3 Automated Code Review 마지막 문단, p.15 | 에이전트 지적을 "판정"이 아니라 어떤 형태로 내놓으라고 했나? | 에이전트 출력 형식 |
| 5 | Section 4.3 도입, 4.3.2 Bug Proneness Analysis, p.16~17 | 위험 점수는 어떤 신호로 계산하나? 이유와 불확실성을 어떻게 보고하라고 했나? 어떤 JIT 모델을 인용하고, 확률 보정이나 임계값 이야기는 있나? | JIT 위험도 연결, 보정 |
| 6 | Section 4.3.5 Summary Generation(p.18~19), 5.1.1 끝 문단(p.24) | claim과 evidence를 어떻게 짝지으라고 했나? 위험 평가가 사람 검증을 건너뛰면 안 된다는 문장은 어디인가? | 규칙 게이트, 사람 게이트 |
| 7 | 5.1.4 Evaluating the AI Agents(p.25), 5.2.4 Dynamic Risk-Based Review Routing(p.29), 5.3.5 Evaluation Metrics(p.31) | 제안 프레임워크를 직접 평가했나? LLM-as-a-Judge가 개발자 라벨과 얼마나 일치했다고 인용하나? 위험도 기반 라우팅에서 오분류의 위험은 무엇인가? | Jev 회색지대 판정기의 한계, 규칙 게이트, 보고서 |

- 건너뛰어도 되는 부분: Section 2 코드 리뷰 역사(p.3~6), Section 3 전통 리뷰의 문제(p.6~11), 4.4 Reviewer Selection(p.19~20), 4.5.4~4.5.5 Toxicity·Usefulness(p.21~22), 참고문헌(p.32~45)은 넘긴다.
- 모를 수 있는 용어
  - HITL (human-in-the-loop) quality gate: 자동 단계 사이에 사람이 반드시 확인하고 승인해야 넘어가는 지점이다.
  - RAG (Retrieval-Augmented Generation): LLM이 답하기 전에 외부 문서를 검색해 붙여 넣고 그 내용을 근거로 생성하는 방식이다.
  - CIA (Change Impact Analysis): 변경이 다른 모듈에 어떤 파급을 주는지 분석하는 것이다.
  - automation bias: 사람이 자동화 결과를 검토 없이 그대로 믿어 버리는 경향이다(5.1.8, p.26).
- 메모
  - 이 논문이 한 말:
  - 우리 프로젝트에 쓰는 곳:
  - 동의 안 하거나 한계라고 본 점:

---

## 다섯 편을 다 읽은 뒤 확인할 연결 질문

- 1·2·3번은 모두 최근 커밋의 라벨을 의심한다. 우리 test 기간(2017~19), 특히 2019년 라벨은 얼마나 믿을 수 있나?
- 2·3번은 시간 순으로 나눴고 4번은 섞어서 나눴다. 4번의 보정 결과를 우리 시간 분할에 그대로 옮겨도 되나?
- 5번의 위험도 에이전트에는 보정된 확률이나 임계값 이야기가 있나? 없다면 우리 설계가 무엇을 더한 것인가?
