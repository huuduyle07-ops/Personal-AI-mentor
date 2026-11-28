# EXOSELF — Tools, Machine Learning & Mathematical Design

| Thuộc tính | Giá trị |
|---|---|
| Version | v0.2.0-draft |
| Ngày | 2026-11-27 |
| Status | PROPOSED / HYPOTHESIS — chưa train, chưa benchmark |
| Companion | `EXOSELF_IDEAS_v0.2.md` |
| Predecessor | `EXOSELF_DESIGN_DRAFT.md` v0.1.0 |
| Scope | Single-user, local-first research prototype; học tập trước |

## 0. Design constraints

Mục đích là kiểm chứng các giả thuyết về năng lực, hành vi, môi trường và mục tiêu, không xây dựng mô hình chấm điểm con người. Quyền tự chủ, consent, quyền dừng và privacy là hard constraints. Dữ liệu quan sát không phải ground truth về nhận thức. Mọi ngưỡng và hệ số trong ví dụ là minh họa.

Các thành phần PAAI được báo cáo trước: Discord, SQLite, KST scheduler, check-ins, recovery có approval, verification và RuleRouter (`RULE`, `CLARIFY`, `LLM`, `DEFER`), Ollama tùy chọn. Chưa audit repository hiện tại. Benchmark router trước đây trên dữ liệu synthetic chỉ kiểm tra routing, không phải bằng chứng về hiệu quả can thiệp. Không dùng kết quả cũ để đánh giá các model dưới đây.

## 1. Toolchain đề xuất

| Layer | Công cụ / thuật toán | Vai trò |
|---|---|---|
| Runtime | Python, uv, SQLite, discord.py, zoneinfo | Tái sử dụng PAAI nếu audit xác nhận; chạy CPU, KST |
| Data | pandas, NumPy, scikit-learn | Feature extraction, preprocessing, baseline, pipeline |
| Tabular ML | Logistic Regression, Ridge, Random Forest, XGBoost | Classification, regression, discrete hazard |
| Statistics | SciPy, statsmodels; lifelines/scikit-survival tùy chọn | Uncertainty, GAM/spline, survival, time-series |
| Mastery | BKT đơn giản, graph adjacency/SQLite; IRT về sau | Knowledge tracing và prerequisite |
| Drift | Rolling stats, EWMA, CUSUM; ruptures tùy chọn | Theo dõi thay đổi dài hạn |
| Optimization | Rule enumeration trước; OR-Tools tùy chọn | Kế hoạch có hard constraints |
| LLM | Ollama hoặc provider tùy chọn, structured output | Hiểu goal, giải thích, đề xuất; không tự xác nhận evidence |
| Vision (optional) | OpenCV, PyTorch/torchvision, OCR, pretrained CNN/ViT/VLM | Artifact extraction, frame sampling; không bắt buộc camera |
| Sequence DL (research) | PyTorch GRU/LSTM, Mamba nếu có môi trường phù hợp | Chỉ benchmark sau khi tabular baseline đủ tốt |
| Testing | pytest, time-split scripts, versioned config, experiment registry | Reproducibility, consent, leakage, failure mode |

Chưa pin version hoặc yêu cầu GPU. Kiểm tra compatibility với uv và Windows trước khi chọn library; ưu tiên chạy CPU với RAM hạn chế. Không cài tất cả từ đầu. Không yêu cầu background worker hoặc microservice mới; dùng lịch hiện tại và batch update nhỏ nếu phù hợp.

## 2. ML tasks và phân quyền

| ID | Task / Target | Baseline | Candidate | Khi dự đoán |
|---|---|---|---|---|
| T01 | P(unplanned drift trong 30 phút) | Rule, logistic | XGBoost classifier | Trong phiên |
| T02 | State labels riêng: nghỉ chủ động, drift, fatigue self-report | Rules | Multi-label logistic/XGBoost | Trong phiên |
| T03 | Mức phù hợp nhận hỗ trợ | Quiet-hours rule | Logistic/XGBoost | Trước delivery |
| T04 | Incremental effect của action | No-action/fixed timing | Randomized trial, simple treatment-effect model | Trước action, sau khi có bằng chứng |
| T05 | Mastery per skill | Last verified, beta/BKT | BKT/IRT | Trước plan, sau quiz |
| T06 | P(hoàn thành task theo tiêu chí) | Empirical success | Logistic/XGBoost | Trước plan |
| T07 | Time to first sustained drift | Empirical/Kaplan–Meier | Discrete hazard, Cox/AFT | Trước/giữa phiên |
| T08 | Delayed learning gain / transfer | Mean, Ridge | GAM/XGBoost regressor | Sau phiên, trước delayed test |
| T09 | Artifact / activity extraction | Self-report, manual | OCR/CNN/ViT/VLM | Tùy chọn trong/sau phiên |
| T10 | Context-dependent performance | Stratified summary | GAM, piecewise, XGBoost | Trước/giữa phiên |
| T11 | End-of-horizon progress | Deterministic scenarios | Time-series, regression | Weekly/monthly review |
| T12 | Habit persistence / change point | Rolling statistics | Survival, change-point detection | Longitudinal review |

Không dùng một multiclass label cho các trạng thái có thể đồng thời tồn tại (focused và fatigued). T01–T03 là prediction, T04 là causal question. Policy chỉ chọn action từ tập được phép, không tối ưu compliance. RuleRouter chọn cơ chế thực thi, không phải policy hành vi.

## 3. Shared data contract

### 3.1 Entities / fields (logical schema)

| Entity | Trường chính |
|---|---|
| `goal_version` | goal_id, version, endorsed_at, objective, unit, target, deadline, acceptance_floor nullable, trigger, status, approval_ref |
| `consent_version` | consent_id, scopes, topics, allowed_actions/channels, quiet_hours, retention, expires_at, revoked_at |
| `task_spec` | task_id, goal_version, skill_ids, prerequisites, difficulty_source, independent_criteria, plan_wall_minutes, plan_active_minutes |
| `session` | session_id, task_id, started_at, ended_at, end_reason, environment_label, optional self_report, consent_version |
| `event` | event_id, session_id, event_time, available_at, source, schema_version, payload_minimal, confidence nullable, missing_reason, retention_until |
| `assessment` | assessment_id, skill/item/version, phase PRE/POST/DELAYED/TRANSFER, result, independent, hint_count, scored_at, evidence_ref |
| `feature_snapshot` | snapshot_id, as_of, task/session, feature_version, values, missing_mask, source_event_ids, goal_version |
| `decision` | decision_id, snapshot_id, candidate_actions, model_version, uncertainty, policy_reason, selected_action, consent_version, trial_arm nullable |
| `outcome` | decision/session ref, horizon, verified_progress, self_report, burden, override, missing_reason, available_at |

Timestamps timezone-aware; lưu UTC và render KST, kiểm tra restart/dedup. `event_time` khác `available_at`: mô hình chỉ đọc thông tin đã có tại as_of. Dữ liệu muộn, không trả lời, thiếu consent, không quan sát được, lỗi sensor phải được phân biệt; null không phải 0. Goal/consent phải được version. Raw events không tự biến thành labels.

### 3.2 Feature families

| Family | Ví dụ |
|---|---|
| Absolute | sleep_hours tự báo cáo, elapsed minutes, app-category duration nếu opt-in |
| Relative | deviation from personal baseline theo task/time/environment |
| Temporal | lag, rolling windows 15m/60m/24h/7d, session switches, time since break |
| Intent | active goal version, planned activity, planned vs actual, deadline slack |
| Capability | prerequisite evidence, item difficulty, independent accuracy, hint dependency |
| Environment | self-selected HOME/LIBRARY/CAFE/OTHER/UNKNOWN; perceived noise/social presence tùy chọn |
| Quality | verified progress, artifact features, pretest, delayed test label (không làm feature trước khi có) |
| Intervention | last action, recent burden, quiet hours, user-declared receptivity |
| Uncertainty | missing flags, sample count, recency, source confidence |

Phân biệt `available_at` của feature và label; mọi rolling window trailing, không nhìn tương lai. Cùng định nghĩa time window khi so sánh cá nhân; thiết bị foreground không chứng minh hoạt động nhận thức. Không mặc định lưu tên app riêng tư, URL, screenshot, nội dung chat, category tình dục hoặc raw GPS. Người dùng có thể không cung cấp giấc ngủ/địa điểm. Không dùng khuôn mặt/gaze để gán năng lực hoặc ý chí.

## 4. B09 — Personal Behavioral Modeling

### 4.1 Baselines cá nhân

Với feature $x_t$, ước lượng lịch sử cùng bối cảnh $c$ chỉ từ dữ liệu trước $t$:

$$z_t=\frac{x_t-\hat\mu_{u,c,t^-}}{\hat\sigma_{u,c,t^-}+\epsilon}.$$

`u` là người dùng, `c` là task, giờ/ngày, môi trường nếu đủ mẫu. Có thể dùng median/MAD cho phân phối lệch: $z_{robust}=(x-\mathrm{median})/(1.4826\,MAD+\epsilon)$. Khi ít mẫu hoặc variance gần 0, fallback baseline rộng hơn hoặc UNKNOWN; không xem z-score là bằng chứng bệnh lý. EWMA cập nhật observed baseline:

$$m_t=\alpha x_t+(1-\alpha)m_{t-1},\quad 0<\alpha\le1.$$

Desired baseline $d_t$ do người dùng xác nhận, không update bằng EWMA. Deviation có thể là $x_t-d_t$ khi cùng đơn vị và chiều mục tiêu. Giá trị lớn không mặc nhiên xấu; ngữ cảnh quyết định. Baseline phải có số mẫu và version, có khả năng phát hiện thay đổi nhưng không mặc định học theo mọi hành vi mới.

### 4.2 Classification

Logistic baseline:

$$p(y=1\mid x)=\sigma(w^Tx+b),\qquad\sigma(z)=1/(1+e^{-z}).$$

Binary cross-entropy: $L=-\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]$ (có thể thêm regularization). T01 label là drift được xác nhận/định nghĩa trước trong horizon, không phải đơn giản `game_minutes > 30`. T02 tách labels nếu có evidence; T03 đo suitability qua availability và phản hồi tự nguyện, không đo điểm dễ bị thao túng.

XGBoost cộng các cây $f_k$ vào logit:

$$\hat p_i=\sigma\left(\sum_{k=1}^K f_k(x_i)\right),\quad \mathcal L=\sum_i\ell(y_i,\hat p_i)+\sum_k\Omega(f_k).$$

$\Omega=\gamma T+\frac12\lambda\|w\|^2$ là một dạng tree penalty (có thể có L1). Tree tự học split thresholds từ dữ liệu, không thay đổi hard threshold người dùng. Tune depth, min_child_weight, learning rate, regularization và early stopping trên validation theo thời gian; không tune test. Calibration phải đánh giá riêng, không giả định predict_proba là xác suất đã hiệu chỉnh.

### 4.3 Temporal DL chỉ khi cần

XGBoost không tự biết thứ tự event ngoài features. Dùng lag, duration, longest streak, transitions, rolling slope trước. Nếu sequence vẫn mang thông tin bổ sung: GRU/LSTM/Mamba nhận $X\in\mathbb R^{B\times L\times F}$ và mask/delta-time; head dự đoán cùng target và horizon với baseline. So sánh trên cùng split, resource budget và feature availability. Không dùng distillation/GRPO để thay thế việc thu ground truth. Với single-user ít dữ liệu, overfit và leakage là rủi ro lớn.

## 5. B10 — Knowledge & Capability

### 5.1 Knowledge Graph và BKT

Graph $G=(V,E)$: node là skill cụ thể, edge là prerequisite có nguồn và độ tin cậy. Ví dụ basic algebra → functions → derivatives; matrices → eigenvectors. Không coi toàn bộ kiến thức là DAG hoàn hảo; dùng graph nhỏ được review, tránh tự sinh quan hệ không kiểm chứng từ LLM.

Bayesian Knowledge Tracing (BKT) với latent mastery $L_t\in\{0,1\}$, guess $g$, slip $s$, learning transition $\tau$, prior $p=P(L_t=1)$:

$$P(L_t=1\mid correct)=\frac{p(1-s)}{p(1-s)+(1-p)g}$$

$$P(L_t=1\mid incorrect)=\frac{ps}{ps+(1-p)(1-g)}$$

Sau quan sát và cơ hội học:

$$p_{t+1}=p_{post}+(1-p_{post})\tau.$$

Ví dụ prior 0.4, guess 0.2, slip 0.1: trả lời đúng cập nhật posterior 0.75; nếu $\tau=0.1$ thì next prior 0.775. Đây là số giả định, không phải điểm năng lực thật. Không áp dụng learning transition chỉ vì thời gian trôi qua; BKT cổ điển giả định mastery nhị phân và thường không có forgetting; mở rộng chỉ khi có evidence. Hints, bài làm có trợ giúp và multi-skill items cần phân loại; đừng tính là bằng chứng độc lập ngang nhau.

IRT Rasch (giai đoạn sau, cần nhiều item/response): $P(correct)=\sigma(\theta_u-b_i)$, với ability và item difficulty. Không fit cả ability và difficulty tự do từ vài câu của một người; dùng item được hiệu chuẩn hoặc giữ simple rubric. UNKNOWN nếu prerequisite chưa được xác minh.

### 5.2 Task success và plan feasibility

Target $Y=1$ nếu đạt tiêu chí độc lập đã đăng ký trong task. Logistic/XGBoost dự đoán $P(Y=1\mid x_{pre})$ từ feature có trước khi bắt đầu; không dùng bài làm cuối phiên để dự báo trước phiên.

Kế hoạch có block $d_i$, break $r_i$, overhead $o$:

$$\sum_i d_i+\sum_i r_i+o\le B_{wall}.$$

Ví dụ $B_{wall}=60$: 20 + 5 + 20 + 5 + 10 = 60 phút. Active time tối đa 50 phút. Feasibility rule kiểm prerequisite, lịch, user-approved constraints và uncertainty. Sau khi đủ dữ liệu, có thể so sánh các plan theo expected verified progress, cost và user-selected preferences; không nhân mastery probability với focus probability nếu chưa có giả định độc lập hợp lý.

Progressive challenge: đề xuất thử tăng nhỏ khi người dùng muốn, kết quả gần đây đủ tốt, không có burden quá mức. Không tự tăng/giảm goal hoặc xem dự báo là giới hạn vĩnh viễn.

## 6. B10 — Sustainable Attention (Survival Analysis)

Định nghĩa event: lần đầu mất tham gia có chất lượng theo tiêu chí được xác nhận, không phải rời bàn bất kỳ. Time origin là lúc bắt đầu task. Nếu phiên hoàn thành khi vẫn tập trung, ghi censored; nếu có nghỉ/công việc phát sinh, ghi reason và xem xét competing risks/informative censoring. Không giả định mọi censor độc lập. Nếu chỉ biết drift xảy ra giữa hai check-ins thì interval-censored hoặc discretize phù hợp.

$$S(t\mid x)=P(T>t\mid x).$$

Kaplan–Meier baseline: $\hat S(t)=\prod_{t_j\le t}(1-d_j/n_j)$, $d_j$ events, $n_j$ at risk. Khi dữ liệu ít, chỉ mô tả theo task nếu đủ mẫu; không extrapolate beyond support.

Discrete hazard (logistic hoặc XGBoost):

$$h_j=P(T\in(t_{j-1},t_j]\mid T>t_{j-1},x_j),\quad S(t_k)=\prod_{j=1}^k(1-h_j).$$

Mỗi phiên tạo rows cho intervals at risk, label 1 ở interval event, 0 ở interval đã quan sát không event; censor không được gán event. Tránh xem các rows là phiên độc lập. Features time-varying chỉ dùng thông tin trước interval; khi dự báo tại thời điểm lập kế hoạch phải dùng features hiện có hoặc scenario, không sử dụng telemetry tương lai.

Ngưỡng gợi ý $t^*=\max\{t:S(t\mid x)\ge q\}$ trong horizon được hỗ trợ, với $q$ là mức tin cậy đề xuất cần review. Nếu $S(20)$ còn cao nhưng chưa có dữ liệu dài hơn, báo chưa biết; không tự suy ra đúng 20 phút. Metrics: time-dependent Brier score/calibration, C-index nếu phù hợp, và coverage của prediction; so sánh với empirical baseline.

## 7. B10 — Learning Quality & multimodal perception

### 7.1 Target

$$G_H=S_{delayed,H}-S_{pre}.$$

Điểm cùng thang, item tương đương difficulty, kiểm soát practice effect, prior knowledge, ceiling/floor, các lần ôn xen giữa, và missing delayed tests. Immediate score là performance; delayed gain và transfer là proxy learning, không phải đo trực tiếp toàn bộ hiểu biết. Có thể model $S_{delayed}$ với pretest làm covariate thay vì gain; benchmark cả hai, chú ý regression to mean. T08 predict sau phiên trước khi delayed label có; model pre-plan khác feature set. Không gọi gain là causal effect của phiên nếu chưa có thiết kế đối chứng.

### 7.2 Regression

OLS: $\hat y=\beta_0+x^T\beta$, minimize $\sum_i(y_i-\hat y_i)^2$. Ridge thêm $\lambda\|\beta\|_2^2$ (không phạt intercept); chuẩn hóa numeric feature bằng train-only pipeline. GAM: $\hat y=\beta_0+\sum_j f_j(x_j)$; thêm tương tác task×environment nếu có đủ dữ liệu. XGBoost regressor học phi tuyến, benchmark với mean/last history và Ridge. Dự báo ngoài phạm vi score cần xử lý có chủ đích; không hiểu hệ số là causal effects. MAE, RMSE, R² held-out (có thể âm), interval coverage; report từng task nếu đủ mẫu.

### 7.3 Visual feature extraction (optional)

Video bàn/vở tự nguyện hoặc ưu tiên ảnh artifact theo mốc. Pipeline:

```mermaid
flowchart LR
    A[Opt-in artifact or video] --> B[Frame sample / crop / redact]
    B --> C[OCR / frozen CNN or ViT / selective VLM]
    C --> D[Timestamped structured features with confidence]
    D --> F[Feature fusion]
    E[Quiz and session statistics] --> F
    F --> R[Ridge / GAM / XGBoost]
    R --> V[Delayed verification]
```

Candidate features: page change, observed writing intervals, attempted steps, revisions, artifact completeness, verified answer correctness. Frame-level CNN/ViT không tự nắm sequence; cần timestamp và aggregation; missing between sampled frames phải ghi uncertainty. Không suy ra không học khi không viết hoặc không nhìn vào sách. Không dùng facial analysis/gaze để đo hiểu bài, động lực hoặc phẩm chất.

Nếu encoder frozen trả vector $v\in\mathbb R^{128}$, structured $s\in\mathbb R^{16}$, fusion $z=[v;s]\in\mathbb R^{144}$, head `nn.Linear(144, 1)` là affine regression trên features. Với ít session, ưu tiên khoảng 10–20 structured features được review hơn embedding lớn; số chiều và frame rate là tham số nghiên cứu, không phải yêu cầu cố định. Có thể dùng Ridge trên vector frozen; không cần train VLM từ đầu.

Visual extractor cần ground truth manual annotation của artifact/hoạt động, precision/recall, confidence, schema validation và abstain. LLM/VLM output không được tự dùng làm ground truth. Crop/remove private content; opt-in theo phiên, có pause/delete, không ghi người xung quanh chưa consent, không upload mặc định. Xóa raw video theo policy; có khả năng xóa derived data. Nếu chạy local không đủ RAM, dùng ảnh nhỏ/manual hoặc bỏ vision, không mặc định gửi cloud.

## 8. B11 — Environment Modeling

Giả thuyết baseline parabol trong một khoảng phiên hữu hạn:

$$Q(t\mid c)=a_c t^2+b_c t+d_c,\quad a_c<0.$$

$Q$ phải là performance proxy có định nghĩa quan sát được theo block; delayed gain không có nhãn từng phút. $Q'(t)=2a_ct+b_c$, $t_{peak}=-b_c/(2a_c)$ nếu nằm trong horizon. Nếu $Q(t)=q$ có nghiệm trên nhánh giảm sau peak, đó chỉ là candidate decision point. Ví dụ minh họa $Q(t)=90-0.035(t-30)^2$ và threshold 65 cho $t\approx56.7$ phút; không phải kết quả fitted hoặc ngưỡng bắt buộc. Không extrapolate ngoài horizon hoặc giả định luôn có peak.

Thay bằng spline/GAM, piecewise regression hoặc XGBoost nếu dữ liệu cho thấy warm-up, gián đoạn và phục hồi không đối xứng. Include `task`, `environment`, elapsed time, break, sleep (optional), prior mastery. Compare model có/không environment. Self-selection bias: người dùng có thể chọn thư viện vào ngày có deadline; dự đoán được không đồng nghĩa môi trường gây hiệu quả. Nếu muốn causal claim, thử counterbalanced sessions tự nguyện với task tương đương, ghi carryover và giới hạn N=1.

## 9. Intervention policy — B04/B08, B09/B11 estimates

JITAI là framework xác định decision point, tailoring variables, intervention options, proximal outcome và decision rules. Exoself không cần nhắn mỗi khi hazard tăng. Khi focus cao, quiet hours, đang nghỉ/đã xong, thiếu consent, hoặc mất kết nối: NO_ACTION, hoặc CLARIFY tại thời điểm được cho phép.

Causal target cho low-risk action $a$:

$$\Delta U(x,a)=E[Y(a)-Y(0)\mid X=x].$$

$Y(a)$ và $Y(0)$ là potential outcomes, không thể đồng thời quan sát cùng một decision. Observational XGBoost dự đoán outcome không tự nhận dạng hiệu ứng causal. Giai đoạn đầu dùng rules; sau đó micro-randomized trial tự nguyện tại decision points đủ điều kiện, randomize giữa no-action và hỗ trợ nhẹ, ghi probability assignment, action delivery, availability, burden, proximal outcome, carryover. Không thử nghiệm shame, ép buộc, nội dung nhạy cảm hoặc escalation. Không ngẫu nhiên hóa nghĩa vụ nhắc việc bắt buộc; tôn trọng opt-out. N=1 cho evidence cá nhân, không khái quát quần thể.

$$a^*=\arg\max_{a\in A_{allowed}(x)}[\Delta U(x,a)-\lambda C(x,a)].$$

$C$ là burden/gián đoạn, $\lambda$ là lựa chọn cần review; $\Delta U$ dựa trên verified progress/user-defined benefit, không phải acceptance/click. Khi bất định lớn, prefer silence hoặc rule fallback. Hard constraints không được chuyển thành penalty mềm. Không được tối ưu thời điểm dễ bị thao túng.

```python
# Pseudocode only
if paused or revoked or not eligible or quiet_hours:
    return NO_ACTION
if insufficient_evidence:
    return NO_ACTION  # or permitted clarification at a later point
allowed = filter_by_consent_and_cooldown(candidates)
action = choose_rule_or_validated_policy(allowed | {NO_ACTION})
proposal = render_and_validate(action, evidence)
return deliver_only_if_consent_still_valid(proposal)
```

Plan mutation luôn yêu cầu explicit approval. Ghi reason codes, model/consent version; không tự tăng challenge level do người dùng từ chối.

## 10. B12 — Longitudinal goal, acceptance and habit

### 10.1 Forecast và nghĩa vụ

Tách gross income, net income và savings. Với goal tiết kiệm, balance $A_t=A_{t-1}+I_t-O_t$; $I$ là inflows, $O$ là outflows, không double count transfers hoặc thuế đã tính vào net. Forecast deterministic theo scenario trước:

$$\hat A_T=A_t+\sum_{k=t+1}^{T}(\hat I_k-\hat O_k).$$

Dùng low/base/high scenarios, sau mới xét regression/time-series (naive, seasonal naive nếu đủ cycle, ETS/ARIMA tùy dữ liệu) và interval calibration. Obligations: deadline và amount do người dùng xác nhận, reminder deterministic, status paid/unpaid/unknown; không suy đoán thuế hoặc tự thanh toán. Ví dụ 40.000 × 365 = 14.600.000 đồng, chỉ là arithmetic, không giả định bỏ cà phê giữ được toàn bộ tiền.

### 10.2 Drift và PID-inspired features

Định nghĩa target trajectory $G_t$ có version, actual $A_t$ cùng unit. Với mục tiêu càng cao càng tốt:

$$e_t=G_t-A_t,\quad I_t^{err}=\sum_{k=1}^{t}e_k\Delta t_k,\quad D_t=\frac{e_t-e_{t-1}}{\Delta t_t}.$$

Integral đo mức shortfall kéo dài (đơn vị outcome×time), không phải khoản tiền thất thoát độc lập; không cộng cả cumulative balance gaps rồi gọi là số tiền mất. Có thể dùng rolling/leaky integral $I_t=\rho I_{t-1}+e_t\Delta t_t$ với cap và reset/segmentation khi goal version đổi. D dùng smoothing và không chia cho 0. PID chỉ là feature/cảnh báo, không phải controller áp lực.

Forecast gap $G_T-\hat A_T$, trend, uncertainty và obligation status là inputs. Không âm thầm hạ goal. Nếu forecast giảm do biến cố hoặc mục tiêu đổi, phân biệt revised intent với drift; reset baseline so sánh khi appropriate, giữ provenance nếu user cho phép.

### 10.3 Acceptance floor và readiness

Goal target $g_v$, acceptance floor $a_v$ (nullable), intervention trigger $\delta_v$ và capability estimate distribution là các biến khác nhau. $a_v$ chỉ thay đổi khi user xác nhận. Không suy ra từ lịch sử compliance. Readiness có thể dùng self-report ordinal hoặc Bayesian estimate như hypothesis, nhưng không gộp với mức độ hài lòng, không dùng để gây áp lực. Cold start: không ước lượng readiness nếu chưa có dữ liệu; hỏi khi phù hợp.

Nếu muốn model xác suất user **tự xác nhận muốn xem lại mục tiêu** dưới điều kiện cụ thể, Beta–Bernoulli có thể là baseline: prior $\mathrm{Beta}(\alpha,\beta)$, posterior $\mathrm{Beta}(\alpha+n_{yes},\beta+n_{no})$. Chỉ với các response tự nguyện, cùng context/định nghĩa, không coi missing là no; posterior không phải acceptance threshold hay lý do can thiệp mạnh hơn. Đây là nghiên cứu tùy chọn, không cần MVP.

### 10.4 Change points và persistence

Rolling mean/EWMA, CUSUM một phía trên standardized residual $z_t$:

$$C_t^+=\max(0,C_{t-1}^++z_t-k).$$

Nếu $C_t^+>h$, flag để review (k,h tune theo baseline, không có universal threshold). Có thể theo dõi cả chiều âm. Dùng PELT offline khi cần phân tích lịch sử, không dùng kết quả nhìn tương lai làm feature online. Phân biệt seasonality, missing data, schedule change và concept drift. Habit survival chỉ khi có definition của recurrence/cessation, time origin, risk set và censoring rõ ràng; không coi streak đứt là thất bại đạo đức. Measure persistence ở 7/30/90 ngày, ghi goal revision, rest và opportunity.

### 10.5 Long-term objective (research sketch)

$$J=\mathbb E\left[\sum_{t=0}^{T}\gamma^t(V_t-\lambda B_t-\mu C_t)\right].$$

$V_t$ là user-defined value/verified progress, $B_t$ là execution burden, $C_t$ là AI interruption cost. Không giả định mọi thứ cùng đơn vị; normalize theo preferences được xác nhận hoặc giữ vector/Pareto trade-off, không ép scalar nếu không có căn cứ. $\gamma,\lambda,\mu$ chưa xác định. Consent, privacy, autonomy và rest constraints là hard constraints. Đây không phải yêu cầu triển khai RL; chưa có reward/causal data đáng tin để train policy bằng GRPO/RL.

## 11. Benchmark registry

| Experiment | Comparison | Primary evaluation | Go/no-go |
|---|---|---|---|
| EXO.STATE.1 | Rules vs logistic vs RF vs XGBoost vs MLP/sequence (later) | PR-AUC, macro-F1, Brier, class coverage | Improve held-out vs simple baseline without excessive false alarms |
| EXO.BEHAVIOR.1 | Absolute vs personal relative vs temporal features | Calibration, per-context error, missing handling | Relative features add value; no inferred intent |
| EXO.CAP.1 | Last verified/BKT, empirical focus vs hazard; LLM-only plan vs feasibility | Mastery next-item log loss, duration calibration, verified completion/burden | No arbitrary capability cap; better plan feasibility |
| EXO.QUALITY.1 | Mean → numeric Ridge/XGB → visual-only → fused Ridge/XGB → sequence optional | Held-out MAE/RMSE, visual feature validity, RAM/privacy cost | Vision only if incremental benefit is meaningful |
| EXO.ENV.1a | Without vs with environment | Predictive error/calibration | No universal environment ranking |
| EXO.ENV.1b | No-action vs fixed vs personalized timing | Proximal verified benefit, burden, false intervention | Opt-in, randomized if feasible; stop if harm/burden |
| EXO.GOAL.1 | Deterministic scenarios vs time-series; drift detection vs naive alert | Forecast MAE/coverage, alert usefulness, false alarms | No automatic target revision |

### 11.1 Data protocol

1. Define target, observation unit, horizon, prediction time and eligibility before training; record missingness and consent.
2. Synthetic data for schema, pipeline, edge cases only, not evidence of human effects. Baseline self-experiment first; no preset claim of sufficient sample size from 7 days.
3. Split chronological by session/day; keep all frames and derived rows of same session together. Purge overlapping lookback/label horizons at split boundary as needed. Delayed labels must be available at training time; group held-out task/item families to assess transfer. For multi-user later, hold out users separately.
4. Fit preprocessing, normalization, feature selection and calibrator only on train/validation. Use walk-forward evaluation, locked final test, seed/config/model/data version. Do not repeatedly tune test. Report counts of independent sessions/events, not only snapshots.
5. Evaluate uncertainty with session/day-level resampling if feasible; no false precision for N=1. Compare compute (peak RAM, latency CPU, disk), data burden and missing rates. Class imbalance: report PR-AUC/precision/recall and prevalence, not accuracy alone.
6. Shadow mode: no delivery, log prediction and later verification only with consent. A good predictive model is not sufficient to enable intervention. Low-risk trial separately, monitor opt-out, fatigue, user-reported burden; stop on user request or concerning effects.

### 11.2 Metrics shared across product

Verified completion, delayed retention/transfer, recovery latency (with censoring), unnecessary-intervention rate (confirmed, not inferred from silence), autonomous completion (not a mandate to reduce usage), burden, ability to inspect and override, and correct goal revisions. Track negative effects and missing feedback. Do not use override as a penalty. A rejected action can be an appropriate result.

## 12. Implementation slices & acceptance tests

| Slice | Minimal build | Must pass |
|---|---|---|
| EXO.INTENT.1 | Audit old code, versioned intent/consent, safety gate | Pause/revoke/delivery race, no auto-escalation, explicit revision |
| EXO.DATA.1 | SQLite migrations, minimal self-report, task/session/env labels | Dedup, timezone, missingness, retention/delete, no unauthorized sensing |
| EXO.PLAN.1 | Small reviewed graph, diagnostic rubric, deterministic plan | No unsupported mastery claims; breaks fit wall time; override |
| EXO.STATE.1 / BEHAVIOR.1 | Feature pipeline, rules, logistic/XGB shadow | As-of joins, overlap leakage, unknown fallback, compute budget |
| EXO.CAP.1 / QUALITY.1 | BKT, empirical survival, Ridge | Censoring fixture, hint labels, delayed target not leaked, baseline |
| EXO.ENV.1 | Context compare, optional low-risk study | Notification safety, no-action arm, user withdrawal |
| EXO.GOAL.1 | Goal scenarios, obligation reminder, rolling drift | Unit tests for balance/forecast, goal version reset, no silent revision |
| EXO.VISION.1 | Optional artifact extractor | Opt-in, no third-party capture, redaction/deletion, feature validation |

Suggested folders (not verified paths): `contracts/`, `features/`, `models/`, `policy/`, `verification/`, `experiments/`, `tests/`. Keep old repo interface if possible; no mandatory directory restructuring. All changes need actual tests before status COMPLETE.

## 13. Reading list for verification (not a systematic review)

These established references are starting points; their applicability to this project still needs evaluation. Links are DOI/arXiv identifiers, not a claim of new source verification in this revision.

- Chen & Guestrin (2016), *XGBoost: A Scalable Tree Boosting System*. https://doi.org/10.1145/2939672.2939785
- Grinsztajn, Oyallon & Varoquaux (2022), *Why do tree-based models still outperform deep learning on typical tabular data?* https://arxiv.org/abs/2207.08815
- Corbett & Anderson (1994/1995), *Knowledge tracing: Modeling the acquisition of procedural knowledge*. https://doi.org/10.1007/BF01099821
- Kaplan & Meier (1958), *Nonparametric Estimation from Incomplete Observations*. https://doi.org/10.1080/01621459.1958.10501452
- Cox (1972), *Regression Models and Life-Tables*. https://doi.org/10.1111/j.2517-6161.1972.tb00899.x
- Soderstrom & Bjork (2015), *Learning Versus Performance: An Integrative Review*. https://doi.org/10.1177/1745691615569000
- Nahum-Shani et al. (2018), *Just-in-Time Adaptive Interventions (JITAIs) in Mobile Health: Key Components and Design Principles for Ongoing Health Behavior Support*. https://doi.org/10.1007/s12160-016-9830-8
- Klasnja et al. (2015), *Microrandomized Trials: An Experimental Design for Developing Just-in-Time Adaptive Interventions*. https://doi.org/10.1037/hea0000305
- Dosovitskiy et al. (2020/2021), *An Image is Worth 16x16 Words*. https://arxiv.org/abs/2010.11929
- Clark & Chalmers (1998), *The Extended Mind*. https://doi.org/10.1093/analys/58.1.7

## 14. Decisions pending review

- [ ] Target definition, evidence and label cost for each task.
- [ ] Are B09–B12 submodules instead of separate models? Can shared features reduce resource cost?
- [ ] Time horizon and context granularity for survival/forecast; how to handle censoring and non-response?
- [ ] Use BKT or simpler verified skill registry until item counts adequate?
- [ ] Ridge/GAM before XGBoost regression? Which learning gain/transfer outcomes matter?
- [ ] Do visual features add enough value to justify cost and privacy? Default no camera.
- [ ] How to measure intervention benefit rather than obedience? Pre-register stopping criteria.
- [ ] How to define meaningful improvement and resource budget before training?
- [ ] When is data sufficient for sequence model, and when should we stop adding complexity?
- [ ] How to secure SQLite/credentials, implement revocation/deletion and handle third-party platform retention?

**Status:** No training, benchmark, code audit, or new empirical validation performed in this document update. Formulas are candidate mathematical specifications, not validated human-behavior laws. The smallest useful path remains rules + voluntary evidence + verification, then classical ML if data support it.
