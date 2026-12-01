# EXOSELF — Product Ideas & Design Review

> Support human will. Challenge human reasoning. Preserve human agency.

| Thuộc tính | Giá trị |
|---|---|
| Version | v0.2.0-draft |
| Ngày | 2026-11-27 |
| Trạng thái | PROPOSED — chờ human review |
| Tài liệu gốc | `EXOSELF_DESIGN_DRAFT.md` v0.1.0 (giữ nguyên) |
| Tài liệu đồng hành | `EXOSELF_ML_MATH_v0.2.md` |
| Phạm vi đề xuất | Single-user, local-first; học tập là use case đầu tiên |

## 0. Cách đọc

Đây là bản tổng hợp ý tưởng, không phải kế hoạch đã được duyệt hoặc báo cáo hiệu quả thực nghiệm. B01–B08 kế thừa draft cũ; B09–B12 là phần mở rộng sau khi thảo luận về ML. Các ví dụ, ngưỡng và mô hình hành vi đều là giả định để phản biện. Personal Accountability AI (PAAI) là nền tảng thử nghiệm được báo cáo trước đó; repository chưa được audit lại.

## 1. Vấn đề gốc

Tri thức dễ tiếp cận không đồng nghĩa với năng lực dễ đạt được. Người học phải tìm tài liệu đáng học giữa vô số nội dung, đồng thời cạnh tranh với hệ thống đề xuất, game, quảng cáo, cộng đồng, video ngắn và nội dung người lớn. Những hoạt động này có thể phục vụ nghỉ ngơi, niềm vui hoặc nhu cầu xã hội; chúng không mặc nhiên là sai lệch. Vấn đề là sự khác biệt giữa lựa chọn có chủ đích và hành vi mà người dùng muốn thay đổi.

Đại học có thể cung cấp lộ trình, phản hồi, môi trường xã hội và cơ hội thực hành, không chỉ thông tin. Exoself nghiên cứu cách cung cấp một phần scaffolding tương tự cho tự học và tự quản lý, không thay thế trường, giáo sư hay quan hệ xã hội.

| Khoảng cách | Câu hỏi |
|---|---|
| Knowledge | Tôi cần học gì, và tài liệu nào đáng thời gian? |
| Capability | Tôi có kiến thức tiên quyết và năng lực thực hiện không? |
| Behavioral | Tại sao hành động của tôi khác với ý định đã xác nhận? |
| Environmental | Môi trường nào giúp hoặc cản trở nhiệm vụ? |
| Temporal | Làm sao duy trì lựa chọn qua thời gian, kể cả khi động lực giảm? |

## 2. Vision và giới hạn

Exoself là một hệ thống nhận thức và tự điều chỉnh bên ngoài hỗ trợ con người lập kế hoạch, chọn lọc tri thức, duy trì sự chú ý, phản tư và phục hồi. PAAI là module khởi đầu; chưa cần đổi tên repository. Tên Exoself là working definition, không tuyên bố phát minh khái niệm này.

AI được phép bất đồng, đưa bằng chứng, hỏi về mâu thuẫn và đề nghị xem xét lại mục tiêu, trong phạm vi đã đồng thuận. AI không được biến ý chí nhất thời thành mệnh lệnh vĩnh viễn hoặc khai thác điểm yếu để ép người dùng thay đổi.

**North Star:** Optimize human agency, not compliance, engagement or productivity at any cost.

Không tối ưu số giờ học, số thông báo được mở, tỷ lệ nghe lời, tiền tiết kiệm hoặc số mục tiêu hoàn thành một cách độc lập. Nghỉ ngơi và chủ động thay đổi mục tiêu có thể là thành công. Sử dụng một công cụ lâu dài không mặc nhiên là phụ thuộc có hại.

### Hiến pháp thiết kế (kế thừa C01–C10)

1. Human sovereignty: con người xác lập, sửa, từ chối, tạm dừng và hủy mục tiêu.
2. Right to challenge, not command: phản biện lập luận, không hạ thấp con người.
3. Consent: theo chủ đề, dữ liệu, thời điểm, kênh và mức hỗ trợ; thu hồi được.
4. Non-manipulation: không khai thác nỗi sợ, xấu hổ, tội lỗi hoặc điểm yếu.
5. Epistemic humility: phân biệt dữ kiện, giả thuyết và UNKNOWN.
6. Proportionality: NO_ACTION là phương án hợp lệ, không nhắn nếu không cần.
7. Privacy by default: tối thiểu dữ liệu, local-first, retention và quyền xóa.
8. Rest is legitimate: bảo vệ giấc ngủ, nghỉ ngơi và quan hệ xã hội.
9. Transparency: giải thích bằng chứng, giới hạn, cho phép sửa và hủy.
10. No autonomous escalation: từ chối không phải lý do tăng áp lực.

Không chẩn đoán nghiện, tình trạng y tế hay tâm lý; không tự đưa mục tiêu cân nặng dựa trên ngoại hình. Không giám sát bí mật, không thu thập nội dung riêng tư để tối ưu hành vi. Các ràng buộc này không được đánh đổi để tăng reward.

## 3. Bản đồ 12 viên gạch

| ID | Module | Trách nhiệm | Trạng thái |
|---|---|---|---|
| B01 | Human Intent Registry | Mục tiêu có phiên bản, lý do, giới hạn, consent | PAAI partial / mở rộng |
| B02 | Knowledge Selection | Chọn tài liệu có căn cứ, tiên quyết, chi phí thời gian, điều kiện dừng | Proposed |
| B03 | Attention Awareness | Thu nhận self-report và tín hiệu quan sát, không suy luận chắc chắn | Proposed |
| B04 | Adaptive Intervention | Chọn hỗ trợ và thời điểm, cooldown, no action | Proposed |
| B05 | Recovery | Phục hồi hoặc điều chỉnh có phê duyệt | PAAI partial / mở rộng |
| B06 | Behavioral Memory | Sự kiện, nguồn, lịch sử, feedback, retention | PAAI partial / mở rộng |
| B07 | Autonomy Evaluation | Kiểm chứng tiến độ, quyền tự chủ và burden | Proposed |
| B08 | Reflective Challenge | Phản biện mâu thuẫn và hỗ trợ tái đánh giá | Proposed |
| B09 | Personal Behavioral Modeling | Baseline cá nhân, risk, receptivity và tác động hỗ trợ | New proposed |
| B10 | Human Capability Modeling | Mastery, thời lượng tập trung, quality và feasibility | New proposed |
| B11 | Environmental Modeling | Tương tác nhiệm vụ–môi trường và thời điểm hỗ trợ | New proposed |
| B12 | Longitudinal Goal & Habit Modeling | Dự báo mục tiêu, drift, thay đổi ngưỡng và duy trì hành vi | New proposed |

B01–B08 là chức năng nền tảng. B09–B12 chủ yếu bổ sung lớp suy luận cho các chức năng đó, không phải 4 service bắt buộc. Ví dụ B03 thu nhận sự kiện, B06 lưu sự kiện, B09 suy luận, B04 thực thi policy. B11 cung cấp context cho B09/B10/B04, không sở hữu policy riêng. B12 phát hiện drift dài hạn, B08 trình bày phản biện. B07 đánh giá toàn bộ.

```mermaid
flowchart TD
    H[Human intent and consent] --> I[B01 Intent registry]
    H --> O[B03 Observations]
    O --> M[B06 Event and evidence store]
    M --> B[B09 Behavioral model]
    M --> C[B10 Capability and quality]
    M --> E[B11 Environment context]
    M --> L[B12 Longitudinal model]
    E --> B
    E --> C
    I --> K[B02 Knowledge selection]
    I --> P[Feasibility and policy]
    B --> P
    C --> P
    K --> P
    L --> P
    P --> R[B04 Intervention / B05 Recovery / B08 Challenge]
    R --> G[Consent and safety gate]
    G -->|Allowed| A[Action or plan proposal]
    G -->|Denied or uncertain| N[No action / clarify when allowed]
    A --> F[Human response and verification]
    F --> M
    F --> V[B07 Evaluation]
    F -->|Explicit approval only| I
```

Gate được kiểm tra trước cả việc thu dữ liệu, lựa chọn action, sinh nội dung, và ngay trước delivery; sơ đồ lược bỏ các gate lặp lại. LLM không được tự sửa goal hoặc cấp quyền.

## 4. B09 — Personal Behavioral Modeling

### Ý tưởng

Cùng 45 phút YouTube có thể là học, nghỉ có kế hoạch, hoặc trì hoãn. Cần biết hoạt động dự kiến, baseline của người đó, thời gian trong ngày, giấc ngủ, nhiệm vụ và tiến độ. Không sử dụng ngưỡng chung như tiêu chuẩn tâm lý.

- Observed baseline: hành vi đã ghi nhận, có thể thay đổi theo ngày/giờ/môi trường.
- Desired baseline: hành vi hoặc mức giới hạn mà người dùng xác nhận. Không tự cập nhật theo hành vi quan sát.
- Risk: khả năng không đạt mục tiêu trong cửa sổ tương lai cụ thể.
- Receptivity: thời điểm/kênh hỗ trợ phù hợp, không đồng nghĩa khả năng bị thuyết phục.
- Intervention outcome: lợi ích tăng thêm so với không can thiệp, không phải tỷ lệ click hay đồng ý.

Ví dụ Block Blast được nêu như phép tương đồng: một hệ thống nhỏ có thể kết hợp lịch sử hành vi, ML và rule để thích ứng với người chơi. Ta đảo mục tiêu từ engagement sang autonomy. Mốc 12.000 điểm và chi tiết thuật toán không được coi là sự thật đã kiểm chứng trong tài liệu này; không sao chép cơ chế khai thác thời điểm dễ bị tác động.

### Kỳ vọng đầu ra

Nguy cơ có độ bất định, căn cứ và thời hạn; đề xuất giữ im lặng khi không đủ dữ liệu. Model không tự gọi người dùng lười, nghiện hoặc thiếu ý chí. Nếu người dùng đang nghỉ có chủ đích, không can thiệp. Nội dung người lớn không cần category riêng mặc định; không lưu URL, ảnh, lịch sử tìm kiếm hoặc sở thích tình dục.

## 5. B10 — Human Capability Modeling

### 5.1 Năng lực không phải một điểm số duy nhất

Khi người dùng yêu cầu học toán nâng cao 30 phút, hệ thống cần phân tích chủ đề và prerequisite, kiểm tra bằng chứng hiện có, đề xuất diagnostic ngắn nếu chưa biết. Không tự kết luận họ thiếu nền tảng dựa trên tuổi, điểm số cũ hoặc LLM impression.

Phân biệt làm độc lập, làm có gợi ý, làm được với hỗ trợ, và kiến thức chưa kiểm chứng. Knowledge Graph + Knowledge Tracing là ứng viên; không biến mastery probability thành điểm IQ hay giá trị con người.

### 5.2 Thời lượng tập trung có điều kiện

Người dùng muốn học 60 phút nhưng chỉ có bằng chứng duy trì khoảng 20 phút trong một nhiệm vụ cụ thể. Ngồi đủ 60 phút không chứng minh học thực chất 60 phút. Cần ước lượng theo task, độ khó, môi trường, sức khỏe tự báo cáo, thời điểm và loại hỗ trợ.

Một phiên kết thúc lúc 20 phút mà vẫn tập trung chỉ chứng minh tối thiểu 20 phút, không phải giới hạn 20 phút. Nghỉ, hoàn thành bài, công việc phát sinh và mất tập trung cần mã lý do khác nhau.

### 5.3 Learning Quality

Đo tiến bộ bằng nhiệm vụ độc lập, retention và transfer, thay vì số giờ, số chữ viết hoặc nhìn vào sách. Có thể so sánh pre-test, post-test, delayed test với item tương đương. Chấp nhận missing/unknown, không biến kiểm tra thành gánh nặng.

Video là kênh bằng chứng tùy chọn: người dùng tự ghi bàn/vở hoặc ảnh bài làm. CNN/ViT/VLM trích xuất hoạt động quan sát được hoặc artifact, OCR và lời giải; regression ước lượng outcome; Verification kiểm chứng. Không dùng biểu cảm, gaze hay vẻ ngoài để suy ra hiểu bài, ý chí, trí thông minh. Không quay người khác khi chưa được phép. MVP không yêu cầu camera, ưu tiên ảnh sản phẩm học tập và quiz.

### 5.4 Feasibility trong chat

Luồng: LLM hiểu goal → task decomposition → tra prerequisite/mastery → tra thời lượng và môi trường → so sánh các plan khả thi → nêu bất định → người dùng thương lượng và duyệt.

Ví dụ 60 phút toán trong một giờ lịch: đề xuất 20 phút ôn nền + 5 phút nghỉ + 20 phút làm bài + 5 phút nghỉ + 10 phút kiểm chứng. Không hứa rằng 3 block 20 phút cộng nghỉ vẫn vừa 60 phút. Nếu muốn thử phiên 25 phút, cho phép progressive challenge tự nguyện; năng lực hiện tại không phải trần vĩnh viễn.

## 6. B11 — Environment & Intervention Timing

Cùng người học có thể thường xuyên bị phân tán tại nhà, tập trung tốt ở thư viện, nhưng suy giảm sau một thời gian. Hiện diện của người khác, âm thanh, thói quen và chi phí di chuyển có thể ảnh hưởng. Không khẳng định thư viện luôn tốt hơn hoặc hiệu suất luôn là parabol.

HYPOTHESIS: đường cong hiệu suất phụ thuộc task × environment × elapsed time. Một parabol có thể minh họa warm-up, peak và decay; thay đổi đột ngột hoặc phục hồi sau nghỉ cần mô hình linh hoạt hơn.

Người dùng chọn HOME/LIBRARY/CAFE/OTHER/UNKNOWN khi bắt đầu; không cần GPS. Đi lấy nước không phải thất bại. Khi chất lượng giảm, kiểm tra có phải mệt, bài quá khó, hoàn thành, nghỉ chủ động, hoặc gián đoạn. Hành động có thể là im lặng, gợi ý, micro-task, nghỉ hoặc đề xuất đổi môi trường. Thông báo Discord có thể khiến họ mở điện thoại và bị phân tâm: ưu tiên silence hoặc thời điểm nghỉ tự nhiên, nếu được cho phép.

Dùng lịch sử để đề xuất môi trường trong lúc lập kế hoạch, nhưng tính cả thời gian/chi phí đi lại, accessibility, sở thích và điều kiện thực tế. Chỉ nên nói "trong các phiên tương tự đã ghi nhận"; tự chọn môi trường gây confounding, không thể suy ra nhân quả từ tương quan.

## 7. B12 — Longitudinal Goal & Habit Modeling

### 7.1 Goal và ngưỡng

Ví dụ đầu năm muốn tích lũy 100 triệu, cuối năm còn 20 triệu. Phải phân biệt thu nhập với tích lũy ròng; biến động thu nhập, nghĩa vụ, chi thiết yếu và chi tùy chọn đều có thể giải thích chênh lệch. Đừng mặc định mọi cốc cà phê là sai hoặc quy kết toàn bộ thiếu hụt cho thói quen nhỏ.

| Khái niệm | Ý nghĩa |
|---|---|
| Aspiration | Mục tiêu mong muốn, có phiên bản |
| Acceptance floor | Kết quả tối thiểu người dùng thực sự xác nhận chấp nhận |
| Intervention trigger | Mức sai lệch/rủi ro được phép nêu để review |
| Capability estimate | Dự báo phạm vi khả thi, có bất định |
| Readiness to change | Mức sẵn sàng tự báo cáo hoặc ước lượng có giới hạn; khác acceptance floor |

Không tự suy ra acceptance floor từ việc người dùng liên tục không đạt mục tiêu. Goal revision là thay đổi được xác nhận; goal drift là giả thuyết về khoảng cách tăng giữa mục tiêu còn hiệu lực và quỹ đạo thực tế. Khi có thay đổi ưu tiên, hỏi chứ không phán xét.

### 7.2 Việc nhỏ và nghĩa vụ

Tổng hợp chi phí lặp lại và dự báo cuối kỳ theo kịch bản. Nghĩa vụ thuế/hóa đơn nên dùng scheduler và quy tắc, không dùng ML để đoán deadline. Ví dụ cà phê 40.000 đồng × 365 lần = 14,6 triệu đồng; không chứng minh bỏ cà phê sẽ tiết kiệm toàn bộ số đó hoặc rằng người dùng nên bỏ. Trình bày trade-off và cho phép giữ ngân sách giải trí. Không tự giao dịch hoặc thay đổi tài chính.

### 7.3 Động lực ngắn hạn và duy trì

Một cú hích có thể tạo hành động hôm nay nhưng không thay đổi thói quen tháng sau. Theo dõi 30 phút, 24 giờ, 7/30/90 ngày khi phù hợp, tách outcome tức thời và dài hạn. Không tối ưu việc liên tục tạo cảm giác có động lực. Đánh giá có duy trì được khi giảm lời nhắc (nếu người dùng đồng ý); công cụ có ích lâu dài vẫn hợp lệ.

Nếu dự báo giảm đáng kể, trình bày lý do và bất định; hỏi giữ mục tiêu, xem lại kế hoạch, sửa mục tiêu hay không can thiệp. Không âm thầm hạ mục tiêu hoặc tăng cường áp lực vì bị từ chối.

## 8. Ba luồng sản phẩm để review

| Luồng | Input | Output mong muốn |
|---|---|---|
| Plan negotiation | Chat, goal, prerequisite, thời gian lịch, lịch sử | Kế hoạch khả thi, căn cứ, lựa chọn và approval |
| Session support | Phiên đang chạy, self-report, context, consent | Im lặng hoặc hỗ trợ tối thiểu đúng thời điểm |
| Longitudinal review | Goal version, tiến độ, forecast, nghĩa vụ, feedback | Bản phản tư có evidence, kịch bản và quyền revision |

Cả ba luồng cần fallback deterministic khi thiếu dữ liệu, mất kết nối hoặc model không khả dụng. Không suy luận trạng thái từ việc người dùng không trả lời.

## 9. Thứ tự triển khai đề xuất (không phải cam kết)

| Slice | Deliverable | Gate |
|---|---|---|
| EXO.INTENT.1 | Audit PAAI, goal version, consent, event, policy | Test pause/revoke/override/no-action; không thêm surveillance |
| EXO.DATA.1 | Session, task, environment, verification, feedback | Data provenance, missing reason, retention/delete, timestamp |
| EXO.PLAN.1 | Prerequisite graph nhỏ, diagnostic, rule feasibility | Approval, thời gian lịch đúng, unknown fallback |
| EXO.STATE.1 / BEHAVIOR.1 | Personal baseline, baseline risk models shadow | Temporal holdout, calibration, resource budget |
| EXO.CAP.1 / QUALITY.1 | Mastery, duration, learning-gain benchmark | Censored data đúng, delayed labels, leakage tests |
| EXO.ENV.1 | Environment features và low-risk timing evaluation | So sánh với no-action và fixed schedule |
| EXO.GOAL.1 | Goal version, forecast, drift, obligation reminder | Không tự đổi target; scenario math đúng |
| EXO.VISION.1 (optional) | Artifact-first visual extraction | Ablation có lợi ích đủ bù cost/privacy; nếu không bỏ |

Các slice là logical scope; có thể dùng chung SQLite, scheduler, verification, feature store. Chưa ưu tiên train Mamba/LSTM, GRPO hoặc distillation. Kiểm chứng trước rồi mới thêm complexity.

## 10. Human review checklist

- [ ] B09–B12 là module độc lập hay subcomponent của B03/B04/B06/B08? Có nên giữ ID làm tracking thay vì service?
- [ ] MVP chỉ học tập hay mở tài chính/đời sống ngay? Đề xuất học tập; ví dụ tài chính để test abstraction.
- [ ] Goal version có đủ để phân biệt revision với drift? Khi nào user muốn xem lại mục tiêu?
- [ ] Acceptance floor, readiness, intervention trigger có cần lưu riêng? Ai xác nhận và bao lâu review lại?
- [ ] Có chấp nhận kiểm tra ngắn và delayed retention không? Burden tối đa do ai đặt?
- [ ] Khi thiếu prerequisite, AI đề xuất bổ sung hay vẫn hỗ trợ mục tiêu nâng cao theo lựa chọn người dùng?
- [ ] Những bằng chứng nào đủ để ước lượng khả năng tập trung? Cho phép UNKNOWN ở mức nào?
- [ ] Video/ảnh có thật sự cần, local-only hay hoàn toàn bỏ ở MVP? Có retention/delete test không?
- [ ] Môi trường do user chọn có đủ không? Kênh và thời điểm nào được phép gửi nhắc?
- [ ] Phản biện được phép tới mức nào? Nếu user từ chối hoặc AI sai thì rollback thế nào?
- [ ] Khi nào model tốt hơn rule đủ để triển khai? Đánh giá cả accuracy, burden, autonomy, latency, RAM.
- [ ] Khi nào dừng thử nghiệm vì không có lợi hoặc gây quá tải? Không đặt ngưỡng tùy ý trước khi review.

## 11. Research status

Những ý tưởng về BKT, survival, JITAI, learning vs performance, attention economy, habit persistence và extended mind là hướng nghiên cứu, không phải bằng chứng EXOSELF hiệu quả. Tài liệu kỹ thuật đồng hành chứa công thức, target, thiết kế benchmark và nguồn đọc cần kiểm chứng. Bản này không thực hiện literature review mới hay audit code. Chưa thu thập video hoặc dữ liệu hành vi mới; chưa train model nào trong lần cập nhật này.

**Review status: awaiting human review.**
