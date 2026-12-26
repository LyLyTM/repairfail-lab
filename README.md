# repairfail-lab

Bản sửa nào lẽ ra đã hỏng? Một watermark chèn vào log của coding
agent cũng đổi thứ agent nhìn thấy, nên một số bản sửa thành công ở
lần chạy gốc có thể đã thất bại ở lần chạy có watermark — nhưng
*chính xác những lịch sử nào* thì không nhận diện được từ dữ liệu
quan sát: nhiều cách ghép cặp hai lần chạy giữ nguyên cả hai policy
và bảng kết quả chung, nhưng gán tổn thất cho các tập lịch sử bù
nhau. Lab tính **cận sắc (sharp bounds) exact bằng số học Fraction**
cho rủi ro thất bại từng lịch sử dưới bốn mức giả định ghép cặp:
Fréchet từng lịch sử, cộng bảng kết quả chung cố định, coupling tùy
ý (LP exact), và coupling bicausal — ghép cặp từng bước theo thời
gian (DP đầu mút + đối ngẫu Lagrange, đối chiếu LP trong test).
Thư viện chuẩn Python thuần, không phụ thuộc ngoài.

Nguồn cảm hứng: Xiaoyu Li, Penghao Jiang, Bokang Zeng, Zheng Gao,
Zhicheng Bao, Jiaojiao Jiang, *Which Repairs Would Have Failed?
Partial Identification of Watermark Effects in Coding Agents*,
arXiv:2612.41014 (nộp 24/12/2026). Lab chỉ đọc abstract; hình thức
hoá dưới đây là của lab, không tái lập 612 cặp policy sáu bước trên
34 issue SWE-bench Verified của tác giả. Các con số của abstract
(lịch sử hai phía chiếm 22,45% xác suất thành công gốc, còn 1,48%
khi đòi margin 5 điểm phần trăm; Bayes risk dự đoán không tăng theo
độ dài lịch sử trong khi minimax regret attribution không giảm) là
khẳng định của tác giả, lab không kiểm chứng chúng trên dữ liệu
thật.

## Hình thức hoá

Agent chạy T bước, mỗi bước phát một hành động nhị phân. Policy gốc
P và policy watermark Q cho xác suất chuyển hữu tỉ
P(bit tiếp = 1 | tiền tố); đường đi hoàn chỉnh x qua được test với
xác suất hữu tỉ s(x) tuyến tính theo tỉ lệ bit 1. Quan sát được: hai
luật đường đi biên và bảng kết quả chung, cố định tại giá trị dưới
rút thăm dùng chung (shared random draws) như bài báo:
J = P(cả hai cùng thành công). Rủi ro thất bại của lịch sử h (tiền
tố độ sâu d của lần chạy gốc) là
r_h = P(gốc thành công, watermark thất bại | tiền tố h) /
P(gốc thành công | tiền tố h), với rút thăm thành công dùng chung
cho trước cặp đường đi. Lịch sử gọi là *hai phía* khi cận của r_h
nằm hai bên rủi ro trung bình của cặp; *margin m* đòi cận cách
trung bình ít nhất m ở cả hai phía; tỉ lệ hai phía tính theo khối
lượng thành công gốc, như bài báo.

Bốn mức cận: (1) Fréchet từ hai biên a_h, b_h của từng lịch sử;
(2) thêm ràng buộc toàn cục Σ w_h P11_h = J (knapsack liên tục,
dạng đóng tham lam); (3) coupling tùy ý trên cặp đường đi với biên
đường đi + J, giải bằng simplex exact tự viết; (4) coupling
bicausal: tại mỗi cặp tiền tố, luật bit tiếp chung có một bậc tự do
θ = P(1,1) trong khoảng Fréchet của nó, giá trị tuyến tính theo θ
nên tối ưu ở đầu mút — DP ngược exact, ràng buộc J qua đối ngẫu
Lagrange (tuyến tính từng đoạn lồi theo λ, chia đôi exact + giao
hai đường hỗ trợ; đối ngẫu mạnh của LP nền). Policy phụ thuộc số
bit 1 được nén trạng thái DP theo (độ sâu, số bit 1 của hai run,
quan hệ với lịch sử). Float chỉ xuất hiện khi in và ở sai số chuẩn
bảng 9.

## Phát hiện chính (benchmark 10 bảng, ~97 giây)

- **Ghép cặp bù nhau là thật, ngay cả khi bảng kết quả cố định**:
  hai lịch sử giống hệt nhau a = b = 3/4, J = 5/8 cố định, rủi ro
  trung bình 1/6 — nhưng từng lịch sử có cận đúng [0, 1/3]: coupling
  này dồn toàn bộ tổn thất lên lịch sử này, coupling kia hoán đổi,
  biên và J không đổi. Tỉ lệ hai phía 100%, margin 5 điểm vẫn 100%.
- **Fréchet từng lịch sử gần như vô dụng ở vùng giữa**: lưới a,b
  bước 0,1 có 0/81 ô nhận diện điểm; độ rộng cận = 1 (toàn bộ
  [0,1]) trên cả vùng chéo a ≈ b ∈ [0,3; 0,6], và chỉ co lại khi a
  gần 1 (a = 0,9: rộng 0,111 mọi b) — lịch sử càng chắc thành công
  càng ít chỗ trốn cho tổn thất.
- **Cố định bảng kết quả và bicausal làm gần như toàn bộ việc, và
  cần cả hai** (T=3, watermark đổi dấu theo số bit 1, rủi ro trung
  bình 0,0356): độ rộng cận trung bình 0,4392 (Fréchet) → 0,2807
  (+J) → 0,1334 (coupling tùy ý + J) → **0,0133 (bicausal + J)**,
  khối lượng nhận diện điểm 44,65%, hai phía 13,34%. Nhưng bicausal
  *không* cố định J lại rộng 0,3368 — rộng hơn cả coupling tùy ý có
  J. Ràng buộc thời gian một mình không cứu được attribution; chính
  bảng kết quả dùng chung mới neo nó.
- **Census đồ chơi T=6 cùng bậc với bài báo**: 12 cặp policy ngẫu
  nhiên (xác suất chuyển phụ thuộc số bit 1, watermark nhiễu
  ±0,2), lịch sử đầy đủ 6 bước: rủi ro trung bình 0,0448, độ rộng
  cận trung bình 0,0184, nhận diện điểm 22,73% khối lượng, **hai
  phía 14,89%, margin 1 điểm 4,92%, margin 5 điểm 0,90%** — cùng
  bậc độ lớn và cùng kiểu sụp đổ theo margin như 22,45% → 1,48% của
  tác giả trên policy thật, dù đây chỉ là census đồ chơi, không phải
  tái lập.
- **Lịch sử thô nhận diện được, lịch sử mịn thì không**: thang độ
  sâu T=6 (6 cặp ngẫu nhiên): độ sâu 1–3 cận rộng đúng 0,0000
  (nhận diện điểm toàn bộ khối lượng), độ sâu 4 rộng 0,0019, độ
  sâu 5 rộng 0,0147 hai phía 8,03%, độ sâu 6 rộng 0,0257 hai phía
  13,67%, nửa độ rộng cực đại 0 → 0,0833. Càng hỏi chi tiết "lịch sử
  nào" càng ít trả lời được — mặt attribution của khẳng định
  minimax regret không giảm của tác giả.
- **Dự đoán đi ngược attribution**: Bayes risk bình phương dự đoán
  thành công từ t bit lịch sử (mô hình loại ẩn) giảm đơn điệu
  0,2500 → 0,1037 tại t=8, tiến về phương sai trong loại 0,09,
  trong khi nửa độ rộng attribution ở bảng trên tăng theo độ sâu.
  Lịch sử dài giúp dự đoán lần chạy tới, nhưng làm câu hỏi "lần chạy
  kia lẽ ra sao" kém xác định hơn.
- **Watermark mạnh hơn không đơn điệu hoá tính hai phía**: dịch
  chuyển đổi dấu δ tăng 0,025 → 0,30 (T=6): rủi ro trung bình tăng
  0,0140 → 0,1150, độ rộng cận tăng 0,0120 → 0,0532 rồi bão hoà,
  nhưng tỉ lệ hai phía *giảm* 35,45% → 13,06% sau đỉnh — tổn thất
  lớn đẩy hầu hết lịch sử về cùng một phía của trung bình. B (thành
  công watermark) còn cao hơn A ở δ nhỏ: watermark giúp một số
  lịch sử, hại số khác, nên rủi ro trung bình dương ngay cả khi
  hiệu ứng ròng có lợi.
- **Watermark dịch xuống đều là trường hợp suy biến**: mọi xác suất
  chuyển giảm δ + s đơn điệu ⇒ rút thăm dùng chung cho đường
  watermark ≤ đường gốc từng bit, J = B exact, và cận bicausal vẫn
  rộng 0,0808–0,2537 với hai phía ~74% ở δ = 0,05–0,20. Biết chắc
  watermark không bao giờ giúp cũng không cho biết nó hại lịch sử
  nào.
- **Ước lượng rẻ hơn nhận diện ở quy mô bài báo**: với cặp δ=0,1
  T=6 (độ rộng nhận diện trung bình 0,0385), sai số chuẩn của rủi
  ro trung bình từ n lần chạy ghép cặp là 0,1326 tại n=34,
  **0,0313 tại n=612** (0,81 lần độ rộng nhận diện), 0,0077 tại
  n=10.000. Thêm lần chạy thu hẹp sai số ước lượng vô hạn, nhưng
  không chạm được độ rộng nhận diện — hai loại bất định khác nhau.
- **Ước lượng điểm rút thăm dùng chung thường nằm sai phía**: census
  6 cặp T=6, 26,41% khối lượng thành công gốc có rủi ro rút thăm
  dùng chung ở một phía của trung bình trong khi một coupling khả
  thi khác đặt nó phía kia. Coupling độc lập còn tệ hơn: rủi ro của
  nó nằm ngoài cận bicausal+J ở 86,23% khối lượng, vì nó đổi J —
  bảng kết quả cố định loại nó ra. DP nén trạng thái tính cận T=8
  (256 lịch sử) trong ~17 giây, nơi LP cần 65.536 biến.

## Chạy

```bash
python3 -m unittest discover -s tests   # 17 test
python3 -m benchmarks.bench             # 10 bảng, ~97 giây
```

## Giới hạn

Chỉ đọc abstract; định nghĩa bicausal, cách cố định bảng kết quả và
thủ tục 612 cặp của tác giả không được tái lập — hình thức hoá trên
là của lab (hành động nhị phân, s tuyến tính theo số bit 1, policy
census phụ thuộc số bit 1, watermark nhiễu cộng tính). Census là
mẫu policy đồ chơi có seed, không phải SWE-bench; sự gần nhau về
bậc độ lớn với 22,45%/1,48% không phải bằng chứng tái lập. Cận
bicausal+J qua đối ngẫu Lagrange được kiểm chứng bằng LP exact ở
T ≤ 3 trong test; ở T lớn hơn tính sắc dựa vào đối ngẫu mạnh.
Sai số chuẩn bảng 9 là xấp xỉ float chuẩn, không exact.

## English summary

Which successful repairs would have failed under a watermark? The
per-history failure risk is only partially identified: many couplings
of the two runs preserve both policies and the joint outcome table
while assigning losses to complementary histories. This lab computes
exact Fraction sharp bounds under four coupling assumptions —
per-history Frechet, plus a fixed joint outcome table, arbitrary
couplings (exact simplex LP), and bicausal step-by-step couplings
(endpoint DP with a Lagrangian dual for the outcome table,
cross-checked against the LP). Findings: complementary attribution
survives fixing the outcome table (two identical histories, risk
bounds exactly [0, 1/3] each); Frechet bounds are width 1 on the
whole diagonal region; bicausal pairing and the fixed table each do
little alone (widths 0.34 and 0.28) but together collapse the width
to 0.013; a T=6 toy census gives 14.89% two-sided baseline success
mass, 0.90% at a 5-point margin (same order as the paper's
22.45%/1.48%, not a replication); coarse histories are
point-identified while fine ones are not, even as Bayes prediction
risk falls with history length; stronger watermarks widen bounds but
shrink the two-sided share; and at 612 paired runs estimation error
is already below identification width. Inspired by arXiv:2612.41014
(abstract only; the formalisation is the lab's own).

## Giấy phép

MIT — xem `LICENSE`.
