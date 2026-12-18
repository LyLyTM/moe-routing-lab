# moe-routing-lab

Mô phỏng tính dự đoán được của expert routing trong MoE và lập lịch
prefetch expert theo cửa sổ token, cảm hứng từ *How Predictable Is
Expert Routing in MoE Models?* ([arXiv:2612.13265](https://arxiv.org/abs/2612.13265),
nộp 08/12/2026, sửa 16/12/2026). Bài báo đo trên 18 model MoE: ~90%
kích hoạt expert của token kế tiếp dự đoán được, sau 64 bước còn
~17%; predictor huấn luyện thu hồi ~một nửa predictability bước kế,
phần còn lại phụ thuộc token chưa sample; lập lịch theo cửa sổ token
tiết kiệm 12–14% thời gian decode mô hình hoá khi cache expert cho
một user qua liên kết chậm.

Đây là mô hình đồ chơi toán thuần (Python thuần, không model thật),
không tái lập số liệu của bài báo: một chủ đề ẩn Markov điều khiển
phân phối expert (16 chủ đề, 128 expert, top-8, nhiễu router 15%),
predictor lọc posterior HMM chính xác từ lịch sử routing, và mô hình
chi phí cache LRU + prefetch overlap qua liên kết chậm.

## Phát hiện chính

- **Đường cong predictability không phải một mũ.** Khớp
  P(1) = 0,90 bằng một mũ (base = k/E = 0,0625) cho rho = 0,893 và
  dự đoán P(64) = 0,063 — thấp hơn hẳn 0,17 quan sát được; nó chạm
  0,17 ngay tại h ≈ 19. Khớp cả hai mốc cần hai thang thời gian:
  w = 0,25 thành phần nhanh rho = 0,66 + 0,75 thành phần chậm
  rho = 0,971. Đuôi routing bền hơn mũ đơn nhiều: phần lớn tín hiệu
  dài hạn nằm ở thành phần chậm, nên lập lịch cửa sổ dài vẫn còn
  đất sống dù predictability bước kế tắt nhanh.
- **Predictor posterior ≈ oracle trong mô hình đồ chơi** (recall@32:
  h=1 0,846 vs oracle 0,844; h=64 0,341 vs 0,336; marginal 0,241).
  Lịch sử routing nhận diện chủ đề ẩn gần như hoàn hảo, nên khoảng
  cách "predictor chỉ thu hồi một nửa" của bài báo đến từ phần
  routing phụ thuộc token chưa sample — thứ mô hình chủ đề ẩn không
  có. Đây là giới hạn rõ nhất của mô hình đồ chơi này.
- **Nhiễu router giết predictability nhanh hơn đổi chủ đề.** Noise
  0 → 0,7: recall h=1 0,980 → 0,456. Switch 0,005 → 0,3: h=1 chỉ
  0,860 → 0,684 nhưng h=64 0,630 → 0,235. Horizon ngắn bị giới hạn
  bởi nhiễu lấy mẫu, horizon dài bởi độ bền chủ đề.
- **Hợp expert trong cửa sổ tăng dưới tuyến tính**: W=16 union 38,7
  expert (2,42/token), W=64 union 84,6 (1,32/token) — nền tảng của
  lập lịch cửa sổ, nhưng union vẫn vượt cache 32 ngay từ W=16.
- **Prefetch cửa sổ chỉ thắng ~1–2% trong mô hình này, và chỉ khi
  chọn lọc.** Reactive LRU đã ăn gần hết tính bền chủ đề, nên phần
  còn lại cho predictor rất mỏng (tốt nhất +1,93% ở cache=16,
  W=16, BW=2000 MB/s; +1,72% ở cache=32). Con số 12–14% của bài báo
  hàm ý chế độ baseline của họ khác: cache ít bền hơn hoặc expert
  offload toàn bộ. Ngược lại, prefetch không chọn lọc (ngưỡng kỳ
  vọng dùng 0,5) nạp cả cache mỗi cửa sổ: saving −107% do churn
  fetch/evict. Ngưỡng là biến bậc nhất, không phải chất lượng
  predictor: q từ 0,25 → 1,0 chỉ đổi saving 1,60% → 1,72%.
- **Nhiều user loãng lợi ích nhanh**: saving đơn 13% còn 2,89% ở
  8 user nếu nhu cầu expert trùng nhau một nửa; trùng 90% thì còn
  7,65%. Lập lịch cửa sổ là kỹ thuật của chế độ một user / edge,
  khớp kết luận của bài báo.

## Chạy

```bash
python3 -m unittest discover -s tests   # 21 test
python3 benchmarks/bench_moe_routing.py # 10 bảng, ~54 giây
```

## Cấu trúc

- `moe_routing_lab/core.py` — đường cong predictability một mũ / hai
  thang + khớp tham số, mô hình chủ đề ẩn + posterior HMM, recall
  theo horizon, mô hình chi phí cache/prefetch, loãng đa user.
- `tests/test_core.py` — 21 test.
- `benchmarks/bench_moe_routing.py` — 10 bảng số liệu ở trên.
- `docs/notes.md` — ghi chú mô hình hoá và giới hạn.

## English summary

Pure-Python toy simulation of MoE expert-routing predictability
(arXiv:2612.13265). A single exponential fitted to P(1)=0.90 predicts
P(64)=0.063, far below the reported ~0.17 — the decay needs two
timescales (25% fast rho=0.66, 75% slow rho=0.971). In a latent-topic
HMM toy, an exact posterior predictor matches the topic oracle
(recall@32 0.846 vs 0.844 at h=1), so the paper's "predictor recovers
half" gap must come from not-yet-sampled tokens, which the toy lacks.
Window prefetching over a slow link saves only ~1–2% here because a
reactive LRU already captures topic persistence, and indiscriminate
prefetching loses 107% to fetch/evict churn — selectivity, not
predictor quality, is the first-order variable.
