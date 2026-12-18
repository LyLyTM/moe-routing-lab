# Ghi chú mô hình hoá

Nguồn: arXiv:2612.13265 (abstract đối chiếu trực tiếp 2026-12-19).
Số liệu bài báo (90% / 17% / một nửa / 12–14%) là của tác giả, chưa
tự tái lập; mọi số còn lại là của mô hình đồ chơi trong repo này.

## Lựa chọn mô hình

- Predictability dạng đóng: P(h) = base + (1−base)·rho^h với
  base = k/E. Đây là cách đọc đơn giản nhất của hai mốc 90%/17%;
  việc nó không khớp cả hai mốc là phát hiện, không phải lỗi khớp.
- Hai thang: trộn hai mũ, khớp bằng lưới (w, rho_fast) và giải
  rho_slow từ P(1). Họ nghiệm không duy nhất; bộ báo cáo là bộ sai
  số P(64) nhỏ nhất trên lưới 0,01 — đọc nó như "một họ khớp được",
  không phải tham số thật của model nào.
- Chủ đề ẩn: 16 chủ đề, cụm expert cửa sổ trượt chồng lấp (mỗi
  expert thuộc 2 cụm), switch 3%/token, nhiễu router 15% slot.
  Emission posterior xấp xỉ slot độc lập (bỏ qua ràng buộc không
  trùng trong top-k) — đủ cho nhận diện chủ đề.
- Chi phí: expert 64 MB, compute 20 ms/token, cache LRU. Prefetch
  chạy overlap compute cửa sổ trước; miss trong cửa sổ fetch tuần
  tự chặn compute như reactive. Không mô hình hoá băng thông dùng
  chung giữa prefetch và miss, cũng không có độ trễ cố định mỗi
  fetch — cả hai đều làm prefetch kém đi thêm nếu có.

## Giới hạn đã biết

- Predictor ≈ oracle vì chủ đề ẩn suy ra được từ lịch sử; routing
  thật còn phụ thuộc token chưa sample (bài báo: đó là nửa còn lại).
  Muốn mô hình hoá phần đó cần thành phần routing theo token không
  quan sát được trước — để v0.2.
- Saving cửa sổ ~1–2% so với 12–14% của bài báo: baseline reactive
  LRU bền ở đây có thể mạnh hơn baseline của họ, hoặc chế độ cache
  của họ khác (offload toàn bộ / cache không giữ qua cửa sổ).
  Chưa phân biệt được hai khả năng bằng abstract.
- Một lớp MoE duy nhất; routing xuyên lớp (tín hiệu layer k dự đoán
  layer k+1) chưa mô hình hoá.

## Hướng v0.2

- Thành phần routing phụ thuộc token chưa sample để predictor chỉ
  thu hồi một phần predictability như bài báo.
- Baseline cache không bền / offload toàn bộ để đối chiếu chế độ
  12–14%.
- Nhiều lớp: tương quan routing xuyên lớp và prefetch theo lớp.
- Độ trễ cố định mỗi fetch + băng thông dùng chung prefetch/miss.
