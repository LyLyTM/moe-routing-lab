"""Benchmark mô phỏng predictability của MoE routing.

Chạy: python3 benchmarks/bench_moe_routing.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from moe_routing_lab.core import (  # noqa: E402
    LinkCost, TopicModel, batch_dilution, calibrate_rho,
    decode_time_per_token, fit_two_scale, horizon_recalls,
    implied_horizon, predictability, predictability_two_scale,
    predictor_recovery, window_union_size,
)

BASE = 8 / 128


def main() -> None:
    t0 = time.time()
    print("== 1. Hiệu chuẩn đường cong predictability (base=k/E=0,0625) ==")
    rho = calibrate_rho(0.90, BASE)
    w, rf, rs = fit_two_scale(0.90, 0.17, 64, BASE)
    print(f"một mũ khớp P(1)=0,90: rho={rho:.4f}, P(64) dự đoán="
          f"{predictability(64, BASE, rho):.3f} (bài báo ~0,17), "
          f"chạm 0,17 tại h={implied_horizon(0.17, BASE, rho):.1f}")
    print(f"hai thang khớp cả hai mốc: w={w:.2f} rho_fast={rf:.2f} "
          f"rho_slow={rs:.4f}")
    for h in (1, 2, 4, 8, 16, 32, 64, 128):
        print(f"  h={h:>3}  một-mũ={predictability(h, BASE, rho):.3f}  "
              f"hai-thang={predictability_two_scale(h, BASE, w, rf, rs):.3f}  "
              f"predictor q=0,5 (hai-thang)="
              f"{predictor_recovery(predictability_two_scale(h, BASE, w, rf, rs), BASE, 0.5):.3f}")

    model = TopicModel()
    print("\n== 2. Recall@32 theo horizon (mô hình chủ đề ẩn) ==")
    r = horizon_recalls(model, [1, 2, 4, 8, 16, 32, 64], budget=32,
                        n_tokens=4000)
    for h, row in r.items():
        print(f"  h={h:>2}  oracle={row['oracle']:.3f}  "
              f"predictor={row['predictor']:.3f}  "
              f"marginal={row['marginal']:.3f}")

    print("\n== 3. Ngân sách cache dự đoán (recall@budget, h=1/16) ==")
    for budget in (8, 16, 32, 64):
        r = horizon_recalls(model, [1, 16], budget=budget, n_tokens=3000)
        print(f"  budget={budget:>2}  h=1 predictor={r[1]['predictor']:.3f}  "
              f"h=16 predictor={r[16]['predictor']:.3f}  "
              f"h=1 marginal={r[1]['marginal']:.3f}")

    print("\n== 4. Độ bền chủ đề / nhiễu router (recall predictor h=1/64) ==")
    for switch in (0.005, 0.03, 0.1, 0.3):
        m = TopicModel(switch_prob=switch)
        r = horizon_recalls(m, [1, 64], budget=32, n_tokens=3000)
        print(f"  switch={switch:<5} h=1 {r[1]['predictor']:.3f}  "
              f"h=64 {r[64]['predictor']:.3f}")
    for noise in (0.0, 0.15, 0.4, 0.7):
        m = TopicModel(noise=noise)
        r = horizon_recalls(m, [1, 64], budget=32, n_tokens=3000)
        print(f"  noise={noise:<5} h=1 {r[1]['predictor']:.3f}  "
              f"h=64 {r[64]['predictor']:.3f}")

    print("\n== 5. Hợp expert trong cửa sổ token ==")
    for window in (1, 4, 8, 16, 32, 64):
        print(f"  W={window:>2}  union={window_union_size(model, window, trials=100):.1f} expert"
              f"  ({window_union_size(model, window, trials=100) / window:.2f}/token)")

    print("\n== 6. Lập lịch cửa sổ vs reactive (cache=32, q=0,5) ==")
    for bw in (500, 2000, 8000, 32000):
        for window in (8, 16, 32):
            d = decode_time_per_token(
                model, LinkCost(bandwidth_mb_s=float(bw)), window, 0.5,
                n_tokens=4000)
            print(f"  BW={bw:>5} MB/s W={window:>2}  reactive="
                  f"{d['reactive_s'] * 1000:.1f}ms  window="
                  f"{d['window_s'] * 1000:.1f}ms  saving="
                  f"{d['saving_frac'] * 100:+.2f}%  prefetch/token="
                  f"{d['prefetch_per_token']:.2f}")

    print("\n== 7. Ngưỡng prefetch chọn lọc (BW=2000, W=16) ==")
    for meu in (0.5, 1.0, 2.0, 4.0):
        d = decode_time_per_token(model, LinkCost(), 16, 0.5,
                                  n_tokens=4000, min_expected_uses=meu)
        print(f"  min_expected_uses={meu:<4} saving="
              f"{d['saving_frac'] * 100:+.2f}%  prefetch/token="
              f"{d['prefetch_per_token']:.2f}")

    print("\n== 8. Sức chứa cache (BW=2000, W=16, q=0,5) ==")
    for cache in (8, 16, 32, 64, 96):
        d = decode_time_per_token(
            model, LinkCost(cache_experts=cache), 16, 0.5, n_tokens=4000)
        print(f"  cache={cache:>2}  reactive={d['reactive_s'] * 1000:.1f}ms"
              f"  saving={d['saving_frac'] * 100:+.2f}%")

    print("\n== 9. Chất lượng predictor (BW=2000, W=16) ==")
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        d = decode_time_per_token(model, LinkCost(), 16, q, n_tokens=4000)
        print(f"  q={q:<4} saving={d['saving_frac'] * 100:+.2f}%  "
              f"prefetch/token={d['prefetch_per_token']:.2f}")

    print("\n== 10. Loãng lợi ích khi nhiều user (saving đơn 13%) ==")
    for n in (1, 2, 4, 8, 16):
        print(f"  users={n:>2}  overlap=0,5 saving="
              f"{batch_dilution(0.13, n) * 100:.2f}%  overlap=0,9 saving="
              f"{batch_dilution(0.13, n, overlap=0.9) * 100:.2f}%")

    print(f"\nTổng thời gian benchmark: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
