"""Mô phỏng tính dự đoán được của expert routing trong MoE.

Cảm hứng từ "How Predictable Is Expert Routing in MoE Models?"
(arXiv:2612.13265): ~90% kích hoạt expert của token kế tiếp dự đoán
được, sau 64 bước còn ~17%; predictor huấn luyện thu hồi ~một nửa
predictability bước kế; lập lịch theo cửa sổ token tiết kiệm 12-14%
thời gian decode mô hình hoá khi cache expert qua liên kết chậm.

Mô hình ở đây là đồ chơi toán thuần, KHÔNG phải tái lập số liệu của
bài báo: một chủ đề ẩn Markov điều khiển phân phối expert, router
lấy mẫu top-k có nhiễu. Ta đo recall của tập expert dự đoán theo
horizon (oracle biết chủ đề thật / predictor lọc posterior HMM /
marginal không điều kiện), rồi gắn mô hình chi phí cache/prefetch
qua liên kết chậm để tìm điểm hoà vốn.

Pure-Python simulation of MoE routing predictability: a latent
Markov topic drives expert distributions; we measure horizon recall
for oracle / HMM-posterior predictor / marginal baselines and price
expert prefetching over a slow link.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import ClassVar


# ------------------------------------------------------------------
# 1. Đường cong predictability dạng đóng (hiệu chuẩn theo bài báo)
# ------------------------------------------------------------------

def predictability(horizon: int, base: float, rho: float) -> float:
    """P(h) = base + (1-base) * rho^h.

    base = tỉ lệ đoán mò (k/E), rho = độ bền của tín hiệu routing
    qua một bước decode.
    """
    if horizon < 0:
        raise ValueError("horizon must be >= 0")
    if not 0.0 <= base < 1.0:
        raise ValueError("base must be in [0, 1)")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    return base + (1.0 - base) * rho ** horizon


def calibrate_rho(p_next: float, base: float) -> float:
    """Giải rho từ predictability bước kế: rho = (P(1)-base)/(1-base)."""
    if not base < p_next <= 1.0:
        raise ValueError("need base < p_next <= 1")
    return (p_next - base) / (1.0 - base)


def implied_horizon(p_target: float, base: float, rho: float) -> float:
    """Horizon mà P(h) chạm p_target (nghịch đảo dạng đóng)."""
    if not base < p_target < 1.0:
        raise ValueError("need base < p_target < 1")
    return math.log((p_target - base) / (1.0 - base)) / math.log(rho)


def predictor_recovery(p_oracle: float, base: float, quality: float) -> float:
    """Predictor thu hồi `quality` phần predictability vượt đoán mò."""
    if not 0.0 <= quality <= 1.0:
        raise ValueError("quality must be in [0, 1]")
    return base + quality * (p_oracle - base)


def predictability_two_scale(horizon: int, base: float, weight: float,
                             rho_fast: float, rho_slow: float) -> float:
    """P(h) hai thang thời gian: trộn thành phần tắt nhanh + bền lâu."""
    return base + (1.0 - base) * (
        weight * rho_fast ** horizon
        + (1.0 - weight) * rho_slow ** horizon)


def fit_two_scale(p_next: float, p_far: float, far_horizon: int,
                  base: float) -> tuple[float, float, float]:
    """Khớp (weight, rho_fast, rho_slow) với P(1) và P(far) bằng lưới.

    Một mũ duy nhất khớp P(1)=0,90 sẽ dự đoán P(64) thấp hơn hẳn
    0,17 quan sát được: đuôi routing bền hơn mũ đơn, cần thành phần
    chậm. Trả bộ tham số sai số khớp nhỏ nhất trên lưới mịn.
    """
    best = None
    for wi in range(1, 100):
        w = wi / 100.0
        for rfi in range(50, 100):
            rf = rfi / 100.0
            # giải rho_slow từ P(1): w*rf + (1-w)*rs = (p_next-base)/(1-base)
            target1 = (p_next - base) / (1.0 - base)
            rs = (target1 - w * rf) / (1.0 - w)
            if not 0.0 <= rs < 1.0:
                continue
            err = abs(predictability_two_scale(far_horizon, base, w, rf, rs)
                      - p_far)
            if best is None or err < best[0]:
                best = (err, w, rf, rs)
    if best is None:
        raise ValueError("no two-scale fit in grid")
    _, w, rf, rs = best
    return w, rf, rs


# ------------------------------------------------------------------
# 2. Mô hình chủ đề ẩn + router top-k
# ------------------------------------------------------------------

@dataclass(frozen=True)
class TopicModel:
    """T chủ đề, mỗi chủ đề ưa một cụm expert; router nhiễu epsilon."""

    n_topics: int = 16
    n_experts: int = 128
    top_k: int = 8
    switch_prob: float = 0.03      # xác suất đổi chủ đề mỗi token
    noise: float = 0.15            # tỉ lệ slot top-k lấy ngẫu nhiên đều
    cluster_size: int = 16         # số expert ưa thích mỗi chủ đề
    seed: int = 0

    def __post_init__(self) -> None:
        if self.top_k > self.n_experts:
            raise ValueError("top_k > n_experts")
        if self.cluster_size > self.n_experts:
            raise ValueError("cluster_size > n_experts")
        if not 0.0 <= self.switch_prob <= 1.0:
            raise ValueError("switch_prob out of range")
        if not 0.0 <= self.noise <= 1.0:
            raise ValueError("noise out of range")

    def clusters(self) -> list[frozenset[int]]:
        """Cụm expert ưa thích: cửa sổ trượt chồng lấp theo chủ đề."""
        step = max(1, self.n_experts // self.n_topics)
        out = []
        for t in range(self.n_topics):
            start = (t * step) % self.n_experts
            out.append(frozenset(
                (start + i) % self.n_experts
                for i in range(self.cluster_size)))
        return out

    _probs_cache: ClassVar[dict] = {}

    def expert_probs(self, topic: int) -> list[float]:
        key = (self, topic)
        if key in TopicModel._probs_cache:
            return TopicModel._probs_cache[key]
        """Xác suất một slot top-k rơi vào từng expert, cho chủ đề."""
        cluster = self.clusters()[topic]
        p_in = (1.0 - self.noise) / self.cluster_size \
            + self.noise / self.n_experts
        p_out = self.noise / self.n_experts
        probs = [p_in if e in cluster else p_out
                 for e in range(self.n_experts)]
        TopicModel._probs_cache[key] = probs
        return probs

    def marginal_probs(self) -> list[float]:
        """Phân phối expert không điều kiện (chủ đề đều)."""
        acc = [0.0] * self.n_experts
        for t in range(self.n_topics):
            for e, p in enumerate(self.expert_probs(t)):
                acc[e] += p / self.n_topics
        return acc

    def simulate(self, n_tokens: int) -> tuple[list[int], list[frozenset[int]]]:
        """Sinh chuỗi (chủ đề, tập expert top-k) có seed cố định."""
        rng = random.Random(self.seed)
        clusters = [sorted(c) for c in self.clusters()]
        topic = rng.randrange(self.n_topics)
        topics: list[int] = []
        routed: list[frozenset[int]] = []
        for _ in range(n_tokens):
            if rng.random() < self.switch_prob:
                topic = rng.randrange(self.n_topics)
            chosen: set[int] = set()
            while len(chosen) < self.top_k:
                if rng.random() < self.noise:
                    chosen.add(rng.randrange(self.n_experts))
                else:
                    chosen.add(rng.choice(clusters[topic]))
            topics.append(topic)
            routed.append(frozenset(chosen))
        return topics, routed

    # -- lọc posterior HMM chính xác trên lịch sử routing ----------
    def posterior(self, history: list[frozenset[int]]) -> list[float]:
        """P(chủ đề hiện tại | lịch sử expert đã quan sát)."""
        probs = [self.expert_probs(t) for t in range(self.n_topics)]
        belief = [1.0 / self.n_topics] * self.n_topics
        stay = 1.0 - self.switch_prob
        for observed in history:
            # transition: ở lại với prob stay, nhảy đều chủ đề khác
            total = sum(belief)
            belief = [stay * b + self.switch_prob * total / self.n_topics
                      for b in belief]
            # emission: tích xác suất các expert quan sát (xấp xỉ slot
            # độc lập; hằng số chuẩn hoá triệt tiêu khi normalize)
            for t in range(self.n_topics):
                like = 1.0
                for e in observed:
                    like *= probs[t][e]
                belief[t] *= like
            s = sum(belief)
            belief = [b / s for b in belief]
        return belief

    def propagate(self, belief: list[float], horizon: int) -> list[float]:
        """Đẩy belief về phía trước `horizon` bước (trộn về đều)."""
        stay = (1.0 - self.switch_prob) ** horizon
        uniform = 1.0 / self.n_topics
        return [stay * b + (1.0 - stay) * uniform for b in belief]

    def predicted_probs(self, belief: list[float]) -> list[float]:
        acc = [0.0] * self.n_experts
        for t, w in enumerate(belief):
            if w == 0.0:
                continue
            for e, p in enumerate(self.expert_probs(t)):
                acc[e] += w * p
        return acc


def top_m(probs: list[float], m: int) -> frozenset[int]:
    order = sorted(range(len(probs)), key=lambda e: (-probs[e], e))
    return frozenset(order[:m])


def recall(predicted: frozenset[int], actual: frozenset[int]) -> float:
    if not actual:
        raise ValueError("actual set empty")
    return len(predicted & actual) / len(actual)


def horizon_recalls(model: TopicModel, horizons: list[int],
                    budget: int, n_tokens: int = 4000,
                    warmup: int = 64, history_len: int = 32) -> dict[int, dict[str, float]]:
    """Recall@budget trung bình theo horizon cho 3 chiến lược.

    oracle: biết chủ đề thật hiện tại, propagate đúng động học.
    predictor: posterior HMM từ lịch sử routing tới hiện tại.
    marginal: phân phối không điều kiện (không dùng lịch sử).
    """
    topics, routed = model.simulate(n_tokens)
    marginal_set = top_m(model.marginal_probs(), budget)
    sums = {h: {"oracle": 0.0, "predictor": 0.0, "marginal": 0.0, "n": 0}
            for h in horizons}
    max_h = max(horizons)
    for t in range(warmup, n_tokens - max_h):
        belief = model.posterior(routed[max(0, t - history_len + 1):t + 1])
        oracle_belief = [0.0] * model.n_topics
        oracle_belief[topics[t]] = 1.0
        for h in horizons:
            actual = routed[t + h]
            pred_set = top_m(model.predicted_probs(
                model.propagate(belief, h)), budget)
            oracle_set = top_m(model.predicted_probs(
                model.propagate(oracle_belief, h)), budget)
            row = sums[h]
            row["oracle"] += recall(oracle_set, actual)
            row["predictor"] += recall(pred_set, actual)
            row["marginal"] += recall(marginal_set, actual)
            row["n"] += 1
    return {h: {k: (v / row["n"] if k != "n" else v)
                for k, v in row.items()}
            for h, row in sums.items()}


# ------------------------------------------------------------------
# 3. Mô hình chi phí cache / prefetch qua liên kết chậm
# ------------------------------------------------------------------

@dataclass(frozen=True)
class LinkCost:
    """Chi phí decode một user, expert nằm ở bộ nhớ chậm qua liên kết."""

    expert_mb: float = 64.0        # kích thước một expert (MB)
    bandwidth_mb_s: float = 2000.0  # băng thông liên kết chậm
    compute_s: float = 0.020       # thời gian compute mỗi token (s)
    cache_experts: int = 32        # sức chứa cache expert cục bộ

    def fetch_s(self, n_experts: float) -> float:
        return n_experts * self.expert_mb / self.bandwidth_mb_s


def window_union_size(model: TopicModel, window: int,
                      trials: int = 400) -> float:
    """Số expert phân biệt trung bình trong một cửa sổ `window` token."""
    _, routed = model.simulate(trials * window)
    total = 0
    for i in range(trials):
        union: set[int] = set()
        for s in routed[i * window:(i + 1) * window]:
            union |= s
        total += len(union)
    return total / trials


def decode_time_per_token(model: TopicModel, cost: LinkCost,
                          window: int, predictor_quality: float,
                          n_tokens: int = 6000,
                          min_expected_uses: float = 2.0) -> dict[str, float]:
    """Thời gian/token: reactive (fetch khi miss) vs lập lịch cửa sổ.

    Cả hai cùng cache LRU sức chứa C và cùng chuỗi routing. Reactive:
    miss fetch tuần tự chặn compute. Window: đầu mỗi cửa sổ W token,
    predictor nạp trước tập expert dự đoán (posterior HMM tại đầu
    cửa sổ, propagate giữa cửa sổ; quality q = tỉ lệ ngân sách cache
    dành cho dự đoán, phần còn lại theo marginal) — fetch prefetch
    chạy overlap compute của cửa sổ trước, chỉ phần vượt mới lộ stall;
    miss còn lại trong cửa sổ fetch tuần tự như reactive.
    """
    topics, routed = model.simulate(n_tokens)
    del topics

    def run(planned: bool) -> tuple[float, float]:
        cache: list[int] = []
        cached: set[int] = set()
        stall = 0.0
        prefetched = 0

        def touch(e: int) -> None:
            if e in cached:
                cache.remove(e)
            elif len(cache) >= cost.cache_experts:
                cached.discard(cache.pop(0))
            cache.append(e)
            cached.add(e)

        for start in range(0, n_tokens, window):
            chunk = routed[start:start + window]
            if planned:
                history = routed[max(0, start - 32):start]
                belief = model.posterior(history) if history else \
                    [1.0 / model.n_topics] * model.n_topics
                mid = model.propagate(belief, window // 2)
                probs = model.predicted_probs(mid)
                marginal = model.marginal_probs()
                blended = [predictor_quality * p
                           + (1.0 - predictor_quality) * marginal[e]
                           for e, p in enumerate(probs)]
                # Chỉ prefetch expert kỳ vọng được dùng >= ngưỡng lần
                # trong cửa sổ: nạp cả top-C mỗi cửa sổ gây churn
                # fetch/evict lớn hơn mọi lợi ích overlap.
                order = sorted(range(model.n_experts),
                               key=lambda e: (-blended[e], e))
                want = []
                for e in order:
                    expected_uses = window * (
                        1.0 - (1.0 - blended[e]) ** model.top_k)
                    if expected_uses < min_expected_uses:
                        break
                    if e not in cached:
                        want.append(e)
                    if len(want) >= cost.cache_experts:
                        break
                fetch = cost.fetch_s(len(want))
                stall += max(0.0, fetch - cost.compute_s * window)
                prefetched += len(want)
                for e in want:
                    touch(e)
            for actual in chunk:
                misses = [e for e in actual if e not in cached]
                stall += cost.fetch_s(len(misses))
                for e in actual:
                    touch(e)
        return cost.compute_s + stall / n_tokens, prefetched / n_tokens

    reactive, _ = run(planned=False)
    planned_t, prefetch_per_token = run(planned=True)
    return {
        "reactive_s": reactive,
        "window_s": planned_t,
        "saving_frac": 1.0 - planned_t / reactive,
        "prefetch_per_token": prefetch_per_token,
    }


def breakeven_bandwidth(model: TopicModel, cost: LinkCost, window: int,
                        predictor_quality: float,
                        target_saving: float = 0.0) -> float:
    """Băng thông mà saving của lập lịch cửa sổ chạm target (bisection).

    Liên kết càng nhanh, reactive càng ít stall nên lợi ích prefetch
    càng nhỏ: saving đơn điệu giảm theo băng thông.
    """
    lo, hi = 10.0, 1.0e7
    def saving(bw: float) -> float:
        c = LinkCost(cost.expert_mb, bw, cost.compute_s, cost.cache_experts)
        return decode_time_per_token(model, c, window,
                                     predictor_quality)["saving_frac"]
    if saving(lo) < target_saving:
        return lo
    if saving(hi) > target_saving:
        return hi
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        if saving(mid) > target_saving:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def batch_dilution(saving_single: float, n_users: int,
                   overlap: float = 0.5) -> float:
    """Nhiều user dùng chung cache/liên kết: lợi ích mỗi user loãng đi.

    overlap = phần nhu cầu expert trùng nhau giữa các user; phần
    không trùng tranh chấp cache nên saving chia cho
    1 + (n-1)(1-overlap).
    """
    if n_users < 1:
        raise ValueError("n_users >= 1")
    return saving_single / (1.0 + (n_users - 1) * (1.0 - overlap))
