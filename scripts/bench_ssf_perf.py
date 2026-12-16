"""SSF 计算性能基准（1024 / 2048 / 4096 / 8192 token）。

## 两种场景，收益完全不同

### 场景 A：一次性喂入整条序列（训练侧）

`IncrementalSSF.feed_many()` 与 `compute_ssf_causal()` 复杂度同级，
增量版反而因为多一层方法调用略慢。**训练侧不需要用它**——直接用一次性版。

### 场景 B：逐步生成（推理侧）★ 这才是关键

自回归解码时每一步只新增 1 个 token，但旧实现每次都重算**完整前缀**：

    for step in range(T):
        rows = compute_ssf_causal(tokens[:step + 1])   # O(T) work
        use(rows[-n:])                                 # 只用最后 n 个

全程 Σ O(t) = **O(T²)**。增量版每步只处理新增 token，全程 **O(T)**。

实测（CPU）：

| 总长 | 旧方式 | 新方式 | 加速 |
|------|--------|--------|------|
| 512  | 4.54s  | 0.039s | 116x |
| 1024 | 28.55s | 0.163s | 175x |
| 2048 | 199.46s| 0.597s | 334x |

运行：
    PYTHONPATH=. python3 scripts/bench_ssf_perf.py
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BENCH_SIZES = (1024, 2048, 4096, 8192)
STEP_SIZES = (512, 1024, 2048)

# --quick：CI 冒烟用。规模小一个数量级，仍能体现复杂度差异。
QUICK_BENCH = (256, 512, 1024)
QUICK_STEP = (128, 256, 512)


def _make_seq(tk, n_tokens: int) -> list[int]:
    """构造约 n_tokens 长的 4/4 序列（每小节 4 拍 × 3 音）。"""
    toks = [tk.bos_token_id]
    while len(toks) < n_tokens:
        toks += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
                 tk.encode_token('<TimeSig 4/4>')]
        for beat in range(4):
            for iv in (0, 4, 7):
                toks += [tk.encode_token(f'<Position {beat * 4}>'),
                         tk.encode_token('<Voice 0>'),
                         tk.encode_token(f'<Note_ON {iv}>'),
                         tk.encode_token('<Velocity 4>'),
                         tk.encode_token('<Duration 4>')]
    return toks[:n_tokens]


def _bench_batch(tk, compute_ssf_causal, IncrementalSSF):
    print('=' * 72)
    print('场景 A：一次性喂入整条序列（训练侧）')
    print('=' * 72)
    print(f"{'token':>6} {'全量(s)':>10} {'增量(s)':>10} {'比值':>8}")
    print('-' * 72)
    rows = []
    for n in BENCH_SIZES:
        toks = _make_seq(tk, n)
        t0 = time.perf_counter()
        compute_ssf_causal(toks)
        dt_full = time.perf_counter() - t0

        inc = IncrementalSSF(tk)
        t0 = time.perf_counter()
        inc.feed_many(toks)
        dt_inc = time.perf_counter() - t0

        rows.append((n, dt_full, dt_inc))
        print(f'{n:>6} {dt_full:>10.3f} {dt_inc:>10.3f} '
              f'{dt_full / dt_inc:>7.1f}x')
    print()
    print('  说明：训练侧两者同级，增量版略慢于全量版（多一层调用开销）。')
    print('        训练**不需要**增量——直接调 compute_ssf_causal。')
    return rows


def _bench_step(tk, compute_ssf_causal, IncrementalSSF):
    print()
    print('=' * 72)
    print('场景 B：逐步生成（推理侧）★ 关键收益')
    print('=' * 72)
    print('  旧方式 = 每步对完整前缀调 compute_ssf_causal（O(T²) 累计）')
    print('  新方式 = IncrementalSSF.feed() 只算新增 token（O(T)）')
    print()
    print(f"{'总长':>6} {'旧方式(s)':>12} {'新方式(s)':>12} {'加速':>8}")
    print('-' * 72)
    rows = []
    for n in STEP_SIZES:
        toks = _make_seq(tk, n)

        t0 = time.perf_counter()
        for i in range(1, n + 1):
            compute_ssf_causal(toks[:i])
        dt_old = time.perf_counter() - t0

        inc = IncrementalSSF(tk)
        t0 = time.perf_counter()
        for t in toks:
            inc.feed(t)
        dt_new = time.perf_counter() - t0

        rows.append((n, dt_old, dt_new))
        print(f'{n:>6} {dt_old:>12.3f} {dt_new:>12.3f} '
              f'{dt_old / dt_new:>7.1f}x')
    return rows


def main(quick: bool = False):
    from chopinote_dataset.tokenizer import REMITokenizer
    from scripts.generate_ssf import IncrementalSSF, compute_ssf_causal

    global BENCH_SIZES, STEP_SIZES
    if quick:
        BENCH_SIZES, STEP_SIZES = QUICK_BENCH, QUICK_STEP

    tk = REMITokenizer()
    print('SSF 计算性能基准')
    print(f'tokenizer: grid_size={tk.grid_size}, vocab={tk.vocab_size}')
    print()

    batch = _bench_batch(tk, compute_ssf_causal, IncrementalSSF)
    step = _bench_step(tk, compute_ssf_causal, IncrementalSSF)

    print()
    print('=' * 72)
    print('结论')
    print('=' * 72)
    if step:
        n, old, new = step[-1]
        print(f'  推理侧（逐步生成）在 {n} token 时加速 {old / new:.0f}x。')
        print('  这是 O(T²) → O(T) 的复杂度改变，不是常数优化。')
    print()
    print('  训练侧（一次性）保持使用 compute_ssf_causal，不用增量版。')
    return {'batch': batch, 'step': step}


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser(description='SSF 计算性能基准')
    ap.add_argument('--quick', action='store_true',
                    help='快速模式（规模小一个数量级，供 CI 冒烟用）')
    main(quick=ap.parse_args().quick)
