#!/usr/bin/env python3
"""
Fig + Func 标注精度审计 — 随机抽样 10 首，独立重算后对比。

用法:
  python scripts/audit_fig_func_sample.py \
      --lmdb-path /root/autodl-tmp/data/processed/lmdb/chopinote_v0.3.4.lmdb \
      --num-samples 10
"""
import sys, os, random, argparse, struct
from collections import Counter
from pathlib import Path

# scripts/ 不是包；从仓库根或任意 CWD 直接运行脚本时，仓库根必须可 import。
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ── Tokenizer constants ─────────────────────────────────────
def _get_constants():
    from chopinote_dataset.tokenizer import REMITokenizer
    t = REMITokenizer(32, 8)

    tonic_ids = {t.encode_token(f'<Tonic {n}>'): n for n in t.TONIC_NAMES}
    voice_ids = {t.encode_token(f'<Voice {v}>'): v for v in range(len(t.VOICE_NAMES))}
    note_ids = [t.encode_token(f'<Note_ON {i}>') for i in range(-60, 61)]
    # grid 32（v0.4.2）：Position 词表上界是 t.grid_size，不是 16。
    pos_ids = [t.encode_token(f'<Position {i}>') for i in range(t.grid_size)]
    bar_id = t.bar_token_id

    return {
        'tonic_ids': tonic_ids,
        'voice_ids': voice_ids,
        'note_min': min(note_ids),
        'note_max': max(note_ids),
        'note_zero': t.encode_token('<Note_ON 0>'),
        'pos_min': min(pos_ids),
        'pos_max': max(pos_ids),
        'bar_id': bar_id,
    }


# ═══════════════════════════════════════════════════════════════
# Fig 重算（复用 generate_fig 的权威实现）
# ═══════════════════════════════════════════════════════════════
#
# 这里曾有一份与 generate_fig.py 并行维护的旧分类实现（classify_window /
# _is_alberti / _is_stride / _is_waltz，pos 只建到 15、强拍硬编码 `pos%4==0`、
# 按 voice 分别分类）。v0.4.2-fix38 把 generate_fig 改为「合并所有 voice 的
# 全小节分类 + 拍号感知强拍」后，这份副本没同步：同一 seed 上 stored=4
# (stride) 而重算=1 (block)，审计必然报假 mismatch。
#
# 审计要校验的是「LMDB 里存的标注是否与当前分类器一致」，不是再实现一遍
# 分类器。所以直接调用 scripts.generate_fig.classify_tokens，避免第二份事实源。

FIG_NAMES = {
    1:'block',2:'alberti',3:'arpeggio',4:'stride',5:'octave_tremolo',
    6:'walking_bass',7:'countermelody',8:'pedal',9:'waltz',
    10:'broken_octave',11:'tremolo'
}


def recompute_fig(ids, C=None):
    """重算 fig：直接复用 generate_fig.classify_tokens（唯一权威分类器）。

    C 仅为兼容既有调用签名保留（当前实现不再需要手工解析 token）。
    """
    del C  # 未使用：分类与拍号解析全部交给 generate_fig
    import scripts.generate_fig as gen_fig

    gen_fig._init_constants()
    data = gen_fig.classify_tokens(list(ids))
    return data.get('bar_figs', {})


def audit_fig(file_id, tokens, stored_fig, C):
    """对比存储的 fig 与独立重算结果。"""
    recomputed = recompute_fig(tokens, C)
    stored_bar_figs = stored_fig.get('bar_figs', {}) if stored_fig else {}

    all_bars = set(recomputed.keys()) | set(stored_bar_figs.keys())
    if not all_bars:
        return {'status': 'empty', 'match_rate': 1.0, 'details': [], 'issues': []}

    matches = 0
    mismatches = 0
    missing_in_stored = 0
    missing_in_recomputed = 0
    details = []
    issues = []

    for b_str in sorted(all_bars, key=int)[:10]:
        b = int(b_str)
        r_voices = recomputed.get(b_str, {})
        s_voices = stored_bar_figs.get(b_str, {})

        for v_str in set(r_voices.keys()) | set(s_voices.keys()):
            r_fig = r_voices.get(v_str)
            s_fig = s_voices.get(v_str)

            if r_fig is not None and s_fig is not None:
                if r_fig == s_fig:
                    matches += 1
                else:
                    mismatches += 1
                    details.append({
                        'bar': b, 'voice': int(v_str),
                        'stored': FIG_NAMES.get(s_fig, str(s_fig)),
                        'recomputed': FIG_NAMES.get(r_fig, str(r_fig)),
                    })
                    issues.append(f"Bar{b} V{v_str}: stored={FIG_NAMES.get(s_fig,'?')} recomputed={FIG_NAMES.get(r_fig,'?')}")
            elif r_fig is None:
                missing_in_recomputed += 1
            else:
                missing_in_stored += 1

    total_compared = matches + mismatches
    match_rate = matches / max(1, total_compared)

    return {
        'status': 'ok',
        'total_bars_compared': total_compared,
        'matches': matches,
        'mismatches': mismatches,
        'match_rate': round(match_rate, 3),
        'missing_in_stored': missing_in_stored,
        'missing_in_recomputed': missing_in_recomputed,
        'details': details[:5],
        'issues': issues[:5],
    }


# ═══════════════════════════════════════════════════════════════
# Func v3 重算（复用 annotate_function 的权威实现）
# ═══════════════════════════════════════════════════════════════
#
# 这里同样曾有一份与 annotate_function.py 并行维护的旧 v3 副本：单模板
# FUNCTION_TEMPLATES、RATIO_THRESHOLD=1.20、_MARKOV_WEIGHT=0.2、手写
# MARKOV_TRANSITION，且不区分 bar/beat 模板、无平局检测、无 func_distinct。
# v0.4.2-fix37~43 对 annotate_function 连续校准后，这份副本全部过时——
# 审计会报出大量假 mismatch。
#
# 现在直接调用 scripts.annotate_function.annotate_from_ssf（唯一权威实现）。


def _section_start_bars(ssf_data: dict) -> list[int]:
    """First bar index of each section, index-aligned with tonic_fields.

    Mirrors annotate_function._section_start_bars so this audit stays an
    independent check of the same contract. `section_boundaries` holds TOKEN
    offsets and must never be compared against bar numbers.
    """
    starts = ssf_data.get('section_start_bars')
    if starts is None:
        raise ValueError(
            'SSF data has no section_start_bars (schema_version '
            f"{ssf_data.get('schema_version', '<missing>')}). "
            'Regenerate the SSF annotation with scripts/generate_ssf.py.'
        )
    starts = sorted({int(b) for b in starts})
    if not starts or starts[0] != 0:
        starts = [0] + starts
    return starts


def recompute_func(ssf_data):
    """重算 func v3：直接复用 annotate_function.annotate_from_ssf。

    保留 `_section_start_bars` 的 schema 校验（无 section_start_bars 时抛
    ValueError，由调用方按 schema_mismatch 上报）。
    """
    _section_start_bars(ssf_data)
    import scripts.annotate_function as ann_func

    return ann_func.annotate_from_ssf(ssf_data)


def audit_func(file_id, ssf_data, stored_func):
    """对比存储的 func v3 与独立重算结果。"""
    if ssf_data is None:
        return {'status': 'skip', 'reason': 'no_ssf', 'issues': []}
    stored_func = stored_func or {}

    recomputed = recompute_func(ssf_data)

    # 对比 section_funcs
    s_secs = {(e['section'], e['func']) for e in stored_func.get('section_funcs', [])}
    r_secs = {(e['section'], e['func']) for e in recomputed['section_funcs']}
    sec_match = len(s_secs & r_secs) / max(1, len(s_secs | r_secs))

    # 对比 bar_funcs
    s_bars = {e['bar']: e['func'] for e in stored_func.get('bar_funcs', [])}
    r_bars = {e['bar']: e['func'] for e in recomputed['bar_funcs']}
    bar_matches = sum(1 for b in s_bars if s_bars.get(b) == r_bars.get(b))
    bar_total = len(s_bars)
    bar_match_rate = bar_matches / max(1, bar_total)

    # 对比 beat_funcs
    s_beats = {(e['bar'], e['pos']): e['func'] for e in stored_func.get('beat_funcs', [])}
    r_beats = {(e['bar'], e['pos']): e['func'] for e in recomputed['beat_funcs']}
    beat_matches = sum(1 for k in s_beats if s_beats.get(k) == r_beats.get(k))
    beat_total = len(s_beats)
    beat_match_rate = beat_matches / max(1, beat_total)

    issues = []
    if bar_match_rate < 0.9:
        issues.append(f"Bar func mismatch: {bar_matches}/{bar_total} ({bar_match_rate:.1%})")
    if beat_match_rate < 0.9:
        issues.append(f"Beat func mismatch: {beat_matches}/{beat_total} ({beat_match_rate:.1%})")

    # v3 统计
    beat_func_dist = Counter(e['func'] for e in stored_func.get('beat_funcs', []))
    bar_func_dist = Counter(e['func'] for e in stored_func.get('bar_funcs', []))
    beat_func_pct = (beat_total - beat_func_dist.get('non-func', 0)) / max(1, beat_total)

    # ratio 分布
    ratios = [e.get('ratio', 0) for e in stored_func.get('beat_funcs', [])
              if e['func'] != 'non-func']
    avg_ratio = sum(ratios) / len(ratios) if ratios else 0

    # Markov transitions
    transitions = Counter()
    for i in range(len(stored_func.get('beat_funcs', [])) - 1):
        f1 = stored_func['beat_funcs'][i]['func']
        f2 = stored_func['beat_funcs'][i+1]['func']
        if f1 != 'non-func' and f2 != 'non-func':
            transitions[f'{f1}->{f2}'] += 1

    return {
        'status': 'ok',
        'section_match': round(sec_match, 3),
        'bar_match_rate': round(bar_match_rate, 3),
        'beat_match_rate': round(beat_match_rate, 3),
        'bar_total': bar_total,
        'beat_total': beat_total,
        'beat_func_pct': round(beat_func_pct, 3),
        'avg_ratio': round(avg_ratio, 2),
        'beat_func_distribution': dict(beat_func_dist.most_common()),
        'bar_func_distribution': dict(bar_func_dist.most_common()),
        'top_transitions': dict(transitions.most_common(5)),
        'issues': issues,
    }


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def _resolve_progress_file(lmdb_path: str, filename: str) -> str:
    """进度文件路径：CHOPINOTE_PROGRESS_DIR → `<lmdb_dir>/.progress/` → /tmp。

    与 generate_ssf.py / generate_fig.py / audit_ssf_sample.py 同规则。
    原先硬编码 `/root/autodl-tmp/func_done.txt`，在非 AutoDL 环境直接
    FileNotFoundError。
    """
    prog_dir = os.environ.get('CHOPINOTE_PROGRESS_DIR') or os.path.join(
        os.path.dirname(os.path.abspath(lmdb_path)), '.progress')
    try:
        os.makedirs(prog_dir, exist_ok=True)
    except OSError:
        prog_dir = os.path.join('/tmp', 'chopinote_progress')
        os.makedirs(prog_dir, exist_ok=True)
    return os.path.join(prog_dir, filename)


def _scan_lmdb_ids(store, dtype: str) -> list[str]:
    """从 LMDB 扫描已写 `v6:<file_id>:<dtype>` 的 file_id（升序去重）。"""
    from chopinote_dataset.lmdb_store import LMDBStore

    ids: list[str] = []
    seen: set[str] = set()
    with store.env.begin(db=store.main_db) as txn:
        cursor = txn.cursor()
        prefix = LMDBStore.version_prefix()
        if cursor.set_range(prefix):
            for key, _ in cursor:
                if not key.startswith(prefix):
                    break
                parts = key.decode('utf-8').split(':')
                if len(parts) >= 3 and parts[2] == dtype:
                    fid = parts[1]
                    if fid not in seen:
                        seen.add(fid)
                        ids.append(fid)
        cursor.close()
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lmdb-path', required=True)
    ap.add_argument('--num-samples', type=int, default=10)
    ap.add_argument('--seed', type=int, default=123)
    args = ap.parse_args()

    if not os.path.isdir(args.lmdb_path):
        print(f"ERROR: LMDB 路径不存在: {args.lmdb_path}")
        sys.exit(1)

    C = _get_constants()

    from chopinote_dataset.lmdb_store import LMDBStore

    store = LMDBStore.open(args.lmdb_path, readonly=True, map_size=350 * 1024**3)

    # Phase 1: 抽样
    print("=" * 60)
    print("[Phase 1] 抽样...")

    DONE_FILE = _resolve_progress_file(args.lmdb_path, 'func_done.txt')
    done_ids = []
    if os.path.exists(DONE_FILE):
        with open(DONE_FILE) as f:
            for line in f:
                line = line.strip()
                if line:
                    done_ids.append(line)
        print(f"  已完成 func (from file): {len(done_ids)}")
    else:
        print(f"  进度文件不存在: {DONE_FILE}")

    # done 文件缺失或不足时，从 LMDB 扫描已写 `v6:<id>:func` 的 file_id
    if len(done_ids) < args.num_samples:
        try:
            scanned = _scan_lmdb_ids(store, 'func')
        except Exception as e:  # noqa: BLE001
            print(f"  WARN: LMDB 扫描失败（{e}），仅使用进度文件")
            scanned = []
        print(f"  从 LMDB 扫描到 {len(scanned)} 首已有 func")
        if scanned:
            done_ids = sorted(set(done_ids) | set(scanned))

    if len(done_ids) < args.num_samples:
        print(f"ERROR: only {len(done_ids)} files with func, need {args.num_samples}. "
              f"请确认 LMDB 已用 scripts/annotate_function.py 标注，或用 "
              f"CHOPINOTE_PROGRESS_DIR 指向正确的进度目录（含 func_done.txt）。")
        store.close()
        sys.exit(1)

    random.seed(args.seed)
    sampled = random.sample(done_ids, args.num_samples)
    print(f"  抽样 {len(sampled)} 首")

    # Phase 2: 分析
    print("\n" + "=" * 60)
    print("[Phase 2] 逐首分析 Fig + Func...\n")

    fig_results = []
    func_results = []

    for i, fid in enumerate(sampled):
        try:
            raw_tokens = store.get_raw(fid, 'tokens')
            tokens = list(struct.unpack(f'<{len(raw_tokens)//4}I', raw_tokens))
            fig_data = store.get(fid, 'fig')
            ssf_data = store.get_ssf(fid)
            func_data = store.get_func(fid)
        except Exception as e:
            print(f"  [{i+1}/{args.num_samples}] {fid[:50]}... READ ERROR: {e}")
            continue

        num_bars = sum(1 for t in tokens if t == C['bar_id'])
        num_notes = sum(1 for t in tokens if C['note_min'] <= t <= C['note_max'])

        # Fig audit
        fig_r = audit_fig(fid, tokens, fig_data, C)
        fig_results.append(fig_r)

        # Func audit
        try:
            func_r = audit_func(fid, ssf_data, func_data)
        except ValueError as e:
            # Schema mismatch (no section_start_bars): the audit cannot run,
            # so report it instead of skipping the file silently.
            print(f"  [{i+1}/{args.num_samples}] {fid[:50]}... FUNC AUDIT ERROR: {e}")
            func_r = {'status': 'error', 'reason': 'schema_mismatch',
                      'bar_match_rate': 0, 'beat_match_rate': 0,
                      'section_match': 0, 'issues': [str(e)]}
        func_results.append(func_r)

        # Print summary
        fig_ok = "✅" if fig_r.get('match_rate', 0) >= 0.95 else ("⚠️" if fig_r.get('match_rate', 0) > 0 else "❌")
        func_ok = "✅" if func_r.get('bar_match_rate', 0) >= 0.95 else ("⚠️" if func_r.get('bar_match_rate', 0) > 0 else "❌")

        print(f"  [{i+1}/{args.num_samples}] {fid[:50]}...")
        print(f"      tokens={len(tokens)}, bars={num_bars}, notes={num_notes}")
        print(f"      Fig  {fig_ok} match={fig_r.get('match_rate',0):.1%}, "
              f"matches={fig_r.get('matches',0)}, mismatches={fig_r.get('mismatches',0)}")
        print(f"      Func {func_ok} bar={func_r.get('bar_match_rate',0):.1%}, "
              f"beat={func_r.get('beat_match_rate',0):.1%}, "
              f"section={func_r.get('section_match',0):.1%}")
        if func_r.get('bar_func_distribution'):
            print(f"      Func dist: {func_r['bar_func_distribution']}")
        if fig_r.get('issues'):
            for iss in fig_r['issues'][:2]:
                print(f"      ❌ Fig: {iss}")
        if func_r.get('issues'):
            for iss in func_r['issues'][:2]:
                print(f"      ❌ Func: {iss}")

    store.close()

    # Phase 3: Summary
    print("\n" + "=" * 60)
    print("[Phase 3] 汇总报告")
    print("=" * 60)

    # Fig
    fig_rates = [r.get('match_rate', 0) for r in fig_results]
    fig_mismatches = [r.get('mismatches', 0) for r in fig_results]
    fig_avg = sum(fig_rates) / len(fig_rates) if fig_rates else 0.0
    print(f"\n📊 Fig 织体标注:")
    print(f"   平均匹配率: {fig_avg:.1%}")
    print(f"   完全一致 (100%): {sum(1 for r in fig_rates if r >= 0.99)}/{len(fig_rates)}")
    print(f"   高一致 (≥95%):  {sum(1 for r in fig_rates if r >= 0.95)}/{len(fig_rates)}")
    print(f"   总 mismatch:    {sum(fig_mismatches)}")
    print(f"   典型错误: ")
    for r in fig_results:
        for d in r.get('details', [])[:2]:
            print(f"      bar{d['bar']} V{d['voice']}: stored={d['stored']} recomputed={d['recomputed']}")

    # Func
    func_bar_rates = [r.get('bar_match_rate', 0) for r in func_results]
    func_beat_rates = [r.get('beat_match_rate', 0) for r in func_results]
    beat_func_pcts = [r.get('beat_func_pct', 0) for r in func_results]
    func_bar_avg = (sum(func_bar_rates) / len(func_bar_rates)
                    if func_bar_rates else 0.0)
    func_beat_avg = (sum(func_beat_rates) / len(func_beat_rates)
                     if func_beat_rates else 0.0)
    beat_pct_avg = (sum(beat_func_pcts) / len(beat_func_pcts)
                    if beat_func_pcts else 0.0)

    print(f"\n📊 Func 功能和声标注 (v3):")
    print(f"   平均 bar 匹配率:   {func_bar_avg:.1%}")
    print(f"   完全一致 (100%):    {sum(1 for r in func_bar_rates if r >= 0.99)}/{len(func_results)}")
    print(f"   高一致 (≥95%):     {sum(1 for r in func_bar_rates if r >= 0.95)}/{len(func_results)}")
    print(f"   平均 beat 匹配率:  {func_beat_avg:.1%}")
    print(f"   平均功能拍比例:     {beat_pct_avg:.1%}")

    # 汇总分布
    all_beat_dist = Counter()
    all_bar_dist = Counter()
    all_trans = Counter()
    for r in func_results:
        for k, v in r.get('beat_func_distribution', {}).items():
            all_beat_dist[k] += v
        for k, v in r.get('bar_func_distribution', {}).items():
            all_bar_dist[k] += v
        for k, v in r.get('top_transitions', {}).items():
            all_trans[k] += v
    print(f"   功能拍分布: {dict(all_beat_dist.most_common())}")
    print(f"   最常见转移: {dict(all_trans.most_common(5))}")

    # 打印第一首详细信息
    if func_results:
        detail = next((r for r in func_results if r.get('status') == 'ok'),
                      None)
        if detail is None:
            detail = func_results[0]
        print(f"\n{'='*60}")
        print("[样本详情] 第一首")
        print("=" * 60)
        r = detail
        print(f"  bar_match={r.get('bar_match_rate', 0)}, "
              f"beat_match={r.get('beat_match_rate', 0)}")
        print(f"  beat func pct={r.get('beat_func_pct', 0)}, "
              f"avg_ratio={r.get('avg_ratio', 0)}")
        print(f"  beat dist: {r.get('beat_func_distribution', {})}")
        print(f"  transitions: {r.get('top_transitions', {})}")

    print("\n✅ 审计完成")
    schema_errors = sum(1 for r in func_results if r.get('reason') == 'schema_mismatch')
    if schema_errors:
        print(f"\n[FATAL] {schema_errors}/{len(func_results)} 个样本因缺少 section_start_bars "
              f"无法审计。审计结论无效, 请重新生成 SSF 标注。")
        sys.exit(1)


if __name__ == '__main__':
    main()
