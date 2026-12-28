#!/usr/bin/env python3
"""批量生成+评价脚本 — 自动填充 reward_log，为 DPO 自动触发提供偏好数据。

两种用法:
  1. 独立运行: python scripts/train/batch_evaluate.py --checkpoint step_50000.pt --seeds seeds.txt
  2. 被 train.py 内联调用: run_batch_evaluation(model, tokenizer, ...)

流程:
  seed MusicXML × temperature → ABC Engine 生成 → 保存 .musicxml + .tokens
  → parsing Score → C evaluate_generation() → write_reward_log
"""

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

# scripts/train/ 距仓库根 3 层；parent.parent 指向 scripts/，会让
# `import chopinote_dataset` 只在 CWD 恰好是仓库根时可用。
_project_root = str(Path(__file__).resolve().parents[2])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from chopinote_dataset.tokenizer import REMITokenizer
from chopinote_dataset.converter import MusicXMLToREMI

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
)
logger = logging.getLogger('batch_eval')

# 生成侧可覆盖字段。stage3_iterative_generate 的显式参数 + 阶段四接线的
# ABC 模块开关（通过 GenerationParams / gen kwargs 传入）。
_GEN_OVERRIDE_KEYS = frozenset({
    # 基础生成参数
    'form', 'max_retries', 'top_k', 'temperature', 'max_bars',
    # ABC 模块开关（全部对应 GenerationParams 字段）
    'use_contour_bias', 'use_motif_guidance', 'use_dramatic_curve',
    'use_affect_bias', 'use_motif_transform', 'use_note_on_range',
    'use_theory_bans', 'use_range_bans', 'use_cadence_boost',
    'enable_a3', 'enable_c_feedback',
    'ssf_template',
})


def _build_generation_params(gen: dict, temperature: float,
                             max_bars: int):
    """把 suite 的 generation 配置转成 GenerationParams。

    v0.4.2-fix25: batch_evaluate 此前从不传 gen_params，导致
    _GEN_OVERRIDE_KEYS 里声明的十几个 ABC 开关全部失效 —— 消融实际
    比较的是同一个配置。这里统一构造，保证开关真的生效。
    """
    from chopinote_model.generate import GenerationParams

    fields = {k: gen[k] for k in _GEN_OVERRIDE_KEYS if k in gen}
    fields.pop('form', None)          # 走显式参数
    fields.pop('max_retries', None)   # 走显式参数
    fields.pop('max_bars', None)      # 走显式参数
    fields['temperature'] = temperature
    try:
        return GenerationParams(**fields)
    except TypeError as e:
        logger.warning('GenerationParams 构造失败（可能有未知开关）: %s', e)
        safe = {k: v for k, v in fields.items()
                if k in getattr(GenerationParams, '__dataclass_fields__', {})}
        return GenerationParams(**safe)


@dataclass
class EvalResult:
    seed_path: str
    temperature: float
    musicxml_path: str
    tokens_path: str
    total_bars: int
    total_tokens: int
    total_score: float
    novelty: float
    diversity: float
    elapsed: float
    error: str | None = None
    # 可追溯性：样本索引 / 种子名 / 生成长度 / 生成配置摘要
    seed_name: str = ''
    sample_index: int = 0
    gen_bars: int = 0
    max_bars: int = 0
    gen_config: dict | None = None


def run_batch_evaluation(
    model,
    tokenizer,
    seeds: list[str],
    temperatures: list[float],
    samples_per_seed: int = 2,
    max_bars: int = 48,
    output_dir: str = '',
    reward_log_path: str = '',
    gen_override: dict | None = None,
    checkpoint: str = '',
    experiment_id: str = '',
    seed_id: str = '',
) -> list[EvalResult]:
    """核心批量评估逻辑 — train.py 可直接调用（复用已加载的模型）。

    Args:
        model: MusicTransformer (已加载到 GPU, eval 模式)
        tokenizer: REMITokenizer
        seeds: 种子 MusicXML 路径列表
        temperatures: 温度档位列表
        samples_per_seed: 每种子的重复生成次数
        max_bars: 生成长度
        output_dir: 输出目录（MusicXML + .tokens）
        reward_log_path: reward_log 路径
        gen_override: 消融用的生成侧覆盖（form / max_retries / top_k / ABC 开关）

    Returns:
        EvalResult 列表
    """
    from chopinote_model.generate import stage3_iterative_generate
    from chopinote_abc.scoring import evaluate_generation
    from chopinote_abc.parser import parse_musicxml
    from chopinote_abc.database import write_reward_log
    from chopinote_cli.main import save_to_musicxml

    gen = {
        'form': 'free',
        'max_retries': 2,
        'top_k': 20,
    }
    if gen_override:
        unknown = [k for k in gen_override if k not in _GEN_OVERRIDE_KEYS]
        if unknown:
            raise ValueError(
                f'gen_override 含未知字段 {unknown}；允许 {sorted(_GEN_OVERRIDE_KEYS)}')
        gen.update(gen_override)
        logger.info('生成侧覆盖: %s', gen_override)

    device = next(model.parameters()).device
    converter = MusicXMLToREMI(grid_size=32, velocity_levels=8)
    os.makedirs(output_dir, exist_ok=True)
    if reward_log_path:
        os.makedirs(os.path.dirname(reward_log_path) or '.', exist_ok=True)

    results: list[EvalResult] = []
    n_total = len(seeds) * len(temperatures) * samples_per_seed
    n_done = 0
    n_missing_seeds = 0

    for seed_idx, seed_path in enumerate(seeds):
        # Resolve relative paths against the repo root so a seed list can use
        # `data/test_seeds/x.musicxml` instead of an absolute path tied to one
        # machine. A missing seed is an error, not a silent skip: a run that
        # evaluates zero seeds looks like a clean run with no metrics.
        resolved = seed_path
        if not os.path.isabs(resolved):
            candidate = os.path.join(_project_root, resolved)
            if os.path.isfile(candidate):
                resolved = candidate
        if not os.path.isfile(resolved):
            logger.error("Seed 不存在: %s（已尝试相对仓库根解析）", seed_path)
            n_missing_seeds += 1
            continue
        seed_path = resolved

        # 转换 seed
        try:
            seed_tokens = converter.convert(seed_path)
        except Exception as e:
            logger.error("Seed 转换失败 %s: %s", seed_path, e)
            continue

        seed_bars = sum(1 for t in seed_tokens if t == tokenizer.bar_token_id)
        seed_name = os.path.splitext(os.path.basename(seed_path))[0]
        logger.info("Seed [%d/%d] %s (%d tokens, %d bars)",
                    seed_idx + 1, len(seeds), seed_name, len(seed_tokens), seed_bars)

        for temp in temperatures:
            for sample_i in range(samples_per_seed):
                n_done += 1
                ts = int(time.time())
                out_xml = os.path.join(
                    output_dir,
                    f'eval_{seed_name}_T{temp:.1f}_s{sample_i}_{ts}.musicxml')
                # 生成配置快照（写入 summary，供审计与复现）
                _gen_cfg = {
                    **{k: gen[k] for k in ('form', 'max_retries', 'top_k')},
                    'temperature': temp,
                    'max_bars': max_bars,
                    'samples_per_seed': samples_per_seed,
                    'gen_override': dict(gen_override or {}),
                }

                logger.info("[%d/%d] %s T=%.1f sample=%d → %s",
                            n_done, n_total, seed_name, temp, sample_i,
                            os.path.basename(out_xml))

                t0 = time.time()
                error_msg = None
                all_tokens = None

                try:
                    # v0.4.2-fix25: 必须显式构造并传入 GenerationParams。
                    #
                    # 修复前调用 stage3_iterative_generate() 时只传了
                    # max_bars/form/max_retries/base_temperature/top_k 五个
                    # 显式参数，**没有 gen_params** —— 而 ABC 模块开关全部
                    # 通过 GenerationParams 读取。结果是：
                    # 你在 suite 里打开 use_contour_bias / use_motif_guidance
                    # / use_dramatic_curve / use_affect_bias / ...，评测时
                    # 它们仍然保持默认关闭。消融跑出来的两个配置其实是同一个。
                    _gp = _build_generation_params(gen, temp, max_bars)
                    with torch.no_grad():
                        all_tokens, report = stage3_iterative_generate(
                            model, tokenizer, seed_tokens,
                            max_bars=max_bars,
                            form=gen['form'],
                            max_retries=gen['max_retries'],
                            base_temperature=temp,
                            top_k=gen['top_k'],
                            gen_params=_gp,
                        )
                except Exception as e:
                    error_msg = f"生成异常: {e}"
                    logger.error(error_msg)
                    results.append(EvalResult(
                        seed_path=seed_path, temperature=temp,
                        musicxml_path='', tokens_path='',
                        total_bars=0, total_tokens=0,
                        total_score=0.0, novelty=0.0, diversity=0.0,
                        elapsed=time.time() - t0, error=error_msg,
                        seed_name=seed_name, sample_index=sample_i,
                        gen_bars=0, max_bars=max_bars,
                        gen_config=_gen_cfg,
                    ))
                    continue

                elapsed = time.time() - t0
                total_bars = all_tokens.count(tokenizer.bar_token_id) if all_tokens else 0
                gen_bars = total_bars - seed_bars

                # 保存 MusicXML + tokens
                try:
                    save_to_musicxml(all_tokens, tokenizer, out_xml,
                                     total_bars, save_tokens=True)
                except Exception as e:
                    error_msg = f"保存失败: {e}"
                    logger.error(error_msg)

                tok_path = out_xml.replace('.musicxml', '.tokens')

                # C 评分 — 读取 MusicXML 做 Score 级评价
                novelty = report.get('novelty_score', 0.0) if report else 0.0
                diversity = report.get('diversity_score', 0.0) if report else 0.0
                total_score = 0.0
                score_invalid = False     # v0.4.2-fix25

                if not error_msg and os.path.isfile(out_xml):
                    try:
                        score_obj = parse_musicxml(out_xml)
                        eval_report = evaluate_generation(
                            all_tokens, tokenizer,
                            seed_tokens=seed_tokens,
                            score=score_obj,
                            novelty_bonus=novelty,
                            diversity_bonus=diversity,
                            structural_fixes=report.get('structural_fixes', []) if report else [],
                        )
                        total_score = eval_report.total_score
                    except Exception as e:
                        # v0.4.2-fix25: 评分失败必须标记为 invalid，不能赋
                        # 一个「看起来正常」的分数。
                        #
                        # 原实现把失败赋成 0.3，会让 benchmark 把评测崩溃
                        # 当成有效结果计入平均 —— 消融实验里这是灾难性的：
                        # 你以为是模型变差了，其实是评测器崩了。
                        logger.warning("评分异常（标记为 invalid）: %s", e)
                        score_invalid = True
                        total_score = 0.0

                # 写入 reward_log
                if reward_log_path and all_tokens and not score_invalid:
                    try:
                        write_reward_log(
                            output_path=reward_log_path,
                            report=report or {},
                            novelty=novelty,
                            diversity=diversity,
                            seed_path=seed_path,
                            musicxml_path=out_xml,
                            total_score=total_score,
                            seed_bars=seed_bars,
                        )
                    except Exception as e:
                        logger.warning("写 reward_log 失败: %s", e)

                logger.info("  ✓ bars=%d(gen=%d) tok=%d score=%.3f time=%.1fs",
                            total_bars, gen_bars,
                            len(all_tokens) if all_tokens else 0,
                            total_score, elapsed)

                # v0.4.2-fix25: 评分失败写进 error 字段，让汇总自动排除。
                # 原实现给它 0.3 分且 error=None，于是会被算进平均分。
                _rec_error = error_msg
                if score_invalid:
                    _rec_error = (error_msg + '; ' if error_msg else '') + \
                        'evaluate_generation 异常（分数无效）'
                results.append(EvalResult(
                    seed_path=seed_path, temperature=temp,
                    musicxml_path=out_xml, tokens_path=tok_path,
                    total_bars=total_bars,
                    total_tokens=len(all_tokens) if all_tokens else 0,
                    total_score=total_score, novelty=novelty,
                    diversity=diversity, elapsed=elapsed,
                    error=_rec_error,
                    seed_name=seed_name, sample_index=sample_i,
                    gen_bars=gen_bars, max_bars=max_bars,
                    gen_config=_gen_cfg,
                ))

    # 汇总
    success = [r for r in results if r.error is None]
    failed = [r for r in results if r.error is not None]
    if n_missing_seeds:
        logger.error("有 %d 个 seed 文件不存在，本次评估不完整", n_missing_seeds)
    if not results:
        logger.error("没有产生任何评估结果（seeds 全部缺失或转换失败）")
    if success:
        scores = [r.total_score for r in success]
        logger.info("=" * 50)
        logger.info("批量评估完成: %d 成功, %d 失败", len(success), len(failed))
        logger.info("分数: min=%.3f max=%.3f mean=%.3f",
                    min(scores), max(scores), sum(scores) / len(scores))
        logger.info("总耗时: %.0fs", sum(r.elapsed for r in results))
        if reward_log_path:
            logger.info("Reward log: %s", reward_log_path)

    return results


# ═══════════════════════════════════════════════════════════════
#  独立 CLI
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='批量生成 + C 评价，填充 reward_log 供 DPO 使用')
    parser.add_argument('--checkpoint', required=True,
                        help='模型 checkpoint 路径')
    parser.add_argument('--seeds', required=True,
                        help='种子列表文件（一行一个 MusicXML 路径）')
    parser.add_argument('--temperatures', default='0.9,1.0,1.1',
                        help='温度档位，逗号分隔 (default: 0.9,1.0,1.1)')
    parser.add_argument('--samples-per-seed', type=int, default=2,
                        help='每温度的重复次数 (default: 2)')
    parser.add_argument('--max-bars', type=int, default=48,
                        help='生成长度 (default: 48)')
    parser.add_argument('--output-dir', default='',
                        help='输出目录 (default: checkpoint 同级的 eval_output/)')
    parser.add_argument('--reward-log', default='',
                        help='reward_log 路径 (default: 从环境变量或默认路径)')
    # ── 消融试验支持（experiments/tools/run.py 使用）──────────────
    parser.add_argument('--config-override', default=None,
                        help='覆盖 ModelConfig 字段的 JSON（仅行为 flag 可用，'
                             '架构 flag 会让 checkpoint 缺参数）')
    parser.add_argument('--gen-override', default=None,
                        help=f'覆盖生成侧参数的 JSON，允许字段: '
                             f'{sorted(_GEN_OVERRIDE_KEYS)}')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子。消融必须固定，否则结果不可复现')
    parser.add_argument('--experiment-id', default='',
                        help='实验 ID（写入 eval_summary，供实验归档追溯）')
    parser.add_argument('--seed-id', default='',
                        help='种子标识（写入 eval_summary，供实验归档追溯）')
    parser.add_argument('--effective-config-out', default=None,
                        help='把实际生效的 ModelConfig/生成配置写到该 JSON')

    args = parser.parse_args()

    if args.seed is not None:
        import random
        import numpy as np
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        logger.info("随机种子: %d", args.seed)

    config_override = None
    if args.config_override:
        # 注意：不要在这里 `import json` —— 函数内 import 会把 json 变成 main
        # 的局部变量，未传 --config-override 时末尾 json.dump 会 UnboundLocalError。
        try:
            config_override = json.loads(args.config_override)
        except json.JSONDecodeError as e:
            parser.error(f'--config-override 不是合法 JSON: {e}')

    gen_override = None
    if args.gen_override:
        try:
            gen_override = json.loads(args.gen_override)
        except json.JSONDecodeError as e:
            parser.error(f'--gen-override 不是合法 JSON: {e}')
        unknown = [k for k in gen_override if k not in _GEN_OVERRIDE_KEYS]
        if unknown:
            parser.error(f'--gen-override 含未知字段 {unknown}；'
                         f'允许 {sorted(_GEN_OVERRIDE_KEYS)}')

    # 加载模型
    from chopinote_model.config import ModelConfig
    from chopinote_model.model import MusicTransformer

    if not os.path.isfile(args.checkpoint):
        logger.error("Checkpoint 不存在: %s", args.checkpoint)
        sys.exit(1)

    logger.info("加载 checkpoint: %s", args.checkpoint)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    from chopinote_model.checkpoint import load_checkpoint
    ckpt = load_checkpoint(args.checkpoint, map_location='cpu')
    saved_config = ckpt.get('config')
    from dataclasses import fields
    valid_fields = {f.name for f in fields(ModelConfig)}
    if isinstance(saved_config, dict):
        config_kwargs = {
            k: v for k, v in saved_config.items() if k in valid_fields
        }
    elif isinstance(saved_config, ModelConfig):
        config_kwargs = {
            f.name: getattr(saved_config, f.name)
            for f in fields(ModelConfig)
            if hasattr(saved_config, f.name)
        }
    else:
        config_kwargs = {}

    # legacy checkpoint（v0.4.2 之前，grid=16）保存的 dur_sat_buckets=17 会触发
    # ModelConfig.__post_init__ 的 `dur_sat_buckets == grid_size + 1` 断言。
    # 当前语料是 grid-32（33 桶），旧 embedding 行会被 load_state_dict 跳过，
    # 这里显式覆写为当前值并保留 warning，而不是静默失败或让脚本崩溃。
    cur_dur_sat = REMITokenizer().grid_size + 1
    saved_dur_sat = config_kwargs.get('dur_sat_buckets')
    if saved_dur_sat is not None and saved_dur_sat != cur_dur_sat:
        logger.warning(
            'legacy checkpoint: dur_sat_buckets=%s 与当前 grid_size 不兼容，'
            '覆写为 %s（旧 embedding 权重将因 shape 不匹配被跳过）',
            saved_dur_sat, cur_dur_sat)
        config_kwargs['dur_sat_buckets'] = cur_dur_sat

    cfg = ModelConfig(**config_kwargs) if config_kwargs else ModelConfig()
    saved_dict = (
        saved_config if isinstance(saved_config, dict)
        else getattr(saved_config, '__dict__', {})
    )
    legacy_behavior = (
        isinstance(saved_config, dict) and saved_config.get('behavior_version') is None
    ) or (
        isinstance(saved_config, ModelConfig)
        and 'behavior_version' not in saved_dict
    )
    if legacy_behavior:
        cfg.attn_logit_cap = 0.0
        cfg.use_voice_bias = False
        logger.warning(
            'legacy checkpoint: disable new attention/voice-bias inference semantics')
    # v0.4.6: 词表语义校验/迁移与 Trainer 共用同一口径（按 token 名迁移；
    # 缺少可验证 tokenizer 映射的 legacy checkpoint 默认拒绝加载）。
    from chopinote_model.checkpoint import load_model_state_with_tokenizer
    _tk = REMITokenizer()

    def _load_state(model_obj):
        model_state = model_obj.state_dict()
        try:
            info = load_model_state_with_tokenizer(
                model_state, ckpt, _tk, log=logger)
        except RuntimeError as e:
            parser.error(f'checkpoint 拒绝加载: {e}')
        model_obj.load_state_dict(model_state)
        if info['skipped']:
            logger.warning('checkpoint 跳过 %d 个 shape 不匹配参数: %s',
                           len(info['skipped']), info['skipped'][:8])
        if info['missing']:
            logger.warning('checkpoint 缺失 %d 个参数: %s',
                           len(info['missing']), info['missing'][:8])
        return info

    model = MusicTransformer(cfg)
    _load_state(model)

    if config_override:
        unknown = [k for k in config_override if not hasattr(cfg, k)]
        if unknown:
            parser.error(f'--config-override 含未知 ModelConfig 字段: {unknown}')
        for k, v in config_override.items():
            setattr(cfg, k, v)
        logger.info('ModelConfig 覆盖: %s', config_override)
        # 覆盖后必须重建模型：架构 flag 决定 nn.Module 是否创建，
        # 只改 cfg 再 load_state_dict(strict=False) 会静默留下随机初始化的
        # embedding，消融结果变成噪声。
        model = MusicTransformer(cfg)
        info = _load_state(model)
        if info['missing']:
            logger.error(
                '覆盖后 checkpoint 缺失 %d 个参数（如 %s）：这些参数保持随机'
                '初始化，消融结果不可信。架构 flag 的消融必须重训。',
                len(info['missing']), info['missing'][:5])
            if any(k in config_override for k in (
                    'use_ssf', 'use_section_attention', 'use_voice_identity',
                    'use_voice_bias', 'use_voice_count', 'use_figuration',
                    'use_cadence', 'use_dur_sat', 'use_measure_in_section',
                    'use_func_section', 'use_func_bar', 'use_func_beat',
                    'use_qk_norm', 'use_head_scale')):
                parser.error(
                    '关闭架构 flag 会让 checkpoint 缺参数且被静默跳过；'
                    '请改用重训档（experiments/suites/arch.yaml）')

    model = model.bfloat16().to(device)
    model.eval()
    logger.info("模型: %.2fB params, step=%s loss=%.4f",
                sum(p.numel() for p in model.parameters()) / 1e9,
                ckpt.get('step', '?'), ckpt.get('loss', 0.0))

    tokenizer = REMITokenizer()

    # 读种子列表
    if not os.path.isfile(args.seeds):
        logger.error("种子列表不存在: %s", args.seeds)
        sys.exit(1)

    with open(args.seeds) as f:
        seeds = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    logger.info("种子: %d 个", len(seeds))

    temperatures = [float(x.strip()) for x in args.temperatures.split(',')]
    logger.info("温度: %s", temperatures)

    # 输出目录
    if args.output_dir:
        output_dir = args.output_dir
    else:
        ckpt_dir = os.path.dirname(args.checkpoint)
        output_dir = os.path.join(ckpt_dir, 'eval_output')

    # reward log
    reward_log = args.reward_log or os.environ.get(
        'CHOPINOTE_REWARD_DIR',
        '/root/autodl-tmp/chopinote/rewards')
    if not reward_log.endswith('.jsonl'):
        reward_log = os.path.join(reward_log, 'reward_log.jsonl')

    if args.effective_config_out:
        try:
            from dataclasses import asdict as _asdict
            _gen_cfg = {
                'form': 'free', 'max_retries': 2, 'top_k': 20,
                **(gen_override or {}),
            }
            _effective = {
                'model': _asdict(cfg),
                'generation': {
                    **_gen_cfg,
                    'temperatures': temperatures,
                    'samples_per_seed': args.samples_per_seed,
                    'max_bars': args.max_bars,
                },
                'seed': args.seed,
                'experiment_id': args.experiment_id or '',
                'seed_id': args.seed_id or '',
                'checkpoint': args.checkpoint,
                'seeds_file': args.seeds,
                'seeds': seeds,
                'cli': {k: v for k, v in vars(args).items()},
            }
            _p = Path(args.effective_config_out)
            _p.parent.mkdir(parents=True, exist_ok=True)
            _p.write_text(json.dumps(_effective, ensure_ascii=False, indent=2,
                                     default=str) + '\n', encoding='utf-8')
            logger.info('实际生效配置已写入: %s', _p)
        except Exception as _e:  # noqa: BLE001
            logger.warning('写 effective config 失败: %s', _e)

    results = run_batch_evaluation(
        model, tokenizer, seeds, temperatures,
        samples_per_seed=args.samples_per_seed,
        max_bars=args.max_bars,
        output_dir=output_dir,
        reward_log_path=reward_log,
        gen_override=gen_override,
        checkpoint=args.checkpoint,
        experiment_id=args.experiment_id or '',
        seed_id=args.seed_id or '',
    )

    # 输出 JSON summary
    summary = {
        'checkpoint': args.checkpoint,
        'experiment_id': args.experiment_id or '',
        'seed_id': args.seed_id or '',
        'total': len(results),
        'success': len([r for r in results if r.error is None]),
        'failed': len([r for r in results if r.error is not None]),
        'results': [
            {
                'seed': r.seed_path,
                'seed_name': r.seed_name,
                'sample_index': r.sample_index,
                'temperature': r.temperature,
                'musicxml': r.musicxml_path,
                'tokens_path': r.tokens_path,
                'bars': r.total_bars,
                'gen_bars': r.gen_bars,
                'tokens': r.total_tokens,
                'score': r.total_score,
                'novelty': r.novelty,
                'diversity': r.diversity,
                'elapsed': r.elapsed,
                'gen_config': r.gen_config,
                'error': r.error,
            }
            for r in results
        ],
    }
    summary_path = os.path.join(output_dir, 'eval_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info("Summary: %s", summary_path)


if __name__ == '__main__':
    main()
