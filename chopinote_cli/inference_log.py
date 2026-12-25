"""统一推理（生成）日志 —— 一份 .log 覆盖整个生成流程。

v0.4.5-fix10: 此前推理过程没有任何落盘日志：
  * `ABCGenerationLogger`（chopinote_abc/logging.py）实现完整，但 `abc_logger`
    参数在整个仓库**没有任何调用点传入** —— 六层 ABC 的信息全部丢弃；
  * 各模块自己的 `logger.warning/error`（converter / generate /
    seed_annotation ...）没有配置 handler，等于静默；
  * CLI 只用 print()，无法回溯。

本模块把生成用到的**所有模块**汇到同一个 .log 文件，使用标准
`logging` 级别（DEBUG / INFO / WARNING / ERROR）：

  环境与设备  detect_system / suggest_inference
  模型加载    load_model / checkpoint
  输入解析    musicxml_to_seed / MusicXMLToREMI / renderer
  参数设置    prompt_params / 条件注入
  生成引擎    A1 框架 / A2 动机 / A3 画像 / B1 硬约束 / B2 调参 / C 评价
  落盘保存    save_to_musicxml
  评价与归档  evaluate_generation / write_reward_log

ABC 引擎的那套接口由 `ABCInferenceAdapter` 适配：generate.py 只认
`abc_logger.info(component, msg, data)` 这类调用，适配器把它转成统一日志
里的一条记录（logger 名 `abc.<component>`），不写第二份文件。

日志目录默认 `logs/inference/`（已在 .gitignore 中）。
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_LOG_DIR = 'logs/inference'

_LOG_FORMAT = '%(asctime)s %(levelname)-7s [%(name)s] %(message)s'
_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

# 本项目的模块前缀 —— 只有这些 logger 的 DEBUG 会进入日志；其它来源
# （music21 / torch 等）保留 WARNING 及以上，避免第三方 DEBUG 刷屏。
_PROJECT_PREFIXES = ('chopinote_', 'abc.', '__main__')

_MAX_DATA_LEN = 800


def _fmt_data(data: Any) -> str:
    """把结构化 data 附在消息后面（截断，避免一条日志刷爆文件）。"""
    if data is None:
        return ''
    try:
        text = json.dumps(data, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(data)
    if len(text) > _MAX_DATA_LEN:
        text = text[:_MAX_DATA_LEN] + '…'
    return f' | {text}'


class _ProjectFilter(logging.Filter):
    """保留本项目 logger 的全部级别，其它来源只留 WARNING+。"""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name.startswith(_PROJECT_PREFIXES):
            return True
        return record.levelno >= logging.WARNING


class ABCInferenceAdapter:
    """把 ABC 引擎的 logger 接口转发到统一推理日志。

    generate.py 调用的接口（info/warning/a1_structure/a3_baseline/c_scores…）
    都在这里实现成统一日志的一条记录。`file_level` 属性控制 token 级采样
    日志是否输出 —— generate.py 用 `abc_logger.file_level <= 10` 判断。
    """

    def __init__(self, log: 'InferenceLog', log_tokens: bool = True):
        self._log = log
        # DEBUG(10) 表示允许 token 采样日志；置高一级关掉。
        self.file_level = logging.DEBUG if log_tokens else logging.INFO
        self._loggers: dict[str, logging.Logger] = {}

    # ── 底层 ──
    def _comp(self, component: str) -> logging.Logger:
        key = str(component or 'SYS')
        lg = self._loggers.get(key)
        if lg is None:
            lg = logging.getLogger(f'abc.{key}')
            lg.setLevel(logging.DEBUG)
            self._loggers[key] = lg
        return lg

    def _emit(self, level: int, component: str, msg: str,
              data: dict | None = None) -> None:
        self._comp(component).log(level, '%s%s', msg, _fmt_data(data))
        self._log.count(component, level)

    def debug(self, component: str, msg: str, data: dict | None = None):
        self._emit(logging.DEBUG, component, msg, data)

    def info(self, component: str, msg: str, data: dict | None = None):
        self._emit(logging.INFO, component, msg, data)

    def warning(self, component: str, msg: str, data: dict | None = None):
        self._emit(logging.WARNING, component, msg, data)

    def error(self, component: str, msg: str, data: dict | None = None):
        self._emit(logging.ERROR, component, msg, data)

    # ── 会话生命周期 ──
    def session_start(self, seed_tokens_count: int = 0, seed_bars: int = 0,
                      checkpoint_step: int = 0, checkpoint_loss: float = 0.0):
        self.info('SYS', 'ABC Engine 生成会话开始',
                  {'seed_tokens': seed_tokens_count, 'seed_bars': seed_bars,
                   'checkpoint_step': checkpoint_step,
                   'checkpoint_loss': round(checkpoint_loss, 4)})

    def session_end(self, all_tokens_count: int = 0, total_bars: int = 0):
        self.info('SYS', 'ABC Engine 生成会话结束',
                  {'total_tokens': all_tokens_count,
                   'total_bars': total_bars})

    def close(self):
        """适配器不持有独立文件句柄，统一日志由 InferenceLog.close 负责。"""

    # ── A1 框架记忆 ──
    def a1_structure(self, sections: list):
        data = [{
            'idx': i, 'type': getattr(s, 'type', None),
            'bars': getattr(s, 'bars', None), 'key': getattr(s, 'key', None),
            'cadence': getattr(s, 'cadence', None),
            'innovation_budget': getattr(s, 'innovation_budget', None),
            'development_ops': getattr(s, 'development_ops', None),
        } for i, s in enumerate(sections)]
        self.info('A1', f'段落规划: {len(sections)}段', {'sections': data})

    def a1_harmony(self, chords: list, total_chords: int):
        by_section: dict[int, list[str]] = {}
        for c in chords:
            sid = getattr(c, 'section_idx', 0)
            by_section.setdefault(sid, []).append(
                f'{getattr(c, "func", "?")}({getattr(c, "inv", "?")})')
        for sid, prog in by_section.items():
            self.debug('A1', f'和声进行 S{sid}: {"→".join(prog[:12])}',
                       {'section': sid, 'progression': prog})
        self.info('A1', f'和声规划: {total_chords}和弦',
                  {'total_chords': total_chords, 'sections': len(by_section)})

    def a1_reharmonize(self, from_bar: int, new_chords_count: int):
        self.warning('A1', f'和声回退 from bar {from_bar}, '
                           f'{new_chords_count}新和弦',
                     {'from_bar': from_bar, 'new_chords': new_chords_count})

    # ── A2 动机提取 ──
    def a2_seed_analysis(self, landmarks: list, dna: dict | None = None):
        self.info('A2', f'种子分析: {len(landmarks)}个地标',
                  {'landmarks': landmarks,
                   'dna_contour': (dna or {}).get('contour', [])})

    def a2_motif_extracted(self, label: str, dna):
        self.debug('A2', f'动机提取: {label}',
                   {'label': label,
                    'contour_len': len(getattr(dna, 'contour', []) or []),
                    'ambitus': getattr(dna, 'ambitus', None),
                    'register_centroid': getattr(dna, 'register_centroid', None)})

    # ── A3 统计画像 ──
    def a3_baseline(self, baselines: dict):
        self.info('A3', '基线统计已建立', {
            'density': baselines.get('density', 0),
            'rest_ratio': baselines.get('rest_ratio', 0),
            'velocity_mean': baselines.get('velocity_mean', 0),
            'voice_count': baselines.get('voice_count', 0)})

    def a3_bar_record(self, bar: int, stats, b1_score: float | None = None):
        self.debug('A3', f'Bar {bar}: density={getattr(stats, "density", 0)} '
                         f'notes={getattr(stats, "note_count", 0)}',
                   {'bar': bar, 'b1_score': b1_score})

    def a3_section_snapshot(self, section_idx: int, section_type: str,
                            bar_count: int, avg_density: float):
        self.info('A3', f'段快照 S{section_idx}({section_type}): '
                        f'{bar_count}bar avg_density={avg_density:.1f}',
                  {'section_idx': section_idx, 'type': section_type,
                   'bar_count': bar_count, 'avg_density': avg_density})

    # ── B1 硬约束层 ──
    def b1_context_bans(self, ban_count: int, prefixes: list[str]):
        self.info('B1', f'上下文禁令: {ban_count}tok '
                        f'({", ".join(prefixes)})',
                  {'ban_count': ban_count, 'prefixes': prefixes})

    def b1_bar_bans(self, bar_idx: int, context_count: int,
                    dynamic_count: int,
                    ban_items: dict[str, int] | None = None):
        total = context_count + dynamic_count
        self.debug('B1', f'Bar {bar_idx}: 禁{total}tok '
                         f'(上下文{context_count}+动态{dynamic_count})',
                   {'bar_idx': bar_idx, 'context': context_count,
                    'dynamic': dynamic_count, 'items': ban_items})

    def b1_bar_result(self, bar_idx: int, bar_tokens: int, note_count: int,
                      b1_score: float | None):
        level = logging.DEBUG
        if b1_score is not None and b1_score < 0.3:
            level = logging.WARNING
        self._emit(level, 'B1',
                   f'Bar {bar_idx}: {bar_tokens}tok {note_count}notes '
                   f'b1={b1_score}',
                   {'bar_idx': bar_idx, 'tokens': bar_tokens,
                    'notes': note_count, 'b1_score': b1_score})

    # ── B2 决策调参层 ──
    def b2_section_start(self, section_idx: int, section_type: str,
                         bars: int, innovation_budget: float,
                         development_ops: list | None = None):
        self.info('B2', f'段开始 S{section_idx}({section_type}): {bars}bar '
                        f'innov={innovation_budget:.2f} ops={development_ops}',
                  {'section_idx': section_idx, 'type': section_type,
                   'bars': bars, 'innovation_budget': innovation_budget,
                   'development_ops': development_ops})

    def b2_zone_temperature(self, bar_idx: int, base_temp: float,
                            adjusted_temp: float, zone: str):
        self.debug('B2', f'Bar {bar_idx}: T={adjusted_temp:.3f} '
                         f'(base={base_temp:.2f} zone={zone})',
                   {'bar_idx': bar_idx, 'base': base_temp,
                    'adjusted': adjusted_temp, 'zone': zone})

    def b2_fatal_signal(self, signal: str, bar_idx: int, reason: str = ''):
        self.error('B2', f'致命信号: {signal} at bar {bar_idx} — {reason}',
                   {'signal': signal, 'bar': bar_idx, 'reason': reason})

    def b2_innovation_admitted(self, bar_idx: int, innovation_type: str,
                               surprise: float):
        self.info('B2', f'Bar {bar_idx}: 创新 type={innovation_type} '
                        f'surprise={surprise:.3f}',
                  {'bar': bar_idx, 'type': innovation_type,
                   'surprise': surprise})

    def b2_parameter_adjustment(self, adjustments: dict):
        if adjustments:
            self.debug('B2', f'参数调整: {adjustments}',
                       {'adjustments': adjustments})

    # ── C 评价层 ──
    def c_section_compare(self, theme_idx: int, recap_idx: int,
                          pc_similarity: float, density_similarity: float):
        level = logging.WARNING if pc_similarity < 0.7 else logging.INFO
        self._emit(level, 'C',
                   f'再现部自检: S{theme_idx}↔S{recap_idx} '
                   f'PC_sim={pc_similarity:.3f} '
                   f'density_sim={density_similarity:.3f}',
                   {'theme': theme_idx, 'recap': recap_idx,
                    'pc_sim': pc_similarity,
                    'density_sim': density_similarity})

    def c_structural_fix(self, fix_type: str, section: int | None,
                         detail: str = ''):
        self.warning('C', f'结构修复: {fix_type} S{section} {detail}',
                     {'type': fix_type, 'section': section, 'detail': detail})

    def c_xml_review(self, inspections_count: int, issues: dict):
        total_warnings = (sum(len(v) for v in issues.values())
                          if isinstance(issues, dict) else 0)
        level = logging.WARNING if total_warnings > 5 else logging.INFO
        self._emit(level, 'C',
                   f'XML审查: {inspections_count}bar {total_warnings}条问题',
                   {'bars': inspections_count, 'issues': issues})

    def c_xml_comparison(self, fidelity: float, ok: bool, mismatches: list):
        level = logging.WARNING if fidelity < 0.7 else logging.INFO
        self._emit(level, 'C',
                   f'Token↔XML保真度: {fidelity:.3f} '
                   f'{"✓" if ok else "✗"}',
                   {'fidelity': fidelity, 'ok': ok, 'mismatches': mismatches})

    def c_feedback_to_b(self, section_idx: int, alerts: list,
                        temperature_delta: float, complexity_delta: float,
                        fatal: str | None):
        if alerts:
            self.info('C', f'C→B反馈 S{section_idx}→{section_idx + 1}: '
                           f'{"; ".join(alerts[:3])}',
                      {'from_section': section_idx, 'alerts': alerts,
                       'T_delta': temperature_delta,
                       'C_delta': complexity_delta, 'fatal': fatal})

    def c_scores(self, novelty: float, diversity: float,
                 total_score: float = 0.0):
        self.info('C', f'评分: 新颖={novelty:.4f} 多样={diversity:.4f} '
                       f'综合={total_score:.4f}',
                  {'novelty': novelty, 'diversity': diversity,
                   'total': total_score})

    def c_archive(self, archive_commands: list):
        if archive_commands:
            self.info('C', f'归档: {len(archive_commands)}条',
                      {'commands': archive_commands})

    # ── 位置与 token 级明细 ──
    def set_section(self, section_idx: int, section_type: str):
        self.debug('SYS', f'进入段落 {section_idx}: {section_type}',
                   {'section_idx': section_idx, 'type': section_type})

    def set_bar(self, bar_idx: int, global_bar: int):
        self.debug('SYS', f'Bar {bar_idx} (全局 {global_bar})',
                   {'bar_idx': bar_idx, 'global_bar': global_bar})

    def log_token_sample(self, bar_idx: int, token_idx: int, tid: int,
                         token_str: str, token_type: str,
                         temperature: float, top_k_threshold: float,
                         prob: float, logit_min: float, logit_max: float):
        if self.file_level > logging.DEBUG:
            return
        self.debug('TOK',
                   f'Bar {bar_idx} tok[{token_idx}] id={tid} '
                   f'type={token_type} p={prob:.4f} T={temperature:.2f} '
                   f'topK_thr={top_k_threshold:.2f} '
                   f'logit_range=[{logit_min:.2f}, {logit_max:.2f}]',
                   {'bar': bar_idx, 'idx': token_idx, 'token_id': tid,
                    'token': token_str, 'prob': round(prob, 6),
                    'temperature': temperature})

    def log_forward_pass(self, bar_idx: int, ms_elapsed: float,
                         kv_cache_len: int, seq_len: int):
        if self.file_level > logging.DEBUG:
            return
        self.debug('FWD', f'Bar {bar_idx} forward: {ms_elapsed:.1f}ms '
                          f'kv_len={kv_cache_len} seq={seq_len}',
                   {'bar': bar_idx, 'ms': round(ms_elapsed, 1),
                    'kv_cache_len': kv_cache_len, 'seq_len': seq_len})


class InferenceLog:
    """一次推理（生成）会话的统一日志。

    用法::

        log = setup_inference_log(session_name='bwv856', level='DEBUG')
        log.info('CLI', '设备: cpu')
        ...
        tokens, report = stage3_iterative_generate(..., abc_logger=log.abc)
        ...
        log.close()
    """

    def __init__(self, log_dir: str = DEFAULT_LOG_DIR,
                 session_name: str = 'inference',
                 level: int = logging.DEBUG,
                 log_tokens: bool = True):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        safe = re.sub(r'[^\w\-.]+', '_', str(session_name))[:60] or 'inference'
        self.session_id = f'{datetime.now().strftime("%Y%m%d_%H%M%S")}_{safe}'
        self.path = self.log_dir / f'{self.session_id}.log'

        self._handler = logging.FileHandler(self.path, encoding='utf-8')
        self._handler.setLevel(level)
        self._handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
        self._handler.addFilter(_ProjectFilter())

        # 挂到 root：本项目任意模块的 getLogger(__name__) 都会落进同一份文件。
        self._root = logging.getLogger()
        self._prev_root_level = self._root.level
        self._root.setLevel(min(level, logging.DEBUG))
        self._root.addHandler(self._handler)

        self.logger = logging.getLogger('chopinote_cli')
        self.logger.setLevel(logging.DEBUG)

        self.abc = ABCInferenceAdapter(self, log_tokens=log_tokens)
        self._counts: dict[str, dict[int, int]] = {}
        self._closed = False

    # ── 计数（便于测试与收尾汇总） ──
    def count(self, component: str, level: int) -> None:
        bucket = self._counts.setdefault(str(component), {})
        bucket[level] = bucket.get(level, 0) + 1

    def level_counts(self) -> dict[str, int]:
        out = {
            'DEBUG': 0, 'INFO': 0, 'WARNING': 0, 'ERROR': 0,
        }
        for bucket in self._counts.values():
            for lvl, n in bucket.items():
                name = logging.getLevelName(lvl)
                if name in out:
                    out[name] += n
        return out

    # ── 标准级别接口 ──
    def debug(self, msg: str, *args, component: str = 'CLI', **kw):
        self._log(logging.DEBUG, component, msg, args, kw)

    def info(self, msg: str, *args, component: str = 'CLI', **kw):
        self._log(logging.INFO, component, msg, args, kw)

    def warning(self, msg: str, *args, component: str = 'CLI', **kw):
        self._log(logging.WARNING, component, msg, args, kw)

    def error(self, msg: str, *args, component: str = 'CLI', **kw):
        self._log(logging.ERROR, component, msg, args, kw)

    def _log(self, level: int, component: str, msg: str, args: tuple,
             kw: dict) -> None:
        if self._closed:
            return
        data = kw.pop('data', None)
        logger = logging.getLogger(component if component.startswith('chopinote_')
                                   or component.startswith('abc.')
                                   else 'chopinote_cli')
        logger.log(level, '%s%s', msg, _fmt_data(data))
        self.count(component, level)

    def close(self) -> None:
        """flush 并解绑 handler（可重复调用）。"""
        if self._closed:
            return
        self._closed = True
        try:
            self._root.removeHandler(self._handler)
        except (ValueError, AttributeError):
            pass
        try:
            self._handler.flush()
            self._handler.close()
        except (OSError, ValueError):
            pass


def setup_inference_log(
    log_dir: str = DEFAULT_LOG_DIR,
    session_name: str = 'inference',
    level: str | int = 'DEBUG',
    log_tokens: bool = True,
) -> InferenceLog:
    """创建统一推理日志。`level` 可传 'DEBUG' / 'INFO' / logging.DEBUG 等。"""
    if isinstance(level, str):
        lvl = getattr(logging, level.upper(), logging.DEBUG)
    else:
        lvl = int(level)
    return InferenceLog(log_dir=log_dir, session_name=session_name,
                        level=lvl, log_tokens=log_tokens)


__all__ = [
    'DEFAULT_LOG_DIR',
    'ABCInferenceAdapter',
    'InferenceLog',
    'setup_inference_log',
]
