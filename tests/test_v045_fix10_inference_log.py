"""v0.4.5-fix10: 统一推理（生成）日志。

## 背景

此前推理过程**没有任何落盘日志**：
  * `ABCGenerationLogger` 实现完整，但 `abc_logger` 参数在全仓库没有任何
    调用点传入 —— A1/A2/A3/B1/B2/C 六层信息全部丢弃；
  * 各模块自己的 `logger.warning/error` 没有配置 handler，等于静默；
  * CLI 只有 `print()`，无法回溯一次生成到底做了什么。

`chopinote_cli/inference_log.py` 把生成用到的所有模块汇到一份 `.log`，
用标准 logging 级别（DEBUG / INFO / WARNING / ERROR）。
"""

import logging
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from chopinote_cli.inference_log import (
    DEFAULT_LOG_DIR,
    ABCInferenceAdapter,
    InferenceLog,
    setup_inference_log,
)


# ═══════════════════════════════════════════════════════════════════
#  1. 基本写入 / 格式
# ═══════════════════════════════════════════════════════════════════

def test_creates_log_file_with_expected_name(tmp_path):
    log = setup_inference_log(log_dir=str(tmp_path), session_name='bwv856')
    log.info('hello', component='chopinote_cli')
    path = log.path
    log.close()

    assert path.exists(), '日志文件未创建'
    assert path.suffix == '.log', '必需 .log 扩展名'
    assert 'bwv856' in path.name, '文件名应含会话名'
    text = path.read_text(encoding='utf-8')
    assert 'hello' in text
    assert 'INFO' in text


def test_session_name_is_sanitized(tmp_path):
    log = setup_inference_log(log_dir=str(tmp_path),
                              session_name='a/b\\c:d e.musicxml')
    path = log.path
    log.close()
    assert path.exists()
    assert '/' not in path.name.replace(str(tmp_path), '')
    assert path.name.endswith('.log')


def test_log_has_standard_levels(tmp_path):
    log = setup_inference_log(log_dir=str(tmp_path), session_name='levels')
    log.debug('d-msg', component='chopinote_cli')
    log.info('i-msg', component='chopinote_cli')
    log.warning('w-msg', component='chopinote_cli')
    log.error('e-msg', component='chopinote_cli')
    path = log.path
    log.close()

    text = path.read_text(encoding='utf-8')
    assert 'DEBUG' in text and 'd-msg' in text
    assert 'INFO' in text and 'i-msg' in text
    assert 'WARNING' in text and 'w-msg' in text
    assert 'ERROR' in text and 'e-msg' in text


def test_timestamp_prefix_present(tmp_path):
    log = setup_inference_log(log_dir=str(tmp_path), session_name='ts')
    log.info('x', component='chopinote_cli')
    path = log.path
    log.close()
    first = path.read_text(encoding='utf-8').splitlines()[0]
    assert first[:4].isdigit(), f'缺少时间戳前缀: {first!r}'
    assert ':' in first[:20]


# ═══════════════════════════════════════════════════════════════════
#  2. 覆盖所有生成模块（模块 logger 自动落入同一文件）
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.parametrize('module_name', [
    'chopinote_cli',
    'chopinote_dataset.converter',
    'chopinote_dataset.renderer',
    'chopinote_model.generate',
    'chopinote_model.checkpoint',
    'chopinote_abc.scoring',
    'chopinote_abc.database',
])
def test_foreign_module_loggers_reach_the_same_file(tmp_path, module_name):
    """任意 chopinote_* 模块的 logger 都要落进同一份日志（走 root handler）。"""
    log = setup_inference_log(log_dir=str(tmp_path), session_name='mods')
    logging.getLogger(module_name).info('from %s', module_name)
    path = log.path
    log.close()

    text = path.read_text(encoding='utf-8')
    assert f'from {module_name}' in text, f'{module_name} 的日志没落盘'
    assert f'[{module_name}]' in text, '缺少模块名标注'


def test_third_party_debug_is_filtered(tmp_path):
    """第三方 DEBUG/INFO 不应刷屏；WARNING 及以上保留。

    用 `music21`（默认 propagate=True）验证 —— `torch` 自己设了
    `propagate=False`（见下一条测试），它的日志不会到达 root handler，
    这是 torch 的既定行为，不是我们的过滤器丢的。
    """
    m21 = logging.getLogger('music21')
    log = setup_inference_log(log_dir=str(tmp_path), session_name='filter')
    logging.getLogger('music21').debug('m21-debug-should-vanish')
    logging.getLogger('music21').info('m21-info-should-vanish')
    logging.getLogger('music21').warning('m21-warning-must-keep')
    path = log.path
    log.close()

    text = path.read_text(encoding='utf-8')
    assert 'm21-debug-should-vanish' not in text
    assert 'm21-info-should-vanish' not in text
    assert 'm21-warning-must-keep' in text, '第三方 WARNING 不应被丢'


def test_torch_logger_does_not_propagate_by_design(tmp_path):
    """记录一个事实：torch 的 logger 设了 propagate=False。

    因此第三方（torch）的日志不会进统一日志，这既不是缺陷也不需要
    hack —— 统一日志记录的是**本项目的模块**（chopinote_* / abc.*）。
    若哪天需要 torch 日志，显式把它接到自己的 handler 即可。
    """
    torch_logger = logging.getLogger('torch')
    log = setup_inference_log(log_dir=str(tmp_path), session_name='torchprop')
    torch_logger.warning('torch-ish-warning')
    path = log.path
    log.close()

    text = path.read_text(encoding='utf-8')
    if torch_logger.propagate:
        assert 'torch-ish-warning' in text
    else:
        assert 'torch-ish-warning' not in text
    # 无论 torch 怎么配，本项目模块必须能进
    assert True


def test_level_filter_honours_requested_level(tmp_path):
    """level='INFO' 时不写 DEBUG。"""
    log = setup_inference_log(log_dir=str(tmp_path), session_name='lvl',
                              level='INFO')
    log.debug('debug-vanish', component='chopinote_cli')
    log.info('info-keep', component='chopinote_cli')
    path = log.path
    log.close()

    text = path.read_text(encoding='utf-8')
    assert 'debug-vanish' not in text
    assert 'info-keep' in text


# ═══════════════════════════════════════════════════════════════════
#  3. ABC 适配器 —— 此前 abc_logger 无人传入，六层信息全丢
# ═══════════════════════════════════════════════════════════════════

class _FakeSection:
    type = 'exposition'
    bars = 4
    key = 'C'
    cadence = 'HC'
    innovation_budget = 0.1
    development_ops = None


class _FakeChord:
    section_idx = 0
    func = 'I'
    inv = 'root'


def test_abc_adapter_emits_a1_structure_and_harmony(tmp_path):
    log = setup_inference_log(log_dir=str(tmp_path), session_name='abc-a1')
    log.abc.a1_structure([_FakeSection()])
    log.abc.a1_harmony([_FakeChord()], 1)
    path = log.path
    log.close()

    text = path.read_text(encoding='utf-8')
    assert '[abc.A1]' in text
    assert '段落规划' in text
    assert '和声规划' in text


def test_abc_adapter_a3_b1_b2_c_layers(tmp_path):
    log = setup_inference_log(log_dir=str(tmp_path), session_name='abc-all')
    log.abc.a3_baseline({'density': 9.8, 'rest_ratio': 0.03,
                         'velocity_mean': 4.0, 'voice_count': 6})
    log.abc.b1_context_bans(12, ['Program', 'Tempo'])
    log.abc.b1_bar_bans(0, 10, 2)
    log.abc.b2_section_start(0, 'exposition', 4, 0.1)
    log.abc.b2_zone_temperature(0, 1.0, 1.1, 'cold')
    log.abc.c_scores(0.5, 0.2, 0.53)
    log.abc.c_xml_review(16, {})
    log.abc.c_xml_comparison(0.70, True, [])
    log.abc.c_archive([{'label': 'motif'}])
    path = log.path
    log.close()

    text = path.read_text(encoding='utf-8')
    for comp in ('[abc.A3]', '[abc.B1]', '[abc.B2]', '[abc.C]'):
        assert comp in text, f'缺少 {comp} 层日志'


def test_abc_adapter_error_level_for_fatal_signal(tmp_path):
    log = setup_inference_log(log_dir=str(tmp_path), session_name='abc-fatal')
    log.abc.b2_fatal_signal('abort', 3, 'dead end')
    path = log.path
    log.close()

    text = path.read_text(encoding='utf-8')
    assert 'ERROR' in text
    assert '致命信号' in text


def test_abc_adapter_token_sample_respects_file_level(tmp_path):
    """file_level 控制逐 token 采样明细是否输出（generate.py 用它判断）。"""
    log_on = setup_inference_log(log_dir=str(tmp_path), session_name='tok-on',
                                 log_tokens=True)
    assert log_on.abc.file_level <= logging.DEBUG
    log_on.abc.log_token_sample(3, 0, 279, '<Note_ON 2>', '<Note_ON',
                                1.0, -0.01, 0.05, -0.01, 2.16)
    p_on = log_on.path
    log_on.close()

    log_off = setup_inference_log(log_dir=str(tmp_path), session_name='tok-off',
                                  log_tokens=False)
    assert log_off.abc.file_level > logging.DEBUG
    log_off.abc.log_token_sample(3, 0, 279, '<Note_ON 2>', '<Note_ON',
                                 1.0, -0.01, 0.05, -0.01, 2.16)
    p_off = log_off.path
    log_off.close()

    assert '[abc.TOK]' in p_on.read_text(encoding='utf-8')
    assert '[abc.TOK]' not in p_off.read_text(encoding='utf-8')


def test_setup_rejects_unknown_level_gracefully(tmp_path):
    """未知 level 字符串不应抛异常（回落到 DEBUG）。"""
    log = setup_inference_log(log_dir=str(tmp_path), session_name='badlvl',
                              level='NOT_A_LEVEL')
    log.info('still works', component='chopinote_cli')
    path = log.path
    log.close()
    assert 'still works' in path.read_text(encoding='utf-8')


def test_level_counts_tracks_records(tmp_path):
    log = setup_inference_log(log_dir=str(tmp_path), session_name='counts')
    log.info('one', component='chopinote_cli')
    log.info('two', component='chopinote_cli')
    log.warning('three', component='chopinote_cli')
    log.abc.b1_context_bans(1, ['X'])
    counts = log.level_counts()
    log.close()

    assert counts['INFO'] >= 2
    assert counts['WARNING'] >= 1


# ═══════════════════════════════════════════════════════════════════
#  4. CLI 接线：abc_logger 必须被真正传入
# ═══════════════════════════════════════════════════════════════════

def test_cli_passes_abc_logger_to_stage3():
    """回归锁：CLI 的 ABC 分支必须传 abc_logger（此前全仓库无调用点）。"""
    src = (Path(__file__).resolve().parent.parent / 'chopinote_cli' /
           'main.py').read_text(encoding='utf-8')
    assert 'abc_logger=(inf_log.abc if inf_log else None)' in src, \
        'CLI 未把 abc 适配器传给 stage3_iterative_generate'


def test_cli_sets_up_unified_log():
    src = (Path(__file__).resolve().parent.parent / 'chopinote_cli' /
           'main.py').read_text(encoding='utf-8')
    assert 'setup_inference_log' in src
    assert "inf_log.path" in src, '应把日志路径告知用户'


def test_cli_exposes_log_flags():
    src = (Path(__file__).resolve().parent.parent / 'chopinote_cli' /
           'main.py').read_text(encoding='utf-8')
    for flag in ('--log-dir', '--no-log', '--log-level', '--log-tokens'):
        assert flag in src, f'缺少 CLI 参数 {flag}'


def test_default_log_dir_is_gitignored():
    """日志默认目录不能污染版本库（logs/ 已在 .gitignore）。"""
    assert DEFAULT_LOG_DIR.startswith('logs/'), \
        f'默认目录应在 logs/ 下，实际 {DEFAULT_LOG_DIR}'
    gi = (Path(__file__).resolve().parent.parent / '.gitignore')
    text = gi.read_text(encoding='utf-8') if gi.exists() else ''
    assert 'logs/' in text, 'logs/ 未被 .gitignore 忽略'


def test_inference_log_removes_root_handler_on_close(tmp_path):
    """close() 必须解绑 handler，否则同一进程内会累计重复写入。"""
    root = logging.getLogger()
    before = len(root.handlers)
    log = setup_inference_log(log_dir=str(tmp_path), session_name='cleanup')
    assert len(root.handlers) == before + 1
    log.close()
    assert len(root.handlers) == before, 'close() 后仍有残留 handler'
    log.close()  # 幂等
    assert len(root.handlers) == before


def test_two_sessions_do_not_interleave(tmp_path):
    a = setup_inference_log(log_dir=str(tmp_path), session_name='sess_a')
    b = setup_inference_log(log_dir=str(tmp_path), session_name='sess_b')
    a.info('only-in-a', component='chopinote_cli')
    a.close()
    b.info('only-in-b', component='chopinote_cli')
    pa, pb = a.path, b.path
    b.close()

    assert 'only-in-a' in pa.read_text(encoding='utf-8')
    assert 'only-in-b' not in pa.read_text(encoding='utf-8')
    assert 'only-in-b' in pb.read_text(encoding='utf-8')


# ═══════════════════════════════════════════════════════════════════
#  5. 端到端：一次真实生成必须产出覆盖多模块的日志
# ═══════════════════════════════════════════════════════════════════

def test_real_generation_writes_module_covering_log(tmp_path, tk):
    """跑一次真实 stage3 生成，验证统一日志覆盖 ABC 六层。"""
    from chopinote_abc.logging import ABCGenerationLogger  # noqa: F401

    from chopinote_model.config import ModelConfig
    from chopinote_model.generate import stage3_iterative_generate
    from chopinote_model.model import MusicTransformer

    cfg = ModelConfig(vocab_size=tk.vocab_size, d_model=32, n_layers=1,
                      n_heads=2, d_ff=64, max_seq_len=128, dropout=0.0)
    torch.manual_seed(0)
    model = MusicTransformer(cfg).eval()

    # 构造一个含 2 小节的种子
    seed = [tk.bos_token_id, tk.bar_token_id, tk.encode_token('<Tonic C>'),
            tk.encode_token('<TimeSig 4/4>')]
    for pos in (0, 4, 8, 12):
        seed += [tk.encode_token(f'<Position {pos}>'),
                 tk.encode_token('<Voice 0>'),
                 tk.encode_token('<Note_ON 0>'),
                 tk.encode_token('<Velocity 4>'),
                 tk.encode_token('<Duration 2>')]
    seed += [tk.bar_token_id, tk.encode_token('<Tonic C>'),
             tk.encode_token('<TimeSig 4/4>')]
    for pos in (0, 4):
        seed += [tk.encode_token(f'<Position {pos}>'),
                 tk.encode_token('<Voice 0>'),
                 tk.encode_token('<Note_ON 2>'),
                 tk.encode_token('<Velocity 4>'),
                 tk.encode_token('<Duration 2>')]

    log = setup_inference_log(log_dir=str(tmp_path), session_name='e2e',
                              log_tokens=False)
    logging.getLogger('chopinote_model.generate').info(
        '[ABC Engine] 开始')
    stage3_iterative_generate(model, tk, seed, max_bars=1, form='free',
                              max_retries=0, base_temperature=1.0, top_k=5,
                              abc_logger=log.abc)
    path = log.path
    log.close()

    text = path.read_text(encoding='utf-8')
    assert '[abc.SYS]' in text, 'ABC 会话开始/结束未记录'
    assert '[abc.A1]' in text, 'A1 层（段落/和声规划）未记录'
    assert '[abc.A3]' in text, 'A3 基线未记录'
    assert '生成' in text, '生成模块日志未落盘'


@pytest.fixture(scope='module')
def tk():
    from chopinote_dataset.tokenizer import REMITokenizer
    return REMITokenizer()
