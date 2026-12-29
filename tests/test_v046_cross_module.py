"""v0.4.6 — 跨模块一致性回归测试。

覆盖链路：Dataset（fig/cadence 覆盖率校验）→ Tokenizer → Model →
Training（phase provenance / 词表迁移 / checkpoint 写入）→ Checkpoint →
Inference（CLI 加载语义校验）→ MusicXML（生成/渲染可解析）→ Bench（L1/L3）
→ Experiment Archive（状态/指纹/manifest）→ Statistics → Paper Figures →
Evidence Registry。

只使用 CPU、极小模型与临时目录；真实 GPU 训练不在测试范围。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / 'experiments' / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


@pytest.fixture(scope='module')
def tk():
    from chopinote_dataset.tokenizer import REMITokenizer
    return REMITokenizer()


def _cfg(vocab_size):
    from chopinote_model.config import ModelConfig
    return ModelConfig(
        vocab_size=vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64,
        max_seq_len=128, dropout=0.0,
        use_section_attention=False, use_ssf=False,
        use_ssf_reconstruction=False, use_voice_bias=False,
        use_voice_identity=False, use_figuration=False, use_cadence=False,
        use_dur_sat=False, use_func_section=False, use_func_bar=False,
        use_func_beat=False, use_voice_count=False,
        use_measure_in_section=False, use_voice_weighted_loss=False)


def _trainer(tk, tmp_path):
    from chopinote_model.config import TrainingConfig
    from chopinote_model.model import MusicTransformer
    from chopinote_model.train import Trainer
    cfg = _cfg(tk.vocab_size)
    tc = TrainingConfig(
        compile=False, use_fp8=False, ema_beta=0.0, batch_size=2,
        gradient_checkpointing=False, warmup_steps=1, total_steps=4,
        logging_steps=1, eval_steps=0, save_steps=0,
        output_dir=str(tmp_path / 'ckpt'), log_dir=str(tmp_path / 'logs'),
        experiment_id='exp-cross')
    torch.manual_seed(0)
    return Trainer(MusicTransformer(cfg), cfg, tc, torch.device('cpu')), cfg


def _loader(vocab_size, n=3):
    from torch.utils.data import DataLoader

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return n

        def __getitem__(self, i):
            ids = torch.randint(4, vocab_size, (2, 8))
            return {'input_ids': ids, 'labels': ids.clone(),
                    'attention_mask': torch.ones_like(ids)}

    return DataLoader(DS(), batch_size=1, collate_fn=lambda b: b[0])


def test_training_loop_records_executed_phases_in_checkpoint(tk, tmp_path):
    """真实训练循环 → checkpoint 记录实际 phase 与步数（单阶段）。"""
    tr, _ = _trainer(tk, tmp_path)
    tr._run_training_loop(_loader(tk.vocab_size), total_steps=2,
                          warmup_steps=1, lr=1e-4, phase_name='finetune')
    tr._join_save_thread()
    steps = sorted((tmp_path / 'ckpt').glob('step_*.pt'),
                   key=lambda p: int(p.stem.split('_')[1]))
    assert steps
    from chopinote_model.checkpoint import load_checkpoint
    ck = load_checkpoint(steps[-1])
    assert ck['executed_phases'] == ['finetune']
    assert ck['phase_steps_executed'] == {'finetune': 2}
    assert ck['phase_steps_this_run'] == {'finetune': 2}
    # checkpoint 带 tokenizer 语义信息
    assert 'tokenizer_vocab' in ck and 'tokenizer_fingerprint' in ck
    assert ck['experiment_id'] == 'exp-cross'


def test_trainer_checkpoint_roundtrip_preserves_token_semantics(tk, tmp_path):
    """训练 → checkpoint → 重新加载：embedding/lm_head 按 token 语义保持一致。"""
    tr, cfg = _trainer(tk, tmp_path)
    tr._run_training_loop(_loader(tk.vocab_size), total_steps=2,
                          warmup_steps=1, lr=1e-4, phase_name='finetune')
    tr._join_save_thread()
    ckpt_path = sorted((tmp_path / 'ckpt').glob('step_*.pt'))[-1]
    saved = tr.model.token_embedding.weight.detach().clone()

    tr2, _ = _trainer(tk, tmp_path / 'reload')
    tr2.load_checkpoint(str(ckpt_path))
    assert tr2._tokenizer_migration_report['status'] == 'new'
    assert torch.allclose(tr2.model.token_embedding.weight, saved)
    assert torch.allclose(tr2.model.lm_head.weight, saved)
    assert tr2._tokenizer_migration_report.get('legacy_opt_in') is False


def test_cli_load_model_rejects_legacy_checkpoint_without_opt_in(
        tk, tmp_path, monkeypatch, capsys):
    """CLI 推理路径与训练路径同一校验口径：无 tokenizer 元数据拒绝加载。"""
    import chopinote_cli.main as cli
    tr, cfg = _trainer(tk, tmp_path)
    ck = {
        'step': 1,
        'model_state_dict': {k: v.detach().clone()
                             for k, v in tr.model.state_dict().items()},
        'config': {},
    }
    path = tmp_path / 'legacy.pt'
    torch.save(ck, path)
    monkeypatch.delenv('CHOPINOTE_ALLOW_LEGACY_TOKENIZER_MISMATCH',
                       raising=False)
    with pytest.raises(SystemExit) as exc:
        cli.load_model(str(path), 'cpu')
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert '拒绝加载' in out


def test_cli_load_model_accepts_new_checkpoint(tk, tmp_path):
    import chopinote_cli.main as cli
    tr, cfg = _trainer(tk, tmp_path)
    tr._run_training_loop(_loader(tk.vocab_size), total_steps=2,
                          warmup_steps=1, lr=1e-4, phase_name='finetune')
    tr._join_save_thread()
    ckpt_path = sorted((tmp_path / 'ckpt').glob('step_*.pt'))[-1]
    model, config, step, loss = cli.load_model(str(ckpt_path), 'cpu')
    assert step == 2
    assert config.vocab_size == tk.vocab_size


def test_generated_musicxml_is_valid_for_evidence_chain(tk, tmp_path):
    """Tokenizer → renderer → 生成 MusicXML → evidence 的内容校验通过。"""
    import evidence
    from chopinote_dataset.renderer import REMIToMusicXML
    # 与 converter/renderer 的 token 语法一致：TimeSig 后先 <Bar> 再 Position
    names = ['<Tonic C>', '<TimeSig 4/4>', '<Bar>', '<Position 0>',
             '<Program 0>', '<Voice 0>', '<Note_ON 0>', '<Velocity 4>',
             '<Duration 4>', '<Bar>']
    toks = [tk.encode_token(n) for n in names]
    out = tmp_path / 'gen.musicxml'
    REMIToMusicXML().render_from_tokens(toks, str(out), fast_path=True)
    ok, why = evidence._is_valid_musicxml(out)
    assert ok, f'渲染出的 MusicXML 未通过证据内容校验: {why}'


def test_bench_report_l1_l3_use_new_version_and_rule_integrity(tk):
    """bench 报告：metrics_version=6，L3 带 rule_integrity/rule_status。"""
    from chopinote_bench import version
    assert version.METRICS_VERSION == '7'
    from chopinote_bench.metrics.theory import evaluate_theory_rules
    from chopinote_bench.ir import Measure, Note, Score
    n = Note(pitch=60, onset=0.0, duration=4.0, duration_ticks=1920,
             velocity=64, voice=1, staff=1, is_rest=False,
             is_tie_start=False, is_tie_stop=False)
    m = Measure(number=1, time_signature=(4, 4), key_signature='C_major',
                key_fifths=0, mode='major', notes=[n])
    res = evaluate_theory_rules(Score(measures=[m]))
    assert 'rule_integrity' in res
    assert res.get('rule_status')
    assert res['rule_integrity']['rule_coverage'] is not None


def test_analysis_theory_uses_new_parallel_semantics(tk, tmp_path):
    """生成乐谱分析（ABC evaluate_theory）使用事件级平行判定：静态五度不计违规。"""
    from chopinote_abc.parser import Measure, Note, Score
    from chopinote_abc.constraints import evaluate_theory
    def mk(i, p1, p2):
        return Measure(number=i, time_signature=(4, 4), key_signature='C_major',
                       key_fifths=0, mode='major', notes=[
                           Note(pitch=p1, onset=0.0, duration=4.0,
                                duration_ticks=1920, velocity=64, voice=1,
                                staff=1, is_rest=False, is_tie_start=False,
                                is_tie_stop=False),
                           Note(pitch=p2, onset=0.0, duration=4.0,
                                duration_ticks=1920, velocity=64, voice=2,
                                staff=1, is_rest=False, is_tie_start=False,
                                is_tie_stop=False)])
    static = Score(measures=[mk(1, 48, 55), mk(2, 48, 55)])
    moving = Score(measures=[mk(1, 48, 55), mk(2, 50, 57)])
    r_static = evaluate_theory(static)
    r_moving = evaluate_theory(moving)
    assert r_static['by_rule'].get('parallel_fifth') in (None, [])
    assert len(r_moving['by_rule'].get('parallel_fifth') or []) == 1
    assert r_moving['score'] < r_static['score']


def test_archive_status_flows_into_summarize(tmp_path):
    """run 状态（completed_with_warnings）在 summarize 中不算有效结果（除非显式接受）。"""
    import archive
    import summarize
    runs = tmp_path / 'runs'
    run = runs / 'exp1'
    run.mkdir(parents=True)
    (run / 'manifest.json').write_text(json.dumps({
        'experiment_id': 'exp1', 'suite': 's', 'trial': 'baseline',
        'random_seed': 42, 'status': 'completed_with_warnings',
        'run_mode': 'development',
    }), encoding='utf-8')
    (run / 'status.json').write_text(json.dumps({
        'experiment_id': 'exp1', 'status': 'completed_with_warnings',
    }), encoding='utf-8')
    (run / 'eval_metrics.jsonl').write_text(json.dumps({
        'experiment_id': 'exp1', 'seed': 42, 'score': 0.7,
    }) + '\n', encoding='utf-8')

    collected = summarize.collect_runs(runs)
    agg_default = summarize.aggregate(collected)
    m_default = agg_default['suites']['s']['trials']['baseline']['metrics'].get(
        'eval_score_mean')
    assert m_default is None or m_default.get('n') in (0, None)
    agg_partial = summarize.aggregate(collected, accept_partial=True)
    m_partial = agg_partial['suites']['s']['trials']['baseline']['metrics'].get(
        'eval_score_mean')
    assert m_partial is not None and m_partial.get('n') == 1


def test_paper_figures_mark_non_research_runs(tmp_path):
    """paper_figures 对非 research run 标 formal_research=False（不悄悄当正式数据）。"""
    import paper_figures as pf
    runs = tmp_path / 'runs'
    run = runs / 'exp1'
    run.mkdir(parents=True)
    (run / 'manifest.json').write_text(json.dumps({
        'experiment_id': 'exp1', 'suite': 's', 'trial': 'baseline',
        'random_seed': 42, 'status': 'completed', 'run_mode': 'smoke',
    }), encoding='utf-8')
    (run / 'status.json').write_text(json.dumps({
        'experiment_id': 'exp1', 'status': 'completed'}), encoding='utf-8')
    rows = [json.dumps({
        'experiment_id': 'exp1', 'global_step': i, 'phase': 'p',
        'record_type': 'train', 'metrics': {'train_loss': 2.0 - 0.1 * i},
    }) for i in range(1, 4)]
    (run / 'train_metrics.jsonl').write_text('\n'.join(rows) + '\n',
                                             encoding='utf-8')
    out = tmp_path / 'figs'
    out.mkdir()
    manifest: list[dict] = []
    pf.fig_training_loss(runs, out, None, manifest)
    entry = manifest[0]
    assert entry['figure'] == 'training_loss_curves'
    assert entry['run_modes'] == ['smoke']
    assert entry['formal_research'] is False
    assert entry.get('warning')
