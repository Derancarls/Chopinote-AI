"""模型超参和训练配置。"""
import os
from dataclasses import dataclass, field
from typing import List, Optional, Set

# ── 段落感知常量 ────────────────────────────────────────────
# section_id=0 / section_type=0 统一表示"无段落"
# 所有模块必须引用此常量，禁止硬编码 0
NO_SECTION_ID: int = 0
NO_SECTION_TYPE_ID: int = 0

# W2.4: 段落类型数从 tokenizer 的单一真源派生。
# 语义是「ID 空间大小」：合法 ID 是 0..len(SECTION_NAMES)，其中 0 是
# NO_SECTION_TYPE_ID（无段落），1..21 对应 SECTION_NAMES。因此是 N+1。
from chopinote_dataset.tokenizer import REMITokenizer as _REMITokenizer  # noqa: E402

_N_SECTION_TYPES: int = len(_REMITokenizer.SECTION_NAMES) + 1


@dataclass
class ModelConfig:
    """Decoder-only Transformer 超参数（适配 RTX 5090 32GB）。"""
    # Bump when checkpoint weights acquire new forward-time semantics. Missing
    # values in legacy checkpoints preserve the old SDPA/inactive-bias behavior
    # during inference.
    behavior_version: int = 1
    vocab_size: int = 654                     # v0.4.5: 606 → 654 (8 voice slots × 11 FigV)
    d_model: int = 2048
    n_layers: int = 24
    n_heads: int = 32
    d_ff: int = 8192
    max_seq_len: int = 4096
    dropout: float = 0.15
    pad_token_id: int = 0
    bar_token_id: int = 4
    max_measures: int = 256
    rope_theta: float = 10000.0
    gradient_checkpointing: bool = True

    # --- 段落感知（paragraph-aware） ---
    use_section_attention: bool = True
    # W2.4: 段落类型数由 tokenizer 的单一真源派生（= len(SECTION_NAMES)），
    # 不再硬编码 22。
    n_section_types: int = _N_SECTION_TYPES
    n_section_bars_classes: int = 128
    max_sections: int = 64
    sec_bias_decay_len: int = 16
    sec_bias_alpha_init: float = 0.5
    sec_bias_beta_init: float = 0.15
    sec_bias_gamma_init: float = 0.05
    sec_bias_delta_init: float = 0.2
    # W3.7: 辅助损失权重的语义统一为「加权和」——
    #   total = token_loss + Σ w_i * l_i   （不做 /Σw_i 归一）
    # 每个 w_i 就是该项对总损失的**绝对**贡献系数，缩放它会线性改变该项
    # 的梯度占比（单测 test_aux_loss_weight_scaling 锁定这一点）。
    # 主损失 token_loss 的归一化是 sum(w*ce)/count(valid & w>0)（见
    # train._compute_weighted_loss 与 test_loss_mask_packing._manual_loss）。
    sec_loss_weight: float = 0.03
    sec_bars_loss_weight: float = 0.0
    sec_bias_param_max: float = 2.0

    # --- SSF (Sliding Scale Field) 调性编码 ---
    use_ssf: bool = True
    # v0.4.2-fix9: 三粒度 × 12 半音 = 36（TonicField / LocalField / BeatField）
    # 旧值 12 只承载了一路，且值是 5 个 func 模板查表展开。
    ssf_dim: int = 36
    use_ssf_reconstruction: bool = True
    ssf_loss_weight: float = 0.1
    # W3.1: SSF 重建头的目标偏移（单位：token 位置）。
    #
    # 旧实现 `ssf_target = batch['ssf_fields']` 与输入侧信道**同源同位置** ——
    # 该目标已经通过 `ssf_proj` 注入 hidden state，头只要学会恒等复制就能把
    # 损失压到 0。辅助头因此不提供任何梯度信号，只增加参数与损失项。
    #
    # 现在目标改为下一个位置的 SSF 场（shift 1）：这是模型在当前步看不到的
    # 量，与「和声前瞻」的研究目标一致，也让 SSF 头成为一个真正的预测任务。
    ssf_recon_target_shift: int = 1
    # ── SSF 重构 loss 的**子空间**权重 ──────────────────────────
    # 每个权重作用于对应粒度的**全部 12 维**，不是单个维度：
    #   TonicField  = dim[0:12]   调性/调式环境（段级）
    #   LocalField  = dim[12:24]  小节级和声状态
    #   BeatField   = dim[24:36]  拍级和声状态
    # 旧实现 `dim_weights[0] = ssf_tonic_weight` 只改第 0 维（主音一个音级），
    # 与参数名的语义不符 —— 名字叫 tonic_weight 却只加权 1/12 的 TonicField。
    # 旧默认值 1.0 / 0.5 / (Beat 缺失→沿用 local 0.5) 保持不变。
    ssf_tonic_weight: float = 1.0     # 作用于 dim[0:12]  全部 TonicField
    ssf_local_weight: float = 0.5     # 作用于 dim[12:24] 全部 LocalField
    ssf_beat_weight: float = 0.5      # 作用于 dim[24:36] 全部 BeatField
    use_circular_ssf_loss: bool = False    # SSF dimensions are tonic-anchored; do not rotate targets by default

    # ── 段落调性分类（key_head）────────────────────────────────
    # key_head 预测**离散调性**（13 类：0=未知 + 12 个主音），用
    # `sec_keys_target` 做 CE 分类；不再回归完整 36 维 SSF ——
    # 那是 ssf_reconstruction_head 的职责，两个 Head 原本 target 完全相同、
    # 在同一 hidden state 上重复优化同一目标。
    # 设为 0.0 可在不改结构的前提下关掉这一项（等价于禁用 key loss）。
    sec_key_loss_weight: float = 0.03
    n_key_classes: int = 13            # 0=未知 + 12 主音（与 _TONIC_NAME_TO_ID 一致）

    # --- 和声色彩空间（Harmony Color Space）预留接口 ---
    #
    # 设计意图（colorharmony.cn 理论）：把每个和弦抽象为三维色彩空间里的
    # 坐标点，用「张力」与「温度」描述静态色彩，用坐标点的移动描述动态进行。
    # 这是叠在 SSF 之上的更高一层和声表示——SSF 是最基础的滑动半音阶场，
    # 负责控制和声进行；和声色彩空间负责表达和弦自身的色彩位置。
    #
    # 当前状态：**仅预留结构，未实现任何数据生产端**。
    #   - harmony_color_dim = 0（默认）→ 不创建任何模块，参数量为 0，
    #     不影响训练/推理，旧 checkpoint 完全兼容。
    #   - 未来启用时：把 dim 设为 3（或该理论确认的维数），在 dataset 侧
    #     补一路 per-token 浮点向量，forward 传入 harmony_color 即可，
    #     模型结构无需再改。
    #
    # 已知的三轴字段（来自该站数据结构，尚未确认最终公式）：
    #   consonance 协和度 / direction 和弦方向(rad) / temperature 静态温度
    #   staticTension 静态张力 / lowerPole 下极点音 / upperPole 上极点音
    use_harmony_color: bool = False        # 总开关；dim>0 时才真正生效
    harmony_color_dim: int = 0             # 0=未启用；预计 3（张力/温度/方向）
    harmony_color_loss_weight: float = 0.1 # 未来若加辅助 loss 的权重

    # --- 声部感知（voice-aware） ---
    use_voice_count: bool = True
    n_voices: int = 16
    # v0.3.0 新增: per-voice identity embedding
    use_voice_identity: bool = True
    n_voice_ids: int = 9                    # 0=structural, 1..8=Voice 0..7（槽位见 REMITokenizer.MAX_VOICE_SLOTS）
    use_voice_bias: bool = True
    voice_same_init: float = 0.3            # 同声部历史吸引
    voice_samepos_init: float = 0.1         # 同位置跨声部协调
    # v0.3.4: voice-weighted loss
    use_voice_weighted_loss: bool = True    # 外声部 (V0/V3) loss ×1.5
    voice_outer_weight: float = 1.5         # V0/V3 权重乘数
    voice_inner_weight: float = 1.0         # V1/V2 权重 (基准)

    # --- 织体感知（figuration） ---
    use_figuration: bool = True
    n_fig_types: int = 12

    # --- 终止式感知（cadence） ---
    use_cadence: bool = True
    n_cadence_types: int = 6                # 0=none, 1-5=PAC/IAC/HC/DC/PC
    # v0.3.4: cadence-contrastive loss
    use_cadence_contrastive: bool = False    # NT-Xent contrastive on cadence zones (opt-in)
    cadence_contrastive_weight: float = 0.05
    cadence_proj_dim: int = 64              # projection dim for contrastive head

    # --- 功能化和声语法（functional harmony, 三粒度并行） ---
    use_func_section: bool = True            # 段落级
    use_func_bar: bool = True                # 小节级
    use_func_beat: bool = True               # 节拍级 (Position粒度)
    n_func_types: int = 5                    # 0=PAD, 1=T, 2=SD, 3=D, 4=SDom

    # --- 时值饱和度（DurSat） ---
    use_dur_sat: bool = True
    dur_sat_buckets: int = 33               # 0/32 ~ 32/32 (grid_size + 1, v0.4.2)

    # --- QK-Norm（稳定注意力） ---
    use_qk_norm: bool = True
    use_head_scale: bool = True

    # --- 节内位置感知 ---
    use_measure_in_section: bool = True
    max_measures_in_section: int = 32

    # --- Attention 软上限 ---
    attn_logit_cap: float = 0.0            # >0 enables exact manual soft-cap path

    # --- MTP (Multi-Token Prediction) ---
    num_mtp_heads: int = 0                  # 0=disabled, 1=extra t+2 head, 2=t+2,t+3
    mtp_decay: float = 0.3                  # λ: loss weight decay per future step

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, \
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        # v0.4.2-fix6: dur_sat_buckets must be grid_size + 1. The bucket is the
        # accumulated bar duration clamped to grid_size, so it needs grid_size+1
        # distinct values (0/32 … 32/32). Both dataset and model derive their
        # ceiling from this field; nothing tied it to the tokenizer's grid_size,
        # so the two only agreed by coincidence and a future grid change would
        # silently index past the embedding.
        from chopinote_dataset.tokenizer import REMITokenizer
        _grid = REMITokenizer().grid_size
        assert self.dur_sat_buckets == _grid + 1, (
            f'dur_sat_buckets ({self.dur_sat_buckets}) must equal '
            f'tokenizer grid_size + 1 ({_grid + 1})')


    @classmethod
    def from_gpu(cls, profile=None) -> 'ModelConfig':
        """根据 GPU 能力返回调优后的 ModelConfig（适用于训练场景）。

        Args:
            profile: SystemProfile，为 None 时自动检测。

        Returns:
            ModelConfig 实例，架构字段保持默认值（1.21B），
            仅调优 gradient_checkpointing / use_fp8 等训练相关字段。
        """
        from chopinote_model.auto_config import detect_system, suggest_training

        if profile is None:
            profile = detect_system()
        hints = suggest_training(profile)

        cfg = cls(
            gradient_checkpointing=hints.suggested_gradient_checkpointing,
        )
        # 注入额外 hint 供 TrainingConfig 参考
        cfg._suggested_batch_size = hints.suggested_batch_size
        cfg._suggested_fp8 = hints.suggested_fp8
        cfg._suggested_memory_fraction = hints.suggested_memory_fraction
        return cfg


@dataclass
class TokenLossMask:
    """定义哪些 token 类别在 loss 计算中被屏蔽（ignore_index=-100）。

    用于 MIDI 预训练阶段：屏蔽 MIDI 中不存在的表现力标记，
    使模型专注于学习音符骨架（音高/节奏/和声/声部）。
    """
    mask_clef: bool = True
    mask_dynamic: bool = True
    mask_hairpin: bool = True
    mask_artic: bool = True
    mask_ornament: bool = True
    mask_pedal: bool = True
    mask_slur: bool = True
    mask_octave: bool = True
    mask_arpeggio: bool = True
    mask_grace_note: bool = True
    mask_repeat: bool = True
    mask_jump: bool = True
    mask_tuplet: bool = True
    mask_bass: bool = False

    def get_masked_token_ids(self, tokenizer) -> Set[int]:
        """预计算需要屏蔽的 token ID 集合。"""
        from chopinote_dataset.tokenizer import REMITokenizer
        prefix_map = {
            'mask_clef': REMITokenizer.CLEF,
            'mask_dynamic': REMITokenizer.DYNAMIC,
            'mask_hairpin': REMITokenizer.HAIRPIN,
            'mask_artic': REMITokenizer.ARTIC,
            'mask_ornament': REMITokenizer.ORNAMENT,
            'mask_pedal': REMITokenizer.PEDAL,
            'mask_slur': REMITokenizer.SLUR,
            'mask_octave': REMITokenizer.OCTAVE,
            'mask_arpeggio': REMITokenizer.ARPEGGIO,
            'mask_grace_note': REMITokenizer.GRACE_NOTE,
            'mask_repeat': REMITokenizer.REPEAT,
            'mask_jump': REMITokenizer.JUMP,
            'mask_tuplet': REMITokenizer.TUPLET_START,
            'mask_bass': REMITokenizer.BASS,
        }
        masked_ids: Set[int] = set()
        for attr, prefix in prefix_map.items():
            if getattr(self, attr):
                for token_str, token_id in tokenizer._token_to_id.items():
                    if token_str.startswith(prefix):
                        masked_ids.add(token_id)
        # mask_tuplet 控制 TupletStart 和 TupletEnd 两个 token
        if self.mask_tuplet:
            masked_ids.add(tokenizer.encode_token(REMITokenizer.TUPLET_END))
        return masked_ids


@dataclass
class PhaseConfig:
    """单个分层训练阶段的配置。"""
    name: str                                        # 阶段名，如 "pretrain", "finetune"
    total_steps: int                                 # 本阶段的 optimizer 步数
    data_split_file: str                             # 数据文件列表路径
    warmup_steps: int = 2000
    lr: float = 2e-4
    loss_mask: Optional[TokenLossMask] = None        # None = 不屏蔽，全量 loss
    save_steps: int = 1000
    eval_steps: int = 1000
    max_eval_batches: int = 50


@dataclass
class TrainingConfig:
    """训练配置（适配 RTX 5090 32GB / 1.24B 模型）。"""
    batch_size: int = 32
    grad_accum_steps: int = 1
    # 以下字段仅在单阶段模式 (phases=None) 下生效
    # 多阶段模式请通过 PhaseConfig 分别设置各阶段 lr / warmup / steps
    lr: float = 1.5e-4
    warmup_steps: int = 4000
    total_steps: int = 100000
    compile: bool = False
    use_fp8: bool = True                       # FP8 Linear 加速（BF16 warmup 后自动切换）
    fp8_warmup_steps: int = 500                # BF16 warmup 步数后切换 FP8（恢复训练时 global_step >= warmup 立即切换）
    gradient_checkpointing: bool = True  # False = 关闭 checkpointing 提速（耗更多 VRAM）
    aux_head_lr_mult: float = 0.5        # section_head / ssf_* LR 乘数
    attn_bias_lr_mult: float = 0.1       # sec_bias_* / voice_same* 标量参数 LR 乘数
    logging_steps: int = 10
    save_steps: int = 1000
    eval_steps: int = 1000
    max_eval_batches: int = 100  # 限制验证批次数，100 batch × 8 = 800 样本，~6min
    # ── Token 级 loss 加权 ──
    position_token_loss_weight: float = 2.0    # Position token 预测 loss 乘数（提权强调换位）
    frame_weight: float = 0.1                  # v0.3.2: 框架 token CE loss 降权 (从训练学到上下文，但不重点预测)
    repetition_penalty: float = 1.2            # 连续 ≥4 同类型 token 的 loss 乘数
    max_notes_per_position: int = 8            # 训练时同 Position 音符数 > 此值 → mask 该 bar
    # ── 训练稳定化 ──
    z_loss_weight: float = 1e-4                # Z-loss 权重（压制 logit 漂移），0=禁用
    ema_beta: float = 0.999                    # 权重 EMA 衰减率，0=禁用
    # ── v0.3.4: Sequence Packing ──
    use_sequence_packing: bool = False         # dense block masks are opt-in after memory validation
    # ── Dropout 阶梯衰减 ──
    dropout_schedule: dict = field(default_factory=lambda: {
        0: 0.15,      # 初始
        47000: 0.10,  # 当前恢复点
        80000: 0.08,  # Phase 1 中期
    })
    # ── DPO 自动微调（C 进化层） ──
    dpo_enabled: bool = False              # 是否启用自动 DPO
    dpo_interval_steps: int = 0            # 每多少训练步检查一次 reward_log，0=不触发
    dpo_min_new_entries: int = 20          # 至少新增多少条 reward 记录才触发
    dpo_epochs: int = 3                    # 每次 DPO 训练 epoch 数
    dpo_beta: float = 0.1                  # DPO beta
    dpo_lora_rank: int = 8                 # LoRA rank
    dpo_min_score_gap: float = 0.15        # 偏好对最小分差
    dpo_reward_dir: str = field(default_factory=lambda: os.environ.get(
        'CHOPINOTE_REWARD_DIR', '/root/autodl-tmp/chopinote/rewards'))
    # ── 自动评估生成（填充 reward_log，为 DPO 提供偏好数据） ──
    eval_enabled: bool = False               # 是否在 checkpoint 后自动跑评估生成
    eval_interval_steps: int = 5000          # 每多少步跑一次评估生成
    eval_seed_list: str = ""                 # 种子文件列表（一行一个 MusicXML 路径）
    eval_samples_per_seed: int = 2           # 每种子生成几个变体（不同温度）
    eval_max_bars: int = 48                  # 生成长度
    eval_temperatures: str = "0.9,1.1"       # 温度档位（逗号分隔）
    output_dir: str = field(default_factory=lambda: os.environ.get(
        'CHOPINOTE_OUTPUT_DIR', '/root/autodl-tmp/chopinote/checkpoints'))
    log_dir: str = field(default_factory=lambda: os.environ.get(
        'CHOPINOTE_LOG_DIR', './logs'))
    data_dir: str = field(default_factory=lambda: os.environ.get(
        'CHOPINOTE_DATA_DIR', 'data/processed'))
    # v0.4.2-fix34: LMDB 模式必须显式开启，否则 fig/cadence 侧信道恒为 0。
    #
    # `TokenDataset._load_fig_data` / `_load_cadence_data` 在非 LMDB 模式下
    # 直接 `return None` → `fig_ids` / `cadence_ids` 全 0，两个 embedding
    # 通道（12 类织体 / 6 类终止式）全程喂 0，模型学不到任何信息。
    # 而标注管线（annotate_sections_v2.py）**只写 LMDB**，不产生 sidecar 文件。
    use_lmdb: bool = field(default_factory=lambda: os.environ.get(
        'CHOPINOTE_USE_LMDB', '0') == '1')
    lmdb_path: Optional[str] = field(default_factory=lambda: os.environ.get(
        'CHOPINOTE_LMDB_PATH') or None)
    # v0.4.4-fix13: 训练启动时的条件数据源检查。
    # True（默认）= ModelConfig.use_figuration / use_cadence 开启但数据源
    # 不可用时**阻止训练**；False = 只 warning（消融实验用）。
    strict_condition_sources: bool = True
    phases: Optional[List[PhaseConfig]] = None  # None = 单阶段模式，向后兼容
    # ── 实验归档（experiments/tools/run.py 传入）──────────────
    # JSONL 机器可读指标（主来源）；TensorBoard 仍保留但不是唯一来源。
    metrics_jsonl_path: Optional[str] = None
    experiment_id: str = ''
    # step checkpoint 保留策略：-1 = 全部保留；N>=1 = 保留最新 N 个。
    # best.pt / final.pt 始终保留，不受此策略影响。
    checkpoint_keep_latest: int = 2

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.grad_accum_steps
