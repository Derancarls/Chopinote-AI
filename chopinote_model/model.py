"""Decoder-only Transformer (GPT 风格) 用于音乐生成，RoPE 位置编码 + 段落感知注意力。"""
import math
import contextlib
import weakref
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from .config import ModelConfig, NO_SECTION_ID, NO_SECTION_TYPE_ID
from .fp8_linear import FP8Linear

_NEG_INF = float('-inf')

# flash/efficient attention (SDPA 4D mask 只需这两个)


class RMSNorm(nn.Module):
    """Per-head RMSNorm（QK-Norm 用，沿 head_dim 标准化）。"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_heads, T, head_dim)
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms * self.weight).to(x.dtype)


_SDPA_BACKENDS = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
try:
    _SDPA_BACKENDS.insert(0, SDPBackend.CUDNN_ATTENTION)
except AttributeError:
    pass
# 4D mask + cuDNN 会回退到 math backend → OOM
_SDPA_BACKENDS_4D = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
# 推理时只用 Flash + Efficient（Blackwell 5120 CuDNN 特定长度无可用内核）
_SDPA_BACKENDS_INFER = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]


class CausalSelfAttention(nn.Module):
    """单层因果自注意力 + RoPE (支持 KV cache + 段落偏置)。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0

        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.d_model = config.d_model
        self.max_len = config.max_seq_len
        self.use_section = config.use_section_attention
        self.attn_logit_cap = config.attn_logit_cap
        self.rope_theta = config.rope_theta

        self.qkv = FP8Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = FP8Linear(config.d_model, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

        # ── QK-Norm（稳定注意力，防止 logit 爆炸）──
        if config.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

        # ── Per-head Q/K 缩放（头特异性注意力温度）──
        if config.use_head_scale:
            self.q_head_scale = nn.Parameter(torch.ones(config.n_heads))
            self.k_head_scale = nn.Parameter(torch.ones(config.n_heads))
        else:
            self.register_buffer('q_head_scale', torch.ones(config.n_heads), persistent=False)
            self.register_buffer('k_head_scale', torch.ones(config.n_heads), persistent=False)

        # RoPE cache
        self.register_buffer('_rope_cos', None, persistent=False)
        self.register_buffer('_rope_sin', None, persistent=False)

    def _ensure_rope_cache(self, device: torch.device, dtype: torch.dtype, min_len: int = 0):
        need_len = max(self.max_len, min_len) if not self.training else self.max_len
        if self._rope_cos is not None and self._rope_cos.device == device and self._rope_cos.dtype == dtype and self._rope_cos.size(0) >= need_len:
            return
        theta = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim)
        )
        pos = torch.arange(need_len, device=device).float()
        freqs = torch.outer(pos, theta)
        self._rope_cos = freqs.cos().to(dtype)
        self._rope_sin = freqs.sin().to(dtype)

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        T = x.shape[2]
        x_pairs = x.reshape(*x.shape[:-1], -1, 2)
        x_even, x_odd = x_pairs.unbind(-1)
        c = cos[:T].unsqueeze(0).unsqueeze(0)
        s = sin[:T].unsqueeze(0).unsqueeze(0)
        r_even = x_even * c - x_odd * s
        r_odd = x_even * s + x_odd * c
        return torch.stack([r_even, r_odd], dim=-1).flatten(-2)

    def _manual_attention(self, q: torch.Tensor, k: torch.Tensor,
                          v: torch.Tensor,
                          attn_mask: Optional[torch.Tensor],
                          use_causal: bool) -> torch.Tensor:
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        if self.attn_logit_cap > 0:
            attn = self.attn_logit_cap * torch.tanh(
                attn / self.attn_logit_cap)
        if attn_mask is not None:
            attn = attn + attn_mask
        if use_causal:
            T, T_kv = q.size(2), k.size(2)
            causal = torch.triu(
                torch.full((T, T_kv), _NEG_INF,
                           device=q.device, dtype=q.dtype),
                diagonal=T_kv - T + 1,
            )
            attn = attn + causal[None, None, :, :]
        attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
        return attn @ v

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                kv_cache: Optional[list] = None,
                sec_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # ── QK-Norm + Per-head scale ──────────────────────
        q = self.q_norm(q) * self.q_head_scale.to(dtype=q.dtype).view(1, -1, 1, 1)
        k = self.k_norm(k) * self.k_head_scale.to(dtype=k.dtype).view(1, -1, 1, 1)

        had_cached_kv = kv_cache is not None and kv_cache[0] is not None
        if had_cached_kv:
            stored_len = kv_cache[0].size(2)
            position_base = (
                kv_cache[2]
                if len(kv_cache) >= 3 and isinstance(kv_cache[2], int)
                else stored_len
            )
        else:
            stored_len = 0
            position_base = 0

        self._ensure_rope_cache(
            x.device, q.dtype, min_len=position_base + T)

        if had_cached_kv:
            k_new = self._apply_rope(
                k,
                self._rope_cos[position_base:position_base + T],
                self._rope_sin[position_base:position_base + T],
            )
            k = torch.cat([kv_cache[0], k_new], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
            if k.size(2) > self.max_len:
                k = k[:, :, -self.max_len:, :]
                v = v[:, :, -self.max_len:, :]
        else:
            k = self._apply_rope(k, self._rope_cos[:T], self._rope_sin[:T])

        T_kv = k.size(2)

        q = self._apply_rope(
            q,
            self._rope_cos[position_base:position_base + T],
            self._rope_sin[position_base:position_base + T],
        )

        if kv_cache is not None:
            kv_cache[:] = [k, v, position_base + T]

        # Every multi-token chunk needs causal masking, including chunks fed
        # after a KV-cache prefill. A cached single-token decode has no future
        # token inside the query chunk, so no causal mask is needed there.
        use_causal = T > 1
        # v0.3.4: 检测 packed 4D mask → 禁自动 causal
        is_packed = mask is not None and mask.dim() >= 3
        if is_packed:
            use_causal = False

        attn_mask = None
        if sec_bias is not None:
            bias = sec_bias.to(dtype=q.dtype)
            if bias.size(-1) > T_kv:
                bias = bias[..., -T_kv:]
            attn_mask = bias

        if is_packed:
            # v0.4.2-fix31: _build_packed_mask 现在返回 **bool**（True=保留），
            # 比 float32 省 4 倍内存。但加性掩码需要 float：0=allow、-inf=block。
            # 直接 .to(dtype) 会得到 1.0/0.0 —— 语义完全相反且不屏蔽任何东西，
            # 所以必须显式用 where 转换。
            if mask.dtype == torch.bool:
                # v0.4.2-fix34: 避免 float32 中间态。
                #
                # `torch.where(bool, 0.0, -inf)` 的两个分支都是 Python float
                # 标量，类型提升结果是**默认 float32**：先产生 float32 的
                # (B,1,T,T)（batch 32/4096 → 2.0 GiB），再 `.to(bf16)` 产生
                # 1.0 GiB。这发生在**每一层**的 checkpoint 重算里。
                #
                # 用 zeros + masked_fill_ 一步到位，直接落在目标 dtype。
                packed_mask = torch.zeros(
                    mask.shape, dtype=q.dtype, device=mask.device)
                packed_mask.masked_fill_(~mask, float('-inf'))
            else:
                packed_mask = mask.to(dtype=q.dtype)
            if packed_mask.size(-1) > T_kv:
                packed_mask = packed_mask[..., -T_kv:]
            attn_mask = (
                packed_mask if attn_mask is None
                else attn_mask + packed_mask
            )
        elif mask is not None:
            # v0.4.2-fix34: 每行各自的 padding 位置，不能只取第 0 行。
            #
            # 原实现 `m = mask[0] if mask.dim() == 2 else mask` 取 batch 第 0
            # 行，再 `view(1, 1, 1, -1)` 广播给所有样本 —— 样本 0 的 padding
            # 位置对**所有**样本都被屏蔽。若样本 0 最短，其他更长样本尾部的
            # key 全部不可见（它们的 label 仍在算 loss，但模型看不到上下文）。
            # 不会 NaN（因果掩码保证每行非空），所以是**静默的上下文丢失**。
            m = mask if mask.dim() == 2 else mask
            pad = torch.where(m.bool(), 0.0, _NEG_INF).to(dtype=q.dtype)
            if pad.size(-1) < T_kv:
                pad = F.pad(pad, (T_kv - pad.size(-1), 0), value=0.0)
            elif pad.size(-1) > T_kv:
                pad = pad[..., -T_kv:]
            # (B, T) → (B, 1, 1, T)
            pad_4d = pad.view(pad.size(0), 1, 1, -1)
            attn_mask = pad_4d if attn_mask is None else attn_mask + pad_4d

        explicit_causal = use_causal
        if use_causal:
            causal = torch.triu(
                torch.full((T, T_kv), _NEG_INF,
                           device=x.device, dtype=q.dtype),
                diagonal=T_kv - T + 1,
            )[None, None, :, :]
            attn_mask = causal if attn_mask is None else attn_mask + causal
            explicit_causal = False

        if self.attn_logit_cap > 0:
            if is_packed:
                raise RuntimeError(
                    'Packed attention with attn_logit_cap requires a fused '
                    'block-sparse/varlen soft-cap kernel; the current manual '
                    'soft-cap path materializes a dense B×heads×T×T tensor.'
                )
            y = self._manual_attention(q, k, v, attn_mask, False)
        else:
            sdpa_backends = (
                _SDPA_BACKENDS_4D if attn_mask is not None
                else (_SDPA_BACKENDS_INFER if not self.training else _SDPA_BACKENDS)
            )
            try:
                if q.device.type == 'cuda':
                    attention_ctx = sdpa_kernel(sdpa_backends)
                else:
                    attention_ctx = contextlib.nullcontext()
                with attention_ctx:
                    y = F.scaled_dot_product_attention(
                        q, k, v, attn_mask=attn_mask,
                        dropout_p=self.dropout.p if self.training else 0.0,
                        is_causal=explicit_causal,
                    )
            except RuntimeError as exc:
                # v0.4.2-fix34: OOM 不能回退到更耗显存的路径。
                #
                # `torch.cuda.OutOfMemoryError` 是 RuntimeError 子类。当 SDPA
                # 因显存不足失败时，回退到 `_manual_attention`，那里
                # `attn = (q @ k.T) * scale` 会物化 B×H×T×T（batch 32 / 32
                # heads / 4096 → 17.2G 元素 × bf16 = 34 GiB），softmax 还用
                # float32 —— **OOM 处理逻辑本身把 OOM 放大成硬崩溃**，
                # 且报错信息误导排查方向。
                if type(exc).__name__ == 'OutOfMemoryError' or 'out of memory' in str(exc).lower():
                    raise
                if is_packed:
                    raise RuntimeError(
                        'Packed SDPA failed; refusing the dense manual-attention '
                        'fallback because its B×heads×T×T score tensor can OOM. '
                        'Disable sequence packing or install a compatible '
                        'block-sparse/varlen attention backend.'
                    ) from exc
                y = self._manual_attention(
                    q, k, v, attn_mask, explicit_causal)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(y)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block: Attn → FFN 各带残差。(支持段落偏置)

    显存优化: sec_bias (B,1,T,T)=256MiB 改为传入原始数据 (B,T) 级张量
    (~1MiB), 在 _forward 内从头计算 bias. checkpoint 只存 1MiB 而非 256MiB
    → 24 层省 6 GiB. bias 计算量仅为模型的 0.14%, 可忽略.
    """

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(
            FP8Linear(config.d_model, config.d_ff),
            nn.GELU(),
            FP8Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )
        self.use_checkpointing = config.gradient_checkpointing

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                kv_cache: Optional[list] = None,
                sec_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        # sec_bias: inference 时是 (B,1,T,T) tensor, 训练时是 tuple of small tensors
        # 训练时 checkpoint 只存 ~1 MiB 的原始数据而非 256 MiB 的成品 bias
        need_ckpt = self.use_checkpointing and kv_cache is None and self.training
        if need_ckpt:
            x = torch.utils.checkpoint.checkpoint(
                self._forward, x, mask, None, sec_bias, use_reentrant=True)
        else:
            x = self._forward(x, mask, kv_cache, sec_bias)
        return x

    def _forward(self, x: torch.Tensor, mask: Optional[torch.Tensor],
                 kv_cache: Optional[list] = None,
                 sec_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        # ── 训练路径: 从 raw 数据重建 bias ──────────────
        if isinstance(sec_bias, tuple):
            m = self._model_ref()
            if len(sec_bias) == 7:
                (sec_ids, sec_types, bar_pos, voice_ids,
                 position_ids, measure_ids, qslice) = sec_bias
            elif len(sec_bias) == 6:
                (sec_ids, sec_types, bar_pos, voice_ids,
                 position_ids, qslice) = sec_bias
                measure_ids = None
            else:
                sec_ids, sec_types, bar_pos, qslice = sec_bias
                voice_ids = position_ids = measure_ids = None
            sec_bias = m._compute_sec_bias(
                sec_ids, sec_types, bar_pos, qslice)
            voice_bias = m._compute_voice_bias(
                voice_ids, position_ids, measure_ids, qslice)
            if sec_bias is None:
                sec_bias = voice_bias
            elif voice_bias is not None:
                sec_bias = sec_bias + voice_bias
        x = x + self.attn(self.ln1(x), mask, kv_cache, sec_bias)
        x = x + self.ffn(self.ln2(x))
        return x


class SectionPredictionHead(nn.Module):
    """段落属性预测头（双任务训练的辅助任务）。不预测段落长度（causal 架构下无法看到未来）。

    ``key_head`` 预测**离散调性**（``config.n_key_classes`` 类：0=未知 + 12 主音），
    监督目标是 dataset 的 ``sec_keys_target``，用 CE 分类。

    历史上它输出 ``ssf_dim``（36）维并对 ``ssf_fields`` 做 MSE 回归 —— 那是
    ``ssf_reconstruction_head`` 的职责：两个 Head 的 target 完全相同、在同一个
    hidden state 上重复优化同一目标，而真正为 key 准备的 ``sec_keys_target``
    从未被使用。改为分类后两者职责正交：
      - ``key_head``               → 调性/调式环境（离散，TonicField Prediction）
      - ``ssf_reconstruction_head`` → 局部/拍级和声状态（连续，Local/Beat Harmony）
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.d_model = config.d_model
        # 调性分类（0=未知 + 12 主音），CE 监督，target = sec_keys_target
        self.key_head = nn.Linear(config.d_model, config.n_key_classes)
        # 段落类型预测
        self.type_head = nn.Linear(config.d_model, config.n_section_types + 1)

    def forward(self, x: torch.Tensor) -> dict:
        return {
            'key': self.key_head(x),
            'type': self.type_head(x),
        }


class MusicTransformer(nn.Module):
    """Decoder-only Transformer 用于音乐 token 序列生成，RoPE + 段落感知注意力。"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.measure_embedding = nn.Embedding(config.max_measures + 1, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

        # ── 段落感知组件 ──────────────────────────────────────
        if config.use_section_attention:
            self.section_embedding = nn.Embedding(config.max_sections + 1, config.d_model)
            self.section_type_embedding = nn.Embedding(config.n_section_types, config.d_model)
            self.sec_bias_alpha = nn.Parameter(torch.tensor(config.sec_bias_alpha_init))
            self.sec_bias_beta = nn.Parameter(torch.tensor(config.sec_bias_beta_init))
            self.sec_bias_gamma = nn.Parameter(torch.tensor(config.sec_bias_gamma_init))
            self.sec_bias_delta = nn.Parameter(torch.tensor(config.sec_bias_delta_init))
            self.register_buffer('sec_bias_decay_len', torch.tensor(config.sec_bias_decay_len, dtype=torch.float))
            self.section_head = SectionPredictionHead(config)

        # ── SSF (Sliding Scale Field) 调性编码 ────────────────
        if config.use_ssf:
            self.ssf_proj = nn.Linear(config.ssf_dim, config.d_model, bias=False)
            self.ssf_reconstruction_head = nn.Linear(config.d_model, config.ssf_dim)

        # ── 和声色彩空间（预留，v0.4.2）─────────────────────────
        # 只在 dim>0 时创建，默认 0 → 无参数、不影响旧 checkpoint。
        # 数据生产端尚未实现；未来由 dataset 提供 per-token 浮点向量。
        if config.use_harmony_color and config.harmony_color_dim > 0:
            self.harmony_color_proj = nn.Linear(
                config.harmony_color_dim, config.d_model, bias=False)

        # ── 声部感知 (voice identity + bias) ──────────────────
        if config.use_voice_identity:
            self.voice_embedding = nn.Embedding(config.n_voice_ids, config.d_model)
            nn.init.zeros_(self.voice_embedding.weight)
        if config.use_voice_bias:
            self.voice_same_bonus = nn.Parameter(torch.tensor(config.voice_same_init))
            self.voice_samepos_bonus = nn.Parameter(torch.tensor(config.voice_samepos_init))

        if config.use_voice_count:
            self.voice_count_embedding = nn.Embedding(config.n_voices + 1, config.d_model)

        # ── 织体感知 ──────────────────────────────────────────
        if config.use_figuration:
            self.fig_embedding = nn.Embedding(config.n_fig_types, config.d_model)
            nn.init.zeros_(self.fig_embedding.weight)

        # ── 终止式感知 ────────────────────────────────────────
        if config.use_cadence:
            self.cadence_embedding = nn.Embedding(config.n_cadence_types, config.d_model)
            nn.init.zeros_(self.cadence_embedding.weight)

        # ── 节内位置感知 ────────────────────────────────────
        if config.use_measure_in_section:
            self.measure_in_section_embedding = nn.Embedding(
                config.max_measures_in_section + 1, config.d_model)

        # ── 时值饱和度（DurSat） ──────────────────────────
        if config.use_dur_sat:
            self.dur_sat_embedding = nn.Embedding(config.dur_sat_buckets, config.d_model)
            nn.init.zeros_(self.dur_sat_embedding.weight)

        # ── 功能化和声语法（三粒度并行） ──────────
        if config.use_func_section:
            self.func_sec_embedding = nn.Embedding(config.n_func_types, config.d_model)
            nn.init.zeros_(self.func_sec_embedding.weight)
        if config.use_func_bar:
            self.func_bar_embedding = nn.Embedding(config.n_func_types, config.d_model)
            nn.init.zeros_(self.func_bar_embedding.weight)
        if config.use_func_beat:
            self.func_beat_embedding = nn.Embedding(config.n_func_types, config.d_model)
            nn.init.zeros_(self.func_beat_embedding.weight)

        self.blocks = nn.ModuleList([
            TransformerBlock(config, i) for i in range(config.n_layers)
        ])
        for block in self.blocks:
            block._model_ref = weakref.ref(self)  # 用于 bias 重建 (省显存)
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # ── v0.3.4: MTP (Multi-Token Prediction) heads ──
        self.num_mtp_heads = config.num_mtp_heads
        if self.num_mtp_heads > 0:
            self.mtp_heads = nn.ModuleList([
                nn.Linear(config.d_model, config.vocab_size, bias=False)
                for _ in range(self.num_mtp_heads)
            ])
        else:
            self.mtp_heads = nn.ModuleList()

        # ── v0.3.4: Cadence contrastive projection head ──
        if config.use_cadence_contrastive:
            self.cadence_proj = nn.Sequential(
                nn.Linear(config.d_model, config.cadence_proj_dim),
                nn.LayerNorm(config.cadence_proj_dim),
                nn.GELU(),
                nn.Linear(config.cadence_proj_dim, config.cadence_proj_dim),
            )
        else:
            self.cadence_proj = None

        self.token_embedding.weight = self.lm_head.weight
        self._init_weights()
        self._init_token_maps()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1:
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif 'bias' in name and not name.startswith('sec_bias') \
                 and not name.startswith('voice_same'):
                nn.init.zeros_(p)
        # section_embedding 的 NO_SECTION_ID 为零向量
        if self.config.use_section_attention:
            with torch.no_grad():
                self.section_embedding.weight[NO_SECTION_ID].zero_()
        # v0.3.0: voice/fig/cadence embeddings 零初始化
        if self.config.use_voice_identity:
            with torch.no_grad():
                self.voice_embedding.weight.zero_()
        if self.config.use_figuration:
            with torch.no_grad():
                self.fig_embedding.weight.zero_()
        if self.config.use_cadence:
            with torch.no_grad():
                self.cadence_embedding.weight.zero_()
        if self.config.use_voice_count:
            with torch.no_grad():
                self.voice_count_embedding.weight.zero_()
        if self.config.use_measure_in_section:
            with torch.no_grad():
                self.measure_in_section_embedding.weight.zero_()
        if self.config.use_dur_sat:
            with torch.no_grad():
                self.dur_sat_embedding.weight.zero_()
        if self.config.use_func_section:
            with torch.no_grad():
                self.func_sec_embedding.weight.zero_()
        if self.config.use_func_bar:
            with torch.no_grad():
                self.func_bar_embedding.weight.zero_()
        if self.config.use_func_beat:
            with torch.no_grad():
                self.func_beat_embedding.weight.zero_()

    def _compute_sec_bias(self, section_ids: torch.Tensor,
                          section_types: torch.Tensor,
                          bar_positions: torch.Tensor,
                          query_slice: int = 0) -> Optional[torch.Tensor]:
        """计算段落感知注意力偏置。

        当 query_slice > 0 时（KV cache 模式），使用全部 section_ids 计算
        (B, 1, T_full, T_kv) 偏置矩阵，然后只返回最后 query_slice 个 query 行。

        sec_bias[i][j] =
          α × same_instance(i,j)
          + β × same_type_diff_instance(i,j) × exp(-|bar_i - bar_j| / decay_len)
          - γ × diff_type(i,j)
          + δ × boundary_region(i,j) × exp(-|bar_i - bar_j| / decay_len)
        """
        if not self.config.use_section_attention:
            return None
        if section_ids is None:
            return None
        if not section_ids.ne(NO_SECTION_ID).any():
            return None

        B, T_full = section_ids.shape
        device = section_ids.device
        dtype = torch.bfloat16
        q_len = (
            min(query_slice, T_full)
            if query_slice > 0 else T_full
        )
        query_sid = section_ids[:, -q_len:]
        query_st = section_types[:, -q_len:]
        query_bar = bar_positions[:, -q_len:]

        same_inst = (
            query_sid.unsqueeze(-1) == section_ids.unsqueeze(1)
        ).to(dtype)
        same_type = (
            query_st.unsqueeze(-1) == section_types.unsqueeze(1)
        ).to(dtype)
        # v0.4.2-fix34: 显存优化 —— 先转 dtype 再做差，避免 int64 中间态。
        #
        # `measure_ids` 是 int64。直接相减会产生 int64 的 (B,T,T)，`.abs()`
        # 再产生一份，两者同时存活：默认 B=32/T=4096 时是 4 GiB × 2 = 8 GiB，
        # 仅这一行表达式就足以让 32GB 卡 OOM。
        #
        # 先 `.to(dtype)`（bf16）再做差，峰值降到 1 GiB（8 倍）。
        bar_dist = (
            query_bar.to(dtype).unsqueeze(-1)
            - bar_positions.to(dtype).unsqueeze(1)
        ).abs_()
        boundary_mask = self._compute_boundary_mask_pairs(
            query_sid, section_ids, query_bar, bar_positions, dtype)

        # clamp 标量偏置参数，防止训练过程中梯度爆炸
        _a = self.sec_bias_alpha.clamp(0.0, self.config.sec_bias_param_max)
        _b = self.sec_bias_beta.clamp(0.0, self.config.sec_bias_param_max)
        _g = self.sec_bias_gamma.clamp(0.0, self.config.sec_bias_param_max)
        _d = self.sec_bias_delta.clamp(0.0, self.config.sec_bias_param_max)

        same_inst_bool = same_inst.bool()
        same_type_bool = same_type.bool()
        cross_instance_same_type = (~same_inst_bool) & same_type_bool
        cross_type = ~same_type_bool
        decay = torch.exp(-bar_dist / self.sec_bias_decay_len)

        sec_bias = _a * same_inst
        sec_bias -= _g * cross_type.to(dtype)
        sec_bias += decay * (
            _b * cross_instance_same_type.to(dtype)
            + _d * boundary_mask.to(dtype)
        )
        return sec_bias.unsqueeze(1)

    def _compute_voice_bias(self, voice_ids: Optional[torch.Tensor],
                            position_ids: Optional[torch.Tensor],
                            measure_ids: Optional[torch.Tensor] = None,
                            query_slice: int = 0) -> Optional[torch.Tensor]:
        """Same-voice history and same-position cross-voice attention bias."""
        if not self.config.use_voice_bias:
            return None
        if voice_ids is None or position_ids is None:
            return None
        if voice_ids.ndim == 1:
            voice_ids = voice_ids.unsqueeze(0)
        if position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0)

        B, T_full = voice_ids.shape
        q_len = (
            min(query_slice, T_full)
            if query_slice > 0 else T_full
        )
        query_voices = voice_ids[:, -q_len:]
        query_positions = position_ids[:, -q_len:]
        voiced_query = query_voices > 0
        voiced_key = voice_ids > 0
        same_voice = (
            (query_voices.unsqueeze(-1) == voice_ids.unsqueeze(1))
            & voiced_query.unsqueeze(-1)
            & voiced_key.unsqueeze(1)
        )
        # v0.4.2-fix34: 不再先分配再覆盖。
        #
        # 原实现无条件 `torch.ones(B, q_len, T_full, bool)`（B=32/T=4096 时
        # 约 0.5 GiB），紧接着在 `measure_ids is not None` 时整块覆盖 ——
        # 纯浪费。measure_ids 为 None 时才需要全 True，用广播代替物化。
        if measure_ids is not None:
            same_measure = (
                measure_ids[:, -q_len:].unsqueeze(-1)
                == measure_ids.unsqueeze(1)
            )
        else:
            same_measure = None
        same_pos_cross_voice = (
            (query_positions.unsqueeze(-1) == position_ids.unsqueeze(1))
            & voiced_query.unsqueeze(-1)
            & voiced_key.unsqueeze(1)
            & (query_voices.unsqueeze(-1) != voice_ids.unsqueeze(1))
        )
        if same_measure is not None:
            same_pos_cross_voice = same_pos_cross_voice & same_measure
        same_voice_f = same_voice.to(torch.bfloat16)
        same_pos_f = same_pos_cross_voice.to(torch.bfloat16)

        same_weight = self.voice_same_bonus.clamp(
            0.0, self.config.sec_bias_param_max)
        samepos_weight = self.voice_samepos_bonus.clamp(
            0.0, self.config.sec_bias_param_max)
        bias = (
            same_weight * same_voice_f
            + samepos_weight * same_pos_f
        ).unsqueeze(1)
        return bias

    def _compute_boundary_mask(self, section_ids: torch.Tensor,
                                bar_positions: torch.Tensor) -> torch.Tensor:
        """计算边界桥接区域 mask：(B, T, T)，边界前后 4 小节的 token 间为 1。"""
        return self._compute_boundary_mask_pairs(
            section_ids, section_ids, bar_positions, bar_positions)

    def _compute_boundary_mask_pairs(
        self,
        query_section_ids: torch.Tensor,
        key_section_ids: torch.Tensor,
        query_bar_positions: torch.Tensor,
        key_bar_positions: torch.Tensor,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        different_section = (
            query_section_ids.unsqueeze(-1)
            != key_section_ids.unsqueeze(1)
        )
        # v0.4.2-fix34: 同样避免 float32 中间态。
        #
        # 原实现 `.float()` 产生 float32 (B,T,T) = 2 GiB，`.abs()` 再 2 GiB，
        # 最后 `.float()` 返回值又 2 GiB —— 与 sec_bias 的 bar_dist 同时存活
        # 时峰值约 5.5 GiB。改用就地方差 + 返回 bool（调用方自行转 dtype）。
        _dt = dtype if dtype is not None else query_bar_positions.dtype
        bar_diff = (
            query_bar_positions.to(_dt).unsqueeze(-1)
            - key_bar_positions.to(_dt).unsqueeze(1)
        ).abs_()
        return different_section & (bar_diff <= 4.0)

    # ── v0.3.2: VoiceFig / Cadence ID builders ──────────────
    # _build_voice_ids (dead copy) removed in v0.3.2 audit — live version below

    def _build_voicefig_ids(self, input_ids):
        """v0.3.2 gen5: 追踪 per-voice fig type, 前向填充到当前声部的所有 token。

        必须与 dataset._compute_fig_ids 语义一致: 训练时 fig_ids 会前向填充到
        Voice token 之后的每个 Note/Velocity/Duration 位置, 若推理只在 Voice
        token 处填值, 模型在内容 token 上收到的条件就与训练不同。

        遇到 <FigV V X> 更新 voice_fig[V], 遇到 <Voice V> 切换当前声部并取
        voice_fig[V], 其余 token 继承当前声部的 fig type; <Bar> 重置。
        """
        B, T = input_ids.shape
        fig_ids = torch.zeros(B, T, dtype=torch.long, device=input_ids.device)
        n_slots = len(self.voice_tids)
        for b in range(B):
            vf = [0] * n_slots  # current fig type per voice
            current = 0         # fig type of the voice currently in effect
            for t in range(T):
                tid = input_ids[b, t].item()
                if tid == self.config.bar_token_id:
                    # Figuration is a per-bar annotation; an omitted FigV
                    # token means "none" for the new bar.
                    vf = [0] * n_slots
                    current = 0
                # Check for per-voice fig tokens
                for vi in range(n_slots):
                    for fi, ftid in enumerate(self.figv_tids_by_voice[vi]):
                        if ftid > 0 and tid == ftid:
                            vf[vi] = fi  # fi=0 is 'none', 1=block, etc.
                            break
                # Voice token switches the active voice
                for vi in range(n_slots):
                    if tid == self.voice_tids[vi]:
                        current = vf[vi]
                        break
                fig_ids[b, t] = current
        return fig_ids

    # _build_cadence_ids (dead copy) removed in v0.3.2 audit — live version below

    def _init_token_maps(self):
        """缓存 Voice/Fig/Cadence/Position/Duration token ID 集合, 按前缀扫描 vocab。"""
        # 用临时的 tokenizer 实例来获取 token ID
        from chopinote_dataset.tokenizer import REMITokenizer
        tk = REMITokenizer()
        self.bos_token_id = tk.bos_token_id
        self.pad_token_id = tk.pad_token_id
        if (self.config.use_voice_identity or self.config.use_voice_bias
                or self.config.use_dur_sat or self.config.use_figuration):
            n_slots = len(tk.VOICE_NAMES)
            self.voice_tids: list[int] = [-1] * n_slots
            for v in range(n_slots):
                self.voice_tids[v] = tk.encode_token(f'<Voice {v}>')
        if self.config.use_figuration:
            # v0.3.2 gen5: per-voice fig tokens (<FigV0 block>, etc.)
            # figv_tids_by_voice[v][fi] = token_id for voice v, fig type fi (0=none)
            n_slots = len(tk.VOICE_NAMES)
            self.figv_tids_by_voice: list[list[int]] = []
            for v in range(n_slots):
                voice_tids = []
                for fi, fname in enumerate(tk.FIGURATION_NAMES):
                    if fname == 'none':
                        voice_tids.append(-1)  # no token for none (implicit)
                    else:
                        voice_tids.append(tk.encode_token(f'<FigV{v} {fname}>'))
                self.figv_tids_by_voice.append(voice_tids)
        if self.config.use_cadence:
            self.cadence_tids: list[int] = []
            for cname in range(len(tk.CADENCE_NAMES)):
                self.cadence_tids.append(tk.encode_token(f'<Cad {tk.CADENCE_NAMES[cname]}>'))
        # DurSat: Position token ID 集合 + Duration token ID→value 映射
        # v0.4.2: grid_size 32; store the max position for the voice-bias clamp.
        self.max_grid_position = tk.grid_size - 1
        if self.config.use_dur_sat or self.config.use_voice_bias:
            self.position_tids: set[int] = set()
            self.position_tid_to_value: dict[int, int] = {}
            for i in range(tk.grid_size):
                pos_tid = tk.encode_token(f'<Position {i}>')
                self.position_tids.add(pos_tid)
                self.position_tid_to_value[pos_tid] = i
        if self.config.use_dur_sat:
            self.dur_tid_to_value: dict[int, int] = {}
            for d in range(1, tk.grid_size + 1):
                self.dur_tid_to_value[tk.encode_token(f'<Duration {d}>')] = d

    # ── v0.3.0: Voice / Fig / Cadence per-token ID builders ──

    def _build_voice_ids(self, input_ids,
                         seq_ids: Optional[torch.Tensor] = None):
        """扫描 token 序列, 返回每个位置的 voice_id (0=structural, 1..N=Voice 0..N-1)。"""
        B, T = input_ids.shape
        voice_ids = torch.zeros(B, T, dtype=torch.long, device=input_ids.device)
        for b in range(B):
            current = 0
            prev_seq = None
            for t in range(T):
                tid = input_ids[b, t].item()
                seq_id = seq_ids[b, t].item() if seq_ids is not None else None
                if seq_ids is not None and prev_seq is not None and seq_id != prev_seq:
                    current = 0
                prev_seq = seq_id
                if tid in (self.bos_token_id, self.pad_token_id,
                           self.config.bar_token_id):
                    current = 0
                    voice_ids[b, t] = 0
                    continue
                for v, vtid in enumerate(self.voice_tids):
                    if tid == vtid:
                        current = v + 1
                        break
                voice_ids[b, t] = current
        return voice_ids

    def _build_position_ids(self, input_ids,
                            seq_ids: Optional[torch.Tensor] = None):
        """Return the current grid position (0..grid_size-1) at every token."""
        B, T = input_ids.shape
        position_ids = torch.zeros(
            B, T, dtype=torch.long, device=input_ids.device)
        mapping = getattr(self, 'position_tid_to_value', {})
        for b in range(B):
            current = 0
            prev_seq = None
            for t in range(T):
                tid = input_ids[b, t].item()
                seq_id = seq_ids[b, t].item() if seq_ids is not None else None
                if seq_ids is not None and prev_seq is not None and seq_id != prev_seq:
                    current = 0
                prev_seq = seq_id
                if tid in (self.bos_token_id, self.pad_token_id,
                           self.config.bar_token_id):
                    current = 0
                    position_ids[b, t] = 0
                    continue
                current = mapping.get(tid, current)
                position_ids[b, t] = current
        return position_ids

    # _build_fig_ids removed in v0.3.2-gen5 — replaced by _build_voicefig_ids above

    def _build_cadence_ids(self, input_ids):
        """扫描 token 序列, 返回每个位置的 cadence_type_id (0=none, 1-5=PAC/IAC/HC/DC/PC)。

        必须与 dataset._compute_cadence_ids 语义一致: 训练侧从标注填满整个 bar
        (含 BAR token 自身), 因此这里在遇到 BAR 时向前查看本小节内的 <Cad X>,
        而不是先填 0 再等 token 出现。
        """
        B, T = input_ids.shape
        cad_ids = torch.zeros(B, T, dtype=torch.long, device=input_ids.device)
        cadence_tid_to_id = {
            ctid: ci for ci, ctid in enumerate(self.cadence_tids) if ctid > 0
        }
        for b in range(B):
            row = input_ids[b]
            current = 0
            for t in range(T):
                tid = row[t].item()
                if tid == self.config.bar_token_id:
                    # The framework emits <Cad X> after <Bar>, so look ahead
                    # within this bar to find the cadence that applies to it.
                    current = 0
                    for t2 in range(t + 1, T):
                        nxt = row[t2].item()
                        if nxt == self.config.bar_token_id:
                            break
                        ci = cadence_tid_to_id.get(nxt)
                        if ci is not None:
                            current = ci
                            break
                else:
                    ci = cadence_tid_to_id.get(tid)
                    if ci is not None:
                        current = ci
                cad_ids[b, t] = current
        return cad_ids

    def _build_dur_sat_ids(self, input_ids,
                           seq_ids: Optional[torch.Tensor] = None):
        """扫描 token 序列, 返回 Position/Voice 位置的 DurSat bucket。

        Position 位于 Voice 之前，因此 Position 槽必须向前查看本位置
        第一个 Voice，不能沿用上一位置/上一声部的累计时值。Voice token
        同时记录该声部自己的 bucket，保证多声部同 Position 不混淆。
        """
        B, T = input_ids.shape
        dur_sat_ids = torch.zeros(B, T, dtype=torch.long, device=input_ids.device)
        # Bucket ceiling follows grid_size (v0.4.2: 16 → 32).
        max_bucket = self.config.dur_sat_buckets - 1
        n_slots = len(self.voice_tids)
        for b in range(B):
            cum_dur = [0] * n_slots
            current_voice = 0
            prev_seq = None
            ids = input_ids[b].tolist()
            for t in range(T):
                tid = ids[t]
                seq_id = seq_ids[b, t].item() if seq_ids is not None else None
                if (seq_ids is not None and prev_seq is not None
                        and seq_id != prev_seq):
                    cum_dur = [0] * n_slots
                    current_voice = 0
                prev_seq = seq_id

                if tid in (self.bos_token_id, self.pad_token_id):
                    cum_dur = [0] * n_slots
                    current_voice = 0
                elif tid == self.config.bar_token_id:
                    cum_dur = [0] * n_slots
                    current_voice = 0
                elif tid in self.position_tids:
                    # Look ahead to the first Voice in this Position slot.
                    position_voice = current_voice
                    for lookahead in range(t + 1, T):
                        next_tid = ids[lookahead]
                        if seq_ids is not None:
                            next_seq = seq_ids[b, lookahead].item()
                            if next_seq != seq_id:
                                break
                        if (next_tid == self.config.bar_token_id
                                or next_tid in self.position_tids
                                or next_tid in (self.bos_token_id,
                                                self.pad_token_id)):
                            break
                        found_voice = False
                        for v, voice_tid in enumerate(self.voice_tids):
                            if next_tid == voice_tid:
                                position_voice = v
                                found_voice = True
                                break
                        if found_voice:
                            break
                    dur_sat_ids[b, t] = min(cum_dur[position_voice], max_bucket)
                else:
                    for v, voice_tid in enumerate(self.voice_tids):
                        if tid == voice_tid:
                            current_voice = v
                            dur_sat_ids[b, t] = min(cum_dur[v], max_bucket)
                            break
                # Duration token: 累计时值
                dur_val = self.dur_tid_to_value.get(tid, 0)
                if dur_val > 0:
                    cum_dur[current_voice] += dur_val
        return dur_sat_ids

    def set_fp8_mode(self, enabled: bool):
        for module in self.modules():
            if isinstance(module, FP8Linear):
                module.use_fp8 = enabled

    def invalidate_fp8_caches(self):
        for module in self.modules():
            if isinstance(module, FP8Linear):
                module.invalidate_cache()

    def set_gradient_checkpointing(self, enabled: bool):
        for block in self.blocks:
            block.use_checkpointing = enabled

    def set_dropout(self, p: float):
        """动态设置所有 dropout 概率（用于阶梯衰减）。"""
        self.dropout.p = p
        for block in self.blocks:
            block.attn.dropout.p = p
            # FFN dropout 在 Sequential 末尾
            block.ffn[-1].p = p

    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                kv_caches: Optional[list] = None,
                measure_ids: Optional[torch.Tensor] = None,
                section_ids: Optional[torch.Tensor] = None,
                section_types: Optional[torch.Tensor] = None,
                ssf_fields: Optional[torch.Tensor] = None,
                harmony_color: Optional[torch.Tensor] = None,
                voice_count_ids: Optional[torch.Tensor] = None,
                measure_in_section_ids: Optional[torch.Tensor] = None,
                dur_sat_ids: Optional[torch.Tensor] = None,
                fig_ids: Optional[torch.Tensor] = None,
                cadence_ids: Optional[torch.Tensor] = None,
                func_sec_ids: Optional[torch.Tensor] = None,
                func_bar_ids: Optional[torch.Tensor] = None,
                func_beat_ids: Optional[torch.Tensor] = None,
                voice_ids: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None,
                seq_ids: Optional[torch.Tensor] = None,
                return_aux: bool = False,
                return_sec_head: bool = False) -> torch.Tensor | tuple:
        B, T = input_ids.shape
        assert T <= self.config.max_seq_len, \
            f'序列长度 {T} 超过 max_seq_len {self.config.max_seq_len}'

        # ── Token + Measure embedding ────────────────────────────
        x = self.token_embedding(input_ids)
        if measure_ids is None:
            bar_mask = (input_ids == self.config.bar_token_id).int()
            bar_cumsum = torch.cumsum(bar_mask, dim=1)
            if seq_ids is not None:
                if seq_ids.ndim == 1:
                    seq_ids = seq_ids.unsqueeze(0)
                seq_ids = seq_ids[:, -T:]
                starts = torch.ones_like(seq_ids, dtype=torch.bool)
                starts[:, 1:] = seq_ids[:, 1:] != seq_ids[:, :-1]
                segment_base = torch.where(
                    starts, bar_cumsum - bar_mask, torch.zeros_like(bar_cumsum)
                )
                segment_base = torch.cummax(segment_base, dim=1).values
                measure_ids = bar_cumsum - segment_base - 1
            else:
                measure_ids = bar_cumsum - 1
            # Zero-based: the first Bar token in each independent sequence is 0.
            measure_ids = measure_ids.clamp(0, self.config.max_measures)
        elif measure_ids.ndim == 1:
            measure_ids = measure_ids.unsqueeze(0)
        # 安全截断超出 max_measures 的值
        measure_ids = measure_ids.clamp(0, self.config.max_measures)
        measure_ids_full = measure_ids  # 保存完整历史，用于 sec_bias 计算
        if measure_ids.size(1) > T:
            measure_ids = measure_ids[:, -T:]
        x = x + self.measure_embedding(measure_ids)

        # ── Measure-in-section embedding ────────────────────
        if self.config.use_measure_in_section and measure_in_section_ids is not None:
            if measure_in_section_ids.ndim == 1:
                measure_in_section_ids = measure_in_section_ids.unsqueeze(0)
            ms_clamped = measure_in_section_ids[:, -T:].clamp(0, self.config.max_measures_in_section)
            x = x + self.measure_in_section_embedding(ms_clamped)

        # ── Section embedding ────────────────────────────────────
        sec_bias = None
        use_sec = (self.config.use_section_attention and section_ids is not None
                   and section_ids.ne(NO_SECTION_ID).any())
        if use_sec:
            if section_ids.ndim == 1:
                section_ids = section_ids.unsqueeze(0)
            if section_types.ndim == 1:
                section_types = section_types.unsqueeze(0)

            section_ids_full = section_ids
            section_types_full = section_types

            sec_ids_emb = section_ids[:, -T:]
            sec_types_emb = section_types[:, -T:]
            x = x + self.section_embedding(sec_ids_emb)
            x = x + self.section_type_embedding(sec_types_emb)

            in_kv_decode = kv_caches is not None and len(kv_caches) > 0 and kv_caches[0] is not None and kv_caches[0][0] is not None
            if in_kv_decode:
                sec_bias = self._compute_sec_bias(
                    section_ids_full, section_types_full, measure_ids_full, query_slice=T)
            else:
                sec_bias = self._compute_sec_bias(
                    section_ids_full[:, -T:], section_types_full[:, -T:],
                    measure_ids_full[:, -T:], query_slice=0)

        # ── Voice count embedding ────────────────────────────────
        if self.config.use_voice_count and voice_count_ids is not None:
            if voice_count_ids.ndim == 1:
                voice_count_ids = voice_count_ids.unsqueeze(0)
            voice_ids_clamped = voice_count_ids[:, -T:].clamp(0, self.config.n_voices)
            x = x + self.voice_count_embedding(voice_ids_clamped)

        # ── SSF conditioning ────────────────────────────────────
        if self.config.use_ssf and ssf_fields is not None:
            if ssf_fields.ndim == 2:
                ssf_fields = ssf_fields.unsqueeze(0)
            ssf_emb = self.ssf_proj(ssf_fields[:, -T:].to(x.dtype))
            x = x + ssf_emb

        # ── Harmony color space conditioning (reserved) ─────────
        if (self.config.use_harmony_color
                and self.config.harmony_color_dim > 0
                and harmony_color is not None
                and hasattr(self, 'harmony_color_proj')):
            if harmony_color.ndim == 2:
                harmony_color = harmony_color.unsqueeze(0)
            x = x + self.harmony_color_proj(
                harmony_color[:, -T:].to(x.dtype))

        # ── Voice identity embedding + voice attention bias ─────
        voice_ids_full = None
        position_ids_full = None
        use_voice_attn = False
        if self.config.use_voice_identity or self.config.use_voice_bias:
            if voice_ids is None:
                voice_ids_full = self._build_voice_ids(input_ids, seq_ids)
            else:
                voice_ids_full = voice_ids.unsqueeze(0) if voice_ids.ndim == 1 else voice_ids
            voice_ids_full = voice_ids_full.clamp(0, self.config.n_voice_ids - 1)

            if position_ids is None:
                position_ids_full = self._build_position_ids(input_ids, seq_ids)
            else:
                position_ids_full = (
                    position_ids.unsqueeze(0)
                    if position_ids.ndim == 1 else position_ids
                )
            # v0.4.2: grid_size is 32 (fixed sixteenth positions); the old
            # clamp(0, 15) collapsed Position 16-31 onto 15 and broke the
            # same-position voice bias for 6/4, 4/2 and other long meters.
            position_ids_full = position_ids_full.clamp(
                0, self.max_grid_position)

            if self.config.use_voice_identity:
                x = x + self.voice_embedding(voice_ids_full[:, -T:])

            use_voice_attn = (
                self.config.use_voice_bias
                and voice_ids_full.ne(0).any()
                and position_ids_full.size(1) == voice_ids_full.size(1)
            )
            if use_voice_attn:
                in_kv_decode_now = (
                    kv_caches is not None and len(kv_caches) > 0
                    and kv_caches[0] is not None
                    and kv_caches[0][0] is not None
                )
                voice_bias = self._compute_voice_bias(
                    voice_ids_full,
                    position_ids_full,
                    measure_ids_full,
                    query_slice=T if in_kv_decode_now else 0,
                )
                if sec_bias is None:
                    sec_bias = voice_bias
                elif voice_bias is not None:
                    sec_bias = sec_bias + voice_bias

        # ── Figuration embedding (v0.3.4: side-channel from dataset) ──
        if self.config.use_figuration:
            if fig_ids is not None:
                if fig_ids.ndim == 1:
                    fig_ids = fig_ids.unsqueeze(0)
                fig_ids = fig_ids[:, -T:]
            else:
                # Fallback: scan token stream (推理时使用)
                fig_ids = self._build_voicefig_ids(input_ids[:, -T:])
            x = x + self.fig_embedding(fig_ids)

        # ── Cadence embedding (v0.3.4: side-channel from dataset) ─
        if self.config.use_cadence:
            if cadence_ids is not None:
                if cadence_ids.ndim == 1:
                    cadence_ids = cadence_ids.unsqueeze(0)
                cadence_ids = cadence_ids[:, -T:]
            else:
                # Fallback: scan token stream (推理时使用)
                cadence_ids = self._build_cadence_ids(input_ids[:, -T:])
            x = x + self.cadence_embedding(cadence_ids)

        # ── DurSat (Duration Saturation) embedding ────────────────
        if self.config.use_dur_sat:
            if dur_sat_ids is None:
                dur_sat_ids = self._build_dur_sat_ids(
                    input_ids[:, -T:],
                    seq_ids[:, -T:] if seq_ids is not None else None,
                )
            elif dur_sat_ids.ndim == 1:
                dur_sat_ids = dur_sat_ids.unsqueeze(0)
            dur_sat_ids = dur_sat_ids[:, -T:]
            x = x + self.dur_sat_embedding(dur_sat_ids)

        # ── Function field embeddings (三粒度并行) ──────────
        if self.config.use_func_section and func_sec_ids is not None:
            if func_sec_ids.ndim == 1:
                func_sec_ids = func_sec_ids.unsqueeze(0)
            x = x + self.func_sec_embedding(
                func_sec_ids[:, -T:].clamp(0, self.config.n_func_types - 1))
        if self.config.use_func_bar and func_bar_ids is not None:
            if func_bar_ids.ndim == 1:
                func_bar_ids = func_bar_ids.unsqueeze(0)
            x = x + self.func_bar_embedding(
                func_bar_ids[:, -T:].clamp(0, self.config.n_func_types - 1))
        if self.config.use_func_beat and func_beat_ids is not None:
            if func_beat_ids.ndim == 1:
                func_beat_ids = func_beat_ids.unsqueeze(0)
            x = x + self.func_beat_embedding(
                func_beat_ids[:, -T:].clamp(0, self.config.n_func_types - 1))

        x = self.dropout(x)

        # ── bias_data for checkpoint recompute ──────────────────
        in_kv_decode = (kv_caches is not None and len(kv_caches) > 0
                       and kv_caches[0] is not None and kv_caches[0][0] is not None)
        bias_data = sec_bias
        use_checkpoint_bias = (
            self.training
            and not in_kv_decode
            and any(block.use_checkpointing for block in self.blocks)
        )
        if use_checkpoint_bias and (use_sec or use_voice_attn):
            full_len = measure_ids_full.size(1)
            zeros2d = torch.zeros(
                B, full_len, dtype=torch.long, device=input_ids.device)
            sec_ids_bias = section_ids_full if use_sec else zeros2d
            sec_types_bias = section_types_full if use_sec else zeros2d
            voice_ids_bias = voice_ids_full if use_voice_attn else zeros2d
            position_ids_bias = position_ids_full if use_voice_attn else zeros2d
            bias_data = (
                sec_ids_bias[:, -T:],
                sec_types_bias[:, -T:],
                measure_ids_full[:, -T:],
                voice_ids_bias[:, -T:],
                position_ids_bias[:, -T:],
                measure_ids_full[:, -T:],
                0,   # query_slice: 取全部 query 行
            )

        # ── Transformer blocks ───────────────────────────────────
        for i, block in enumerate(self.blocks):
            cache = None if kv_caches is None else kv_caches[i]
            x = block(x, attention_mask, cache, bias_data)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        request_aux = bool(return_aux or return_sec_head)

        # ── v0.3.4: MTP heads ─────────────────────────────────
        mtp_logits = []
        if request_aux and self.num_mtp_heads > 0:
            for head in self.mtp_heads:
                mtp_logits.append(head(x))

        # ── v0.3.4: Cadence contrastive projection ────────────
        cadence_proj = None
        if request_aux and self.cadence_proj is not None and cadence_ids is not None:
            cadence_proj = self.cadence_proj(x)

        # ── SSF reconstruction + Section head ─────────────────────
        result = [logits]
        if return_sec_head and use_sec:
            result.append(self.section_head(x))
        if request_aux and self.config.use_ssf and self.config.use_ssf_reconstruction:
            result.append(self.ssf_reconstruction_head(x))
        # v0.3.4: MTP logits
        if mtp_logits:
            result.append(mtp_logits)
        # v0.3.4: cadence projections
        if cadence_proj is not None:
            result.append(cadence_proj)
        return result[0] if len(result) == 1 else tuple(result)
