"""Memory-efficient token sequence dataset。"""
import json
import random
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader
from .config import NO_SECTION_ID, NO_SECTION_TYPE_ID

# ── 声部计数：预计算 Position / Note_ON token ID 集合 ────────────
_VOICE_POSITION_IDS: set[int] = set()
_VOICE_NOTEON_IDS: set[int] = set()
_VOICE_INITIALIZED = False


def _init_voice_ids():
    global _VOICE_POSITION_IDS, _VOICE_NOTEON_IDS, _VOICE_INITIALIZED
    if _VOICE_INITIALIZED:
        return
    from chopinote_dataset.tokenizer import REMITokenizer
    tk = REMITokenizer(grid_size=32, velocity_levels=8)
    for token_str, token_id in tk._token_to_id.items():
        if token_str.startswith(REMITokenizer.POSITION):
            _VOICE_POSITION_IDS.add(token_id)
        elif token_str.startswith(REMITokenizer.NOTE_ON):
            _VOICE_NOTEON_IDS.add(token_id)
    _VOICE_INITIALIZED = True


# ── 时值饱和度（DurSat）：预计算 Position/Voice/Duration token ID ──
_DURSAT_POSITION_IDS: set[int] = set()
_DURSAT_POS_TO_VAL: dict[int, int] = {}    # Position token ID → position value (0-15)
_DURSAT_VOICE_TIDS: list[int] = [-1, -1, -1, -1]
_DURSAT_DUR_TID_TO_VAL: dict[int, int] = {}
_DURSAT_INITIALIZED = False


def _init_dursat_ids():
    global _DURSAT_POSITION_IDS, _DURSAT_POS_TO_VAL, _DURSAT_VOICE_TIDS, _DURSAT_DUR_TID_TO_VAL, _DURSAT_INITIALIZED
    if _DURSAT_INITIALIZED:
        return
    from chopinote_dataset.tokenizer import REMITokenizer
    tk = REMITokenizer(grid_size=32, velocity_levels=8)
    for i in range(tk.grid_size):
        tid = tk.encode_token(f'<Position {i}>')
        _DURSAT_POSITION_IDS.add(tid)
        _DURSAT_POS_TO_VAL[tid] = i
    for v in range(4):
        _DURSAT_VOICE_TIDS[v] = tk.encode_token(f'<Voice {v}>')
    for d in range(1, tk.grid_size + 1):
        _DURSAT_DUR_TID_TO_VAL[tk.encode_token(f'<Duration {d}>')] = d
    _DURSAT_INITIALIZED = True


def _compute_voice_counts(tokens: list[int]) -> list[int]:
    """实时计算每个 token 位置的声部计数（同 Position 下第几个 Note_ON）。"""
    _init_voice_ids()
    result = [0] * len(tokens)
    counter = 0
    for i, tid in enumerate(tokens):
        if tid in _VOICE_POSITION_IDS:
            counter = 0
        elif tid in _VOICE_NOTEON_IDS:
            result[i] = counter
            counter += 1
        else:
            result[i] = counter
    return result

def _compute_dur_sat_ids(tokens: list[int], bar_token_id: int = 4) -> list[int]:
    """按声部独立追踪 cum_dur, 在 Position/Voice 位置填 bucket (0-16)。

    Position 在 Voice 之前，向前查看本位置第一个 Voice 后再取 bucket，
    避免使用上一位置的声部状态。Voice token 也记录该声部自己的 bucket。
    """
    _init_dursat_ids()
    from chopinote_model.config import ModelConfig
    # Bucket ceiling comes from ModelConfig.dur_sat_buckets - 1, the SAME
    # source model._build_dur_sat_ids uses. Relying on
    # REMITokenizer().grid_size here was an implicit coupling: the two only
    # agreed by coincidence, and loading an older checkpoint (17 buckets)
    # against grid-32 data would index past the embedding.
    max_bucket = ModelConfig().dur_sat_buckets - 1
    result = [0] * len(tokens)
    cum_dur = [0, 0, 0, 0]
    current_voice = 0
    for i, tid in enumerate(tokens):
        if tid in (0, 1):
            cum_dur = [0, 0, 0, 0]
            current_voice = 0
        elif tid == bar_token_id:
            cum_dur = [0, 0, 0, 0]
            current_voice = 0
        elif tid in _DURSAT_POSITION_IDS:
            position_voice = current_voice
            for lookahead in range(i + 1, len(tokens)):
                next_tid = tokens[lookahead]
                if next_tid in (0, 1):
                    break
                if (next_tid == bar_token_id
                        or next_tid in _DURSAT_POSITION_IDS):
                    break
                try:
                    position_voice = _DURSAT_VOICE_TIDS.index(next_tid)
                    break
                except ValueError:
                    continue
            result[i] = min(cum_dur[position_voice], max_bucket)
        else:
            for v, voice_tid in enumerate(_DURSAT_VOICE_TIDS):
                if tid == voice_tid:
                    current_voice = v
                    result[i] = min(cum_dur[v], max_bucket)
                    break
        # Duration token
        dur_val = _DURSAT_DUR_TID_TO_VAL.get(tid, 0)
        if dur_val > 0:
            cum_dur[current_voice] += dur_val
    return result


_CADENCE_NAME_TO_ID = {'PAC': 1, 'IAC': 2, 'HC': 3, 'DC': 4, 'PC': 5}

# Functional-harmony labels → embedding ids. Module-level so the inference side
# can map seed annotations onto the same ids; it used to be a local inside
# __getitem__, which made the mapping unreachable from outside.
_FUNC_NAME_TO_ID = {'T': 1, 'SD': 2, 'D': 3, 'SDom': 4}


def _compute_cadence_ids(tokens: list[int], cadence_data: Optional[dict],
                          bar_token_id: int = 4) -> list[int]:
    """v0.3.4: 计算 per-token cadence type (0=none, 1=PAC, 2=IAC, 3=HC, 4=DC, 5=PC)。

    从 LMDB cadence 标注构建, cadence type 填充整个 bar (从 BAR token 到下一个 BAR)。
    类 fig_ids — 侧信道注入，不走 token stream。
    """
    result = [0] * len(tokens)
    if cadence_data is None:
        return result

    cadences = cadence_data.get('cadences', [])
    if not cadences:
        return result

    bar_to_cadence: dict[int, int] = {}
    for c in cadences:
        bar_to_cadence[c['bar']] = _CADENCE_NAME_TO_ID.get(c.get('type', ''), 0)

    bar_idx = -1
    current_cadence = 0
    for i, tid in enumerate(tokens):
        if tid == bar_token_id:
            bar_idx += 1
            current_cadence = bar_to_cadence.get(bar_idx, 0)
        result[i] = current_cadence

    return result


def _compute_fig_ids(tokens: list[int], fig_data: Optional[dict],
                     bar_token_id: int = 4) -> list[int]:
    """v0.3.4: 计算 per-token fig type (0=none, 1-11=织体类型)。

    从 LMDB fig 标注 (bar_figs: {bar: {voice: type}}) 构建，
    在 Voice token 位置填该声部当前 bar 的 fig type，其余位置填 0。
    类 voice_count_ids — 侧信道注入，不走 token stream。
    """
    _init_dursat_ids()
    from chopinote_model.config import ModelConfig
    # Bucket ceiling comes from ModelConfig.dur_sat_buckets - 1, the SAME
    # source model._build_dur_sat_ids uses. Relying on
    # REMITokenizer().grid_size here was an implicit coupling: the two only
    # agreed by coincidence, and loading an older checkpoint (17 buckets)
    # against grid-32 data would index past the embedding.
    max_bucket = ModelConfig().dur_sat_buckets - 1
    result = [0] * len(tokens)
    if fig_data is None:
        return result

    bar_figs = fig_data.get('bar_figs', {})
    if not bar_figs:
        return result

    # 预解析 bar→voice→fig_type
    bar_voice_figs: dict[int, dict[int, int]] = {}
    for bar_str, vf in bar_figs.items():
        bar_voice_figs[int(bar_str)] = {int(v): f for v, f in vf.items()}

    bar_idx = -1
    current_voice = 0
    current_fig = 0  # 当前声部的 fig type

    for i, tid in enumerate(tokens):
        if tid == bar_token_id:
            bar_idx += 1
            current_fig = 0
            continue
        # Voice token: 更新 current_voice + 填入该声部 fig type
        for v in range(4):
            if tid == _DURSAT_VOICE_TIDS[v]:
                current_voice = v
                if bar_idx >= 0:
                    vf = bar_voice_figs.get(bar_idx, {})
                    current_fig = vf.get(current_voice, 0)
                else:
                    current_fig = 0
                result[i] = current_fig
                break
        else:
            # 非 Voice token: 用当前声部的 fig type（让 fig 信息传递到
            # 该声部的所有 Note/Dur/Vel token，类似 voice_embedding 的前向填充）
            result[i] = current_fig

    return result


def _compute_measure_ids(tokens: list[int], bar_token_id: int = 4,
                        max_measures: int = 256) -> list[int]:
    """Zero-based measure index per token; each sample starts independently at 0."""
    result = []
    measure_idx = -1
    for tid in tokens:
        if tid == bar_token_id:
            measure_idx += 1
        result.append(min(max(measure_idx, 0), max_measures))
    return result


def _ssf_from_func_id(func_id: int, ssf_dim: int = 12) -> list[float]:
    """Canonical tonic-anchored SSF template shared by training and inference.

    0=unknown, 1=T, 2=SD, 3=D, 4=SDom (minor subdominant).
    These are harmonic-plan conditions, not note histograms from the target bar.
    """
    templates = {
        0: [0.5] * 12,
        # Keep these templates numerically identical to
        # scripts/annotate_function.py::FUNCTION_TEMPLATES.
        1: [1.0, 0.0, 0.1, 0.0, 0.8, 0.0, 0.0, 0.8, 0.0, 0.1, 0.0, 0.0],
        2: [0.6, 0.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.8, 0.0, 0.1],
        3: [0.1, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.1, 0.0, 0.7],
        4: [0.5, 0.0, 0.1, 0.0, 0.1, 1.0, 0.0, 0.0, 0.7, 0.1, 0.0, 0.0],
    }
    value = templates.get(int(func_id), templates[0])
    if ssf_dim == 12:
        return list(value)
    if ssf_dim < 12:
        return list(value[:ssf_dim])
    return list(value) + [0.5] * (ssf_dim - 12)


def _build_ssf_from_func_ids(func_ids: list[int], ssf_dim: int = 12) -> torch.Tensor:
    """Expand harmonic-function IDs into per-token SSF conditioning."""
    if not func_ids:
        return torch.empty((0, ssf_dim), dtype=torch.float)
    return torch.tensor(
        [_ssf_from_func_id(func_id, ssf_dim) for func_id in func_ids],
        dtype=torch.float,
    )


def _compute_measure_in_section(tokens: list[int],
                                  section_data: Optional[dict] = None,
                                  bar_token_id: int = 4,
                                  max_ms: int = 32) -> list[int]:
    """每个 token 在所在段落内的小节偏移（0=本节第一小节）。"""
    result = [0] * len(tokens)
    sec_positions = set(
        section_data.get('section_token_positions', [])
        if section_data is not None else []
    )
    ms_in_section = -1
    for i, tid in enumerate(tokens):
        if i in sec_positions:
            ms_in_section = -1
        if tid == bar_token_id:
            ms_in_section += 1
        result[i] = min(max(ms_in_section, 0), max_ms)
    return result


# ── Key token → key_id 映射（从 token 序列追踪调性，避免用 sec.json 的聚合值）──
_TONIC_TOKEN_MAP: Optional[dict[int, int]] = None

# 12 个主音 → ID (1-12, 0=未知)
_TONIC_NAME_TO_ID = {
    'C': 1, 'C#': 2, 'D': 3, 'D#': 4, 'E': 5,
    'F': 6, 'F#': 7, 'G': 8, 'G#': 9, 'A': 10, 'A#': 11, 'B': 12,
}


def _get_tonic_token_map() -> dict[int, int]:
    """预计算 token_id → tonic_id 映射 (v0.3.0: <Tonic X> tokens)。"""
    global _TONIC_TOKEN_MAP
    if _TONIC_TOKEN_MAP is not None:
        return _TONIC_TOKEN_MAP

    from chopinote_dataset.tokenizer import REMITokenizer
    tk = REMITokenizer(grid_size=32, velocity_levels=8)
    mapping = {}
    for token_str, token_id in tk._token_to_id.items():
        if token_str.startswith('<Tonic ') and token_str.endswith('>'):
            tonic_name = token_str[7:-1]
            tid = _TONIC_NAME_TO_ID.get(tonic_name)
            if tid is not None:
                mapping[token_id] = tid
    _TONIC_TOKEN_MAP = mapping
    return mapping


def _expand_section_arrays(section_data: dict, n_tokens: int,
                           start: int, T: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-token section_ids / section_types for the crop window.

    Two producer schemas exist:
      * structure_annotator writes per-token `section_ids` / `section_types`.
      * annotate_sections_v2 writes only the compact form
        (`section_token_positions` + `section_attrs`), because it overwrites
        the same LMDB key.

    The compact form is expanded here: section i covers
    [section_token_positions[i], section_token_positions[i+1]). Without this,
    a v2-annotated file yields empty arrays and the length check below raises
    on every sample.
    """
    sec_ids_all = section_data.get('section_ids')
    sec_types_all = section_data.get('section_types')
    if sec_ids_all and sec_types_all:
        n_total = len(sec_ids_all)
        if n_total != n_tokens:
            raise ValueError(
                f'.sec.json section_ids 长度 ({n_total}) 与 token 序列 '
                f'({n_tokens}) 不匹配: 侧边文件可能已过期'
            )
        return (
            torch.tensor(sec_ids_all[start:start + T], dtype=torch.long),
            torch.tensor(sec_types_all[start:start + T], dtype=torch.long),
        )

    positions = section_data.get('section_token_positions') or []
    attrs = section_data.get('section_attrs') or []
    ids = torch.full((n_tokens,), NO_SECTION_ID, dtype=torch.long)
    types = torch.full((n_tokens,), NO_SECTION_TYPE_ID, dtype=torch.long)
    # section_token_positions are TOKEN offsets (bar starts, ascending).
    bounds = sorted(int(p) for p in positions)
    for i, pos in enumerate(bounds):
        end = bounds[i + 1] if i + 1 < len(bounds) else n_tokens
        if not (0 <= pos < n_tokens) or end <= pos:
            continue
        sec_type = int(attrs[i].get('type', NO_SECTION_TYPE_ID)) if i < len(attrs) else NO_SECTION_TYPE_ID
        # sec_id is 1-based to match structure_annotator; 0 means "no section".
        ids[pos:end] = i + 1
        types[pos:end] = sec_type
    return ids[start:start + T], types[start:start + T]


def _key_ids_from_tokens(tokens: list[int]) -> list[int]:
    """扫描 token 序列，返回 per-position tonic_id (v0.3.0: <Tonic X> tokens)。"""
    tonic_map = _get_tonic_token_map()
    result = [-1] * len(tokens)
    current = -1
    for i, tid in enumerate(tokens):
        kid = tonic_map.get(tid)
        if kid is not None:
            current = kid
        if current >= 0:
            result[i] = current
    return result


class TokenDataset(Dataset):
    """从 token JSON 文件中流式加载序列片段。

    每次 __getitem__ 随机选一个文件，随机裁剪出 max_seq_len 的片段。
    若存在对应的 .sec.json 文件，额外加载段落标注数据用于段落感知训练。

    LMDB 模式 (use_lmdb=True):
      用单个 LMDB 文件替代 480 万个 JSON 文件，消除目录 I/O 瓶颈。
      tokens 走 numpy→torch 快速路径，跳过 json.load 和 Python list 分配。
    """

    def __init__(self, split_file: str, data_dir: str = 'data/processed',
                 max_seq_len: int = 2048, use_lmdb: bool = False,
                 lmdb_path: str | None = None):
        """
        Args:
            split_file: train.txt / val.txt / test.txt 路径
            data_dir: 数据根目录（用于解析相对路径）
            max_seq_len: 每个样本的最大 token 数
            use_lmdb: 启用 LMDB 模式
            lmdb_path: LMDB 路径 (默认: {data_dir}/lmdb/chopinote_v0.3.4.lmdb)
        """
        self.max_seq_len = max_seq_len
        self.data_dir = Path(data_dir)
        self.use_lmdb = use_lmdb

        # 读取文件列表
        with open(split_file, 'r', encoding='utf-8') as f:
            self.file_paths = [line.strip() for line in f if line.strip()]

        if not self.file_paths:
            raise ValueError(f'文件列表为空: {split_file}')

        # ── LMDB 模式 ──
        if use_lmdb:
            from chopinote_dataset.lmdb_store import LMDBStore
            if lmdb_path is None:
                lmdb_path = str(self.data_dir / 'lmdb' / 'chopinote_v0.3.4.lmdb')
            self.lmdb = LMDBStore.open(lmdb_path, readonly=True)

            # file_ids 来自路径 basename 去后缀
            self.file_ids = [Path(fp).stem for fp in self.file_paths]

            # 长度直接查 LMDB (8 bytes per lookup, 无 300MB 内存峰值)
            self.file_lengths = [
                self.lmdb.get_length(fid) for fid in self.file_ids
            ]

            self.valid_indices = [
                i for i, l in enumerate(self.file_lengths)
                if l > self.max_seq_len + 1
            ]
            if not self.valid_indices:
                self.valid_indices = [
                    i for i, l in enumerate(self.file_lengths) if l > 0
                ]
            if not self.valid_indices:
                raise ValueError('没有可用的训练文件')

            # 小缓存仅存解码后的 sidecar dicts (tokens 用快速路径，不缓存)
            # 无 SSF 缓存: SSF 侧信道由 func_bar_ids 派生 (见 __getitem__),
            # 不再从 .ssf.json / LMDB ssf 键读取。
            from collections import OrderedDict
            self._cache_sec: OrderedDict[int, dict] = OrderedDict()
            self._cache_func: OrderedDict[int, dict] = OrderedDict()
            self._cache_fig: OrderedDict[int, dict] = OrderedDict()
            self._cache_cadence: OrderedDict[int, dict] = OrderedDict()
            self._cache_max = 128
            return  # LMDB 模式初始化完成

        # ── 文件模式 (原有逻辑) ──
        # 加载 token 长度索引（由预处理生成的 token_lengths.json）
        index_path = self.data_dir / 'token_lengths.json'
        meta_dir = self.data_dir / 'metadata_v0.3.4'
        if index_path.exists():
            import gc
            with open(index_path, 'r') as fh:
                length_index = json.load(fh)
            self.file_lengths = [
                length_index.get(Path(fp).stem, 0)
                for fp in self.file_paths
            ]
            del length_index
            gc.collect()  # 释放 ~300MB dict，避免 DataLoader fork 时 COW 复制
            # 对 length=0 的文件回退到 metadata（验证集文件可能不在索引中）
            for i, (fp, length) in enumerate(zip(self.file_paths, self.file_lengths)):
                if length == 0:
                    try:
                        path = self._resolve_path(fp)
                        if path.exists():
                            meta_path = meta_dir / (path.stem + '.meta.json')
                            if meta_path.exists():
                                with open(meta_path, 'r') as f:
                                    meta = json.load(f)
                                self.file_lengths[i] = meta['num_tokens']
                    except Exception:
                        pass
        else:
            # 回退：逐文件读取 meta
            self.file_lengths: list[int] = []
            for fp in self.file_paths:
                try:
                    path = self._resolve_path(fp)
                    if path.exists():
                        meta_path = meta_dir / (path.stem + '.meta.json')
                        if meta_path.exists():
                            with open(meta_path, 'r') as f:
                                meta = json.load(f)
                            self.file_lengths.append(meta['num_tokens'])
                        else:
                            with open(path, 'r', encoding='utf-8') as f:
                                data = json.load(f)
                            self.file_lengths.append(len(data))
                    else:
                        self.file_lengths.append(0)
                except Exception:
                    self.file_lengths.append(0)

        self.valid_indices = [
            i for i, l in enumerate(self.file_lengths)
            if l > self.max_seq_len + 1  # 至少能取一个片段 (+1 for label shift)
        ]

        if not self.valid_indices:
            # 退而求其次：任何有内容的文件都能用
            self.valid_indices = [
                i for i, l in enumerate(self.file_lengths) if l > 0
            ]
            if not self.valid_indices:
                raise ValueError('没有可用的训练文件')

        # LRU 缓存最近加载的文件
        from collections import OrderedDict
        self._cache: OrderedDict[int, list[int]] = OrderedDict()
        self._cache_max = 128

    def _resolve_path(self, file_path: str) -> Path:
        """将 split 文件中的路径解析为实际 token 文件路径。"""
        path = self.data_dir / 'tokens_v0.3.4' / Path(file_path).name
        if not path.exists():
            fallback = Path(file_path)
            if not fallback.is_absolute():
                fallback = self.data_dir / file_path
            path = fallback
        return path

    def __len__(self) -> int:
        return len(self.valid_indices)

    def _load_tokens(self, file_idx: int) -> list[int]:
        """加载文件 tokens（带 LRU 缓存）。LMDB 模式走 numpy→torch 路径。"""
        if self.use_lmdb:
            return self.lmdb.get_tokens(self.file_ids[file_idx])

        if file_idx in self._cache:
            return self._cache[file_idx]
        path = self._resolve_path(self.file_paths[file_idx])
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self._cache[file_idx] = data
        self._cache.move_to_end(file_idx)
        if len(self._cache) > self._cache_max:
            self._cache.popitem(last=False)
        return data

    def _load_section_data(self, file_idx: int) -> Optional[dict]:
        """加载段落标注数据。返回 None 表示无标注。"""
        if self.use_lmdb:
            fid = self.file_ids[file_idx]
            if fid in self._cache_sec:
                return self._cache_sec[fid]
            data = self.lmdb.get_sec(fid)
            if data is not None:
                self._cache_sec[fid] = data
                self._cache_sec.move_to_end(fid)
                if len(self._cache_sec) > self._cache_max:
                    self._cache_sec.popitem(last=False)
            return data

        path = self._resolve_path(self.file_paths[file_idx])
        sec_path = path.with_suffix('.sec.json')
        if not sec_path.exists():
            return None
        try:
            with open(sec_path, 'r') as f:
                return json.load(f)
        except Exception:
            return None

    # _load_chord_data removed in v0.3.2 audit — chord tokens removed in v0.3.0

    def _load_func_data(self, file_idx: int) -> Optional[dict]:
        """加载功能和声标注 (v0.3.3-opt2)。"""
        if self.use_lmdb:
            fid = self.file_ids[file_idx]
            if fid in self._cache_func:
                return self._cache_func[fid]
            data = self.lmdb.get_func(fid)
            if data is not None:
                self._cache_func[fid] = data
                self._cache_func.move_to_end(fid)
                if len(self._cache_func) > self._cache_max:
                    self._cache_func.popitem(last=False)
            return data

        path = self._resolve_path(self.file_paths[file_idx])
        func_path = path.with_suffix('.func.json')
        if not func_path.exists():
            return None
        try:
            with open(func_path, 'r') as f:
                return json.load(f)
        except Exception:
            return None

    def _load_fig_data(self, file_idx: int) -> Optional[dict]:
        """加载织体标注 (v0.3.4)。per-voice per-bar fig type。"""
        if not self.use_lmdb:
            return None
        fid = self.file_ids[file_idx]
        if fid in self._cache_fig:
            return self._cache_fig[fid]
        data = self.lmdb.get_fig(fid)
        if data is not None:
            self._cache_fig[fid] = data
            self._cache_fig.move_to_end(fid)
            if len(self._cache_fig) > self._cache_max:
                self._cache_fig.popitem(last=False)
        return data

    def _load_cadence_data(self, file_idx: int) -> Optional[dict]:
        """加载终止式标注 (v0.3.4)。per-bar cadence type。"""
        if not self.use_lmdb:
            return None
        fid = self.file_ids[file_idx]
        if fid in self._cache_cadence:
            return self._cache_cadence[fid]
        data = self.lmdb.get_cadence(fid)
        if data is not None:
            self._cache_cadence[fid] = data
            self._cache_cadence.move_to_end(fid)
            if len(self._cache_cadence) > self._cache_max:
                self._cache_cadence.popitem(last=False)
        return data

    def _section_start_bars_for(self, tokens: list[int]) -> list[int] | None:
        """从 token 流里解析段落起始小节号，供 TonicField 按段重置。

        v0.4.2-fix21: 之前固定传 None（= 整曲一段），TonicField 永不重置，
        转调后仍混着旧调音级。

        解析规则：遇到 `<Section xxx>` token 时，它所在的小节就是新段起点。
        返回升序、去重、且以 0 开头的 bar 索引列表；一个 Section 都没有时
        返回 None（退化为整曲一段，与旧行为一致）。
        """
        # TokenDataset 不持有 tokenizer 实例（各处都是临时创建），
        # 这里同样自建一个，避免引用不存在的 self.tokenizer。
        from chopinote_dataset.tokenizer import REMITokenizer
        tk = REMITokenizer()

        starts: list[int] = []
        bar = -1
        bar_tid = tk.bar_token_id
        sec_prefix = tk.SECTION
        for tid in tokens:
            if tid == bar_tid:
                bar += 1
                continue
            try:
                name = tk.decode_token(tid)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(name, str) and name.startswith(sec_prefix):
                starts.append(max(0, bar))
        if not starts:
            return None
        return sorted({0} | set(starts))

    def _build_ssf_causal(self, tokens: list[int]) -> torch.Tensor:
        """计算整个 token 序列的因果三粒度 SSF（带文件级缓存）。

        Returns:
            (len(tokens), 36) 的 float 张量。
        """
        from scripts.generate_ssf import compute_ssf_causal

        cache = getattr(self, '_ssf_causal_cache', None)
        if cache is None:
            cache = self._ssf_causal_cache = {}
        # 缓存 key 必须覆盖**全部** token。
        #
        # 曾经只取头尾各 16 个 token 做 key，于是同一首曲子的两个不同
        # 段落、或开头结尾相同而中段不同的两首曲子，会命中同一缓存并返回
        # 错误的 SSF —— 实测两段长度相同、中间不同的序列确实碰撞。
        #
        # 用完整 tuple 的哈希：SSF 计算本身是 O(T·N)，多算一次哈希的相对
        # 开销可以忽略，而错误命中会静默污染训练数据。
        key = hash(tuple(tokens))
        cached = cache.get(key)
        if cached is not None and cached.shape[0] == len(tokens):
            return cached

        # v0.4.2-fix24: TokenDataset 没有 self.tokenizer 属性，
        # 之前用 getattr(..., None) 会静默退化成默认值（grid=32、
        # 拍号 4/4），拍号识别实际从未生效。这里显式创建。
        from chopinote_dataset.tokenizer import REMITokenizer
        tk = REMITokenizer()
        grid = tk.grid_size
        timesig = '4/4'
        ts_prefix = getattr(tk, 'TIMESIG', '<TimeSig')
        for tid in tokens[:64]:          # 拍号只在头部，扫前 64 个足够
            try:
                name = tk.decode_token(tid)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(name, str) and name.startswith(ts_prefix):
                timesig = name[len(ts_prefix):].strip().rstrip('>').strip()
                break

        # v0.4.2-fix21: 必须传真实的段落边界。
        #
        # 之前固定传 None，而 None 在 compute_ssf_causal 内部被解释为 [0]
        # —— 整曲视为一段，TonicField 从曲子开头累积到当前光标、永不重置。
        # 于是第 5 小节转调后，TonicField 里仍混着前 4 小节旧调的音级，
        # 段落语义完全失效。
        rows = compute_ssf_causal(
            tokens,
            section_start_bars=self._section_start_bars_for(tokens),
            time_signature=timesig,
            grid_size=grid,
        )
        tensor = torch.tensor(rows, dtype=torch.float)
        cache[key] = tensor
        return tensor

    def __getitem__(self, idx: int) -> dict:
        file_idx = self.valid_indices[idx % len(self.valid_indices)]
        tokens = self._load_tokens(file_idx)

        if len(tokens) <= self.max_seq_len + 1:
            # 短序列直接取全部
            seq = torch.tensor(tokens, dtype=torch.long)
            start = 0
        else:
            # 随机裁剪
            start = random.randint(0, len(tokens) - self.max_seq_len - 1)
            seq = torch.tensor(tokens[start:start + self.max_seq_len + 1],
                               dtype=torch.long)

        input_ids = seq[:-1]
        labels = seq[1:]
        T = len(input_ids)
        measure_full = _compute_measure_ids(tokens)
        measure_slice = measure_full[start:start + T + 1][:-1] if start > 0 else measure_full[:T]
        measure_ids = torch.tensor(measure_slice, dtype=torch.long)

        # ── 侧边文件预加载（声部/节内计算需要段落数据）─────
        section_data = self._load_section_data(file_idx)

        # ── 声部计数 ──────────────────────────────────────────
        voice_full = _compute_voice_counts(tokens)
        if start > 0:
            voice_slice = voice_full[start:start + T + 1][:-1]
        else:
            voice_slice = voice_full[:T]
        voice_count_ids = torch.tensor(voice_slice, dtype=torch.long)

        # ── 节内位置计数 ──────────────────────────────────────
        ms_full = _compute_measure_in_section(tokens, section_data)
        if start > 0:
            ms_slice = ms_full[start:start + T + 1][:-1]
        else:
            ms_slice = ms_full[:T]
        measure_in_section_ids = torch.tensor(ms_slice, dtype=torch.long)

        # ── 时值饱和度（DurSat） ──────────────────────────────
        ds_full = _compute_dur_sat_ids(tokens)
        if start > 0:
            ds_slice = ds_full[start:start + T + 1][:-1]
        else:
            ds_slice = ds_full[:T]
        dur_sat_ids = torch.tensor(ds_slice, dtype=torch.long)

        # attention mask: 1 表示有效 token
        attention_mask = torch.ones_like(input_ids)

        # ── 段落数据构建 ────────────────────────────────────────
        if section_data is not None:
            # 兼容两种 schema：structure_annotator 的 per-token 数组，
            # 以及 annotate_sections_v2 的紧凑形式。
            sec_ids, sec_types = _expand_section_arrays(
                section_data, len(tokens), start, T)

            # 扫描 token 序列获取每个位置的精确 key_id（取代 sec.json 的段落聚合值）
            key_ids = _key_ids_from_tokens(tokens)

            # 构建段落预测目标数组（仅在 Section token 位置有效）
            sec_bars_target = torch.full((T,), -1, dtype=torch.long)
            sec_keys_target = torch.full((T,), -1, dtype=torch.long)
            sec_types_target = torch.full((T,), -1, dtype=torch.long)

            token_positions = section_data.get('section_token_positions', [])
            attrs_list = section_data.get('section_attrs', [])
            for i, pos in enumerate(token_positions):
                local_pos = pos - start
                if 0 <= local_pos < T and i < len(attrs_list):
                    attr = attrs_list[i]
                    bars_val = attr.get('bars', -1)
                    # 钳制 bars 到有效范围，避免 section_head 的 CE out-of-range 崩溃
                    if bars_val > 128:
                        bars_val = 128
                    sec_bars_target[local_pos] = bars_val
                    sec_keys_target[local_pos] = key_ids[pos] if 0 <= pos < len(key_ids) else -1
                    sec_types_target[local_pos] = attr.get('type', -1)
        else:
            sec_ids = torch.full((T,), NO_SECTION_ID, dtype=torch.long)
            sec_types = torch.full((T,), NO_SECTION_TYPE_ID, dtype=torch.long)
            sec_bars_target = torch.full((T,), -1, dtype=torch.long)
            sec_keys_target = torch.full((T,), -1, dtype=torch.long)
            sec_types_target = torch.full((T,), -1, dtype=torch.long)

        # ── 和弦数据 — v0.3.0 已移除 Chord tokens, 不再需要 .chord.json ──

        # ── 功能化和声 three granularities (v0.3.3): 段落/小节/节拍 ──
        func_data = self._load_func_data(file_idx)
        n_total = len(tokens)

        # —— 段落级 func_sec_ids ——
        if func_data is not None and func_data.get('version', 1) >= 2:
            sec_to_func: dict[int, int] = {}
            for entry in func_data.get('section_funcs', []):
                sec_to_func[entry.get('section', -1)] = \
                    _FUNC_NAME_TO_ID.get(entry.get('func', ''), 0)
            # Use section_boundaries from SSF (loaded below) or sec_data
            # We'll fill after SSF load, placeholder for now
            func_sec_full = [0] * n_total
            if section_data is not None:
                boundaries = section_data.get('section_token_positions', [0])
                sec_idx = -1
                for i in range(n_total):
                    if i in boundaries:
                        sec_idx += 1
                    func_sec_full[i] = sec_to_func.get(sec_idx, 0)
            if start > 0:
                func_sec_ids = torch.tensor(func_sec_full[start:start + T + 1][:-1], dtype=torch.long)
            else:
                func_sec_ids = torch.tensor(func_sec_full[:T], dtype=torch.long)

            # —— 小节级 func_bar_ids ——
            bar_to_func: dict[int, int] = {}
            for entry in func_data.get('bar_funcs', []):
                bar_to_func[entry.get('bar', -1)] = \
                    _FUNC_NAME_TO_ID.get(entry.get('func', ''), 0)
            func_bar_full = [0] * n_total
            bar_idx = -1
            for i, tid in enumerate(tokens):
                if tid == 4:
                    bar_idx += 1
                func_bar_full[i] = bar_to_func.get(bar_idx, 0)
            if start > 0:
                func_bar_ids = torch.tensor(func_bar_full[start:start + T + 1][:-1], dtype=torch.long)
            else:
                func_bar_ids = torch.tensor(func_bar_full[:T], dtype=torch.long)

            # —— 节拍级 func_beat_ids ——
            beat_key_to_func: dict[tuple, int] = {}
            for entry in func_data.get('beat_funcs', []):
                b = entry.get('bar', -1)
                p = entry.get('pos', -1)
                beat_key_to_func[(b, p)] = \
                    _FUNC_NAME_TO_ID.get(entry.get('func', ''), 0)
            func_beat_full = [0] * n_total
            bar_idx_beat = -1
            current_pos_val = 0
            for i, tid in enumerate(tokens):
                if tid == 4:
                    bar_idx_beat += 1
                    current_pos_val = 0
                elif tid in _DURSAT_POSITION_IDS:
                    # Parse position value from Position token
                    for pos_tid, pos_val in _DURSAT_POS_TO_VAL.items():
                        if tid == pos_tid:
                            current_pos_val = pos_val
                            break
                func_beat_full[i] = beat_key_to_func.get((bar_idx_beat, current_pos_val), 0)
            if start > 0:
                func_beat_ids = torch.tensor(func_beat_full[start:start + T + 1][:-1], dtype=torch.long)
            else:
                func_beat_ids = torch.tensor(func_beat_full[:T], dtype=torch.long)
        else:
            # v1 format or no .func.json — all-zero harmony plan (neutral SSF).
            func_sec_full = [0] * n_total
            func_bar_full = [0] * n_total
            func_beat_full = [0] * n_total
            func_sec_ids = torch.zeros(T, dtype=torch.long)
            func_bar_ids = torch.zeros(T, dtype=torch.long)
            func_beat_ids = torch.zeros(T, dtype=torch.long)

        # ── SSF conditioning: causal sliding field (v0.4.2-fix9~fix11) ────────
        #
        # 旧实现用 _build_ssf_from_func_ids(func_bar_full)：把 5 类功能标签
        # 查模板展开后平铺。它虽然不漏未来，但把 12 维连续场压成了 5 个固定
        # 向量，且只有 1 路（丢掉 Local/Beat 两种粒度）。
        #
        # v0.4.2-fix9 改为真正的因果滑动场：从 token 序列现场累积三粒度
        # （Tonic/Local/Beat × 12 = 36 维），位置 t 只依赖 x[0..t]。
        # 训练与推理调用同一个 compute_ssf_causal，保证口径一致。
        ssf_full = self._build_ssf_causal(tokens)
        if start > 0:
            ssf_fields = ssf_full[start:start + T + 1][:-1]
        else:
            ssf_fields = ssf_full[:T]

        # ── 织体 ID (v0.3.4): 从 LMDB fig 标注构建侧信道 ─────
        fig_data = self._load_fig_data(file_idx)
        fig_full = _compute_fig_ids(tokens, fig_data)
        if start > 0:
            fig_slice = fig_full[start:start + T + 1][:-1]
        else:
            fig_slice = fig_full[:T]
        fig_ids = torch.tensor(fig_slice, dtype=torch.long)

        # ── 终止式 ID (v0.3.4): 从 LMDB cadence 标注构建侧信道 ─
        cadence_data = self._load_cadence_data(file_idx)
        if cadence_data is not None:
            cadence_full = _compute_cadence_ids(tokens, cadence_data)
            if start > 0:
                cad_slice = cadence_full[start:start + T + 1][:-1]
            else:
                cad_slice = cadence_full[:T]
            cadence_ids = torch.tensor(cad_slice, dtype=torch.long)
        else:
            cadence_ids = torch.zeros(T, dtype=torch.long)

        result = {
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': attention_mask,
            'ssf_fields': ssf_fields,
            'measure_ids': measure_ids,
            'cadence_ids': cadence_ids,
            'voice_count_ids': voice_count_ids,
            'measure_in_section_ids': measure_in_section_ids,
            'dur_sat_ids': dur_sat_ids,
            'fig_ids': fig_ids,
            'section_ids': sec_ids,
            'section_types': sec_types,
            'sec_bars_target': sec_bars_target,
            'sec_keys_target': sec_keys_target,
            'sec_types_target': sec_types_target,
            'func_sec_ids': func_sec_ids,
            'func_bar_ids': func_bar_ids,
            'func_beat_ids': func_beat_ids,
        }
        return result


def _get_pad_value(key: str):
    """Padding value for side-channel fields in packed sequences."""
    if key == 'ssf_fields':
        return 0.5
    elif key in ('sec_bars_target', 'sec_keys_target', 'sec_types_target'):
        return -1
    return 0


def collate_fn_packed(batch: list[dict], max_seq_len: int = 4096,
                      pad_token_id: int = 0) -> dict:
    """v0.3.4: Sequence packing collate.

    将 batch 中所有短序列拼接成一个大序列，然后切成 max_seq_len 的 chunks
    作为新的 batch。每个 chunk 内的不同序列用 seq_ids 区分，实现
    block-diagonal causal attention（序列间不可互注意）。

    position_ids is deliberately NOT emitted: the model's position channel is
    the 0-15 grid position within a bar (model._build_position_ids), not the
    sequence index. Emitting arange(L) here produced a field nobody consumed.
    """
    if not batch:
        return {}

    max_len = max_seq_len

    # ── 1. Concatenate all sequences ──────────────────────────
    all_ids = []
    all_labels = []
    all_seq_ids = []
    side_channels = {}  # key -> list of tensors

    seq_idx = 0
    for sample in batch:
        ids = sample['input_ids']
        labs = sample['labels']
        L = len(ids)

        all_ids.append(ids)
        all_labels.append(labs)
        all_seq_ids.append(torch.full((L,), seq_idx, dtype=torch.long))
        seq_idx += 1

        side_keys = set().union(*(
            set(item) - {'input_ids', 'labels', 'attention_mask'}
            for item in batch
        ))
        for key in side_keys:
            if key not in side_channels:
                side_channels[key] = []
            value = sample.get(key)
            if value is None:
                template = next(item[key] for item in batch if key in item and item[key] is not None)
                value = torch.full(
                    (L,) + tuple(template.shape[1:]),
                    _get_pad_value(key),
                    dtype=template.dtype,
                )
            side_channels[key].append(value)

    long_ids = torch.cat(all_ids)
    long_labels = torch.cat(all_labels)
    long_seq_ids = torch.cat(all_seq_ids)
    total = len(long_ids)

    # ── 2. Split into chunks of max_seq_len ───────────────────
    num_chunks = (total + max_len - 1) // max_len
    chunks = []

    for c in range(num_chunks):
        start = c * max_len
        end = min(start + max_len, total)
        chunk_len = end - start

        ids_c = long_ids[start:end]
        labs_c = long_labels[start:end]
        seq_c = long_seq_ids[start:end]

        # Pad last chunk
        if chunk_len < max_len:
            p = max_len - chunk_len
            ids_c = torch.cat([ids_c, torch.full((p,), pad_token_id, dtype=torch.long)])
            labs_c = torch.cat([labs_c, torch.full((p,), -100, dtype=torch.long)])
            seq_c = torch.cat([seq_c, torch.full((p,), -1, dtype=torch.long)])

        # attention_mask: 1 for valid tokens, 0 for padding
        attn_mask = (seq_c >= 0).long()

        chunk = {
            'input_ids': ids_c[:max_len],
            'labels': labs_c[:max_len],
            'attention_mask': attn_mask[:max_len],
            'seq_ids': seq_c[:max_len],
        }

        # Pad and add side-channel fields
        for key, tensors in side_channels.items():
            cat_tensors = torch.cat(tensors)
            sc = cat_tensors[start:end]
            if chunk_len < max_len:
                pad_val = _get_pad_value(key)
                pad_shape = (max_len - chunk_len,) + sc.shape[1:]
                sc = torch.cat([sc, torch.full(pad_shape, pad_val, dtype=sc.dtype)])
            chunk[key] = sc[:max_len]

        chunks.append(chunk)

    # ── 3. Stack chunks into a batch ──────────────────────────
    return collate_fn(chunks)


def collate_fn(batch: list[dict]) -> dict:
    """动态 padding 到 batch 内最长序列。"""
    input_ids = [b['input_ids'] for b in batch]
    labels = [b['labels'] for b in batch]
    attention_mask = [b['attention_mask'] for b in batch]

    # pad
    input_ids = torch.nn.utils.rnn.pad_sequence(
        input_ids, batch_first=True, padding_value=0)
    labels = torch.nn.utils.rnn.pad_sequence(
        labels, batch_first=True, padding_value=-100)
    attention_mask = torch.nn.utils.rnn.pad_sequence(
        attention_mask, batch_first=True, padding_value=0)

    result = {
        'input_ids': input_ids,
        'labels': labels,
        'attention_mask': attention_mask,
    }

    if any('measure_ids' in b for b in batch):
        result['measure_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b.get('measure_ids', torch.zeros_like(b['input_ids'])) for b in batch],
            batch_first=True, padding_value=0)

    # ── SSF 字段 padding (v0.3.0) ──────────────────────────────
    if 'ssf_fields' in batch[0]:
        ssf_fields = [b['ssf_fields'] for b in batch]
        result['ssf_fields'] = torch.nn.utils.rnn.pad_sequence(
            ssf_fields, batch_first=True, padding_value=0.5)

    # ── 声部计数字段 padding ────────────────────────────────────
    if 'voice_count_ids' in batch[0]:
        voice_count_ids = [b['voice_count_ids'] for b in batch]
        result['voice_count_ids'] = torch.nn.utils.rnn.pad_sequence(
            voice_count_ids, batch_first=True, padding_value=0)

    # ── 节内位置字段 padding ────────────────────────────────────
    if 'measure_in_section_ids' in batch[0]:
        ms_ids = [b['measure_in_section_ids'] for b in batch]
        result['measure_in_section_ids'] = torch.nn.utils.rnn.pad_sequence(
            ms_ids, batch_first=True, padding_value=0)

    # ── 时值饱和度量字段 padding ──────────────────────────────
    if 'dur_sat_ids' in batch[0]:
        dur_sat_ids = [b['dur_sat_ids'] for b in batch]
        result['dur_sat_ids'] = torch.nn.utils.rnn.pad_sequence(
            dur_sat_ids, batch_first=True, padding_value=0)

    # ── 织体 ID 字段 padding (v0.3.4) ───────────────────────
    if 'fig_ids' in batch[0]:
        result['fig_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b['fig_ids'] for b in batch], batch_first=True, padding_value=0)

    # ── 终止式 ID 字段 padding (v0.3.4) ─────────────────────
    if any('cadence_ids' in b for b in batch):
        result['cadence_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b.get('cadence_ids', torch.zeros_like(b['input_ids'])) for b in batch],
            batch_first=True, padding_value=0)

    # ── 功能化和声字段 padding (三粒度) ────────────────────────
    if 'func_sec_ids' in batch[0]:
        result['func_sec_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b['func_sec_ids'] for b in batch], batch_first=True, padding_value=0)
    if 'func_bar_ids' in batch[0]:
        result['func_bar_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b['func_bar_ids'] for b in batch], batch_first=True, padding_value=0)
    if 'func_beat_ids' in batch[0]:
        result['func_beat_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b['func_beat_ids'] for b in batch], batch_first=True, padding_value=0)

    # ── 段落字段 padding ────────────────────────────────────────
    if 'section_ids' in batch[0]:
        section_ids = [b['section_ids'] for b in batch]
        section_types = [b['section_types'] for b in batch]
        sec_bars_target = [b['sec_bars_target'] for b in batch]
        sec_keys_target = [b['sec_keys_target'] for b in batch]
        sec_types_target = [b['sec_types_target'] for b in batch]

        result['section_ids'] = torch.nn.utils.rnn.pad_sequence(
            section_ids, batch_first=True, padding_value=0)
        result['section_types'] = torch.nn.utils.rnn.pad_sequence(
            section_types, batch_first=True, padding_value=0)
        result['sec_bars_target'] = torch.nn.utils.rnn.pad_sequence(
            sec_bars_target, batch_first=True, padding_value=-1)
        result['sec_keys_target'] = torch.nn.utils.rnn.pad_sequence(
            sec_keys_target, batch_first=True, padding_value=-1)
        result['sec_types_target'] = torch.nn.utils.rnn.pad_sequence(
            sec_types_target, batch_first=True, padding_value=-1)

    # ── v0.3.4: packed sequence fields ────────────────────────────
    if 'seq_ids' in batch[0]:
        result['seq_ids'] = torch.nn.utils.rnn.pad_sequence(
            [b['seq_ids'] for b in batch], batch_first=True, padding_value=0)

    return result


def create_dataloader(split_file: str, data_dir: str = 'data/processed',
                      batch_size: int = 2, max_seq_len: int = 2048,
                      shuffle: bool = True, use_lmdb: bool = False,
                      lmdb_path: str | None = None) -> DataLoader:
    """创建 DataLoader 的快捷函数。

    Args:
        use_lmdb: 使用 LMDB 模式 (消除 4 次 open/json.load per sample)
        lmdb_path: LMDB 路径，默认 {data_dir}/lmdb/chopinote_v0.3.4.lmdb
    """
    dataset = TokenDataset(split_file, data_dir, max_seq_len,
                           use_lmdb=use_lmdb, lmdb_path=lmdb_path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=0,          # 0: 禁用 multiprocessing，避免 worker 连接丢失崩溃
        persistent_workers=False,
        pin_memory=False,       # False: 避免 worker 异常退出导致 pin_memory 线程崩溃
    )
