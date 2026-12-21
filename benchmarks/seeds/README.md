# Seed 库

## manifest schema（JSONL，一行一条）

```json
{
  "seed_id": "pd_0001",
  "source": "pd_real",
  "file": "pd_real/pd_0001.musicxml",
  "bars": 4,
  "strata": {
    "key": "C", "mode": "major", "time_signature": "4/4",
    "texture": "arpeggio", "density": "medium"
  },
  "license": "PD",
  "attribution": "Composer / encoder / source URL",
  "sha256": "<文件 sha256>",
  "reference_file": null
}
```

### 字段规则（`chopinote_bench/seeds.py` 会校验）

| 字段 | 规则 |
|---|---|
| `seed_id` | 唯一、非空字符串 |
| `source` | `pd_real` \| `synthetic` |
| `file` | 相对 manifest 所在目录的路径（如 `pd_real/pd_0001.musicxml`，**不要**带 `seeds/v1.1/` 前缀）；**必须存在**且 `sha256` 匹配 |
| `bars` | 固定 **4**（v1 协议） |
| `strata.key` | 12 个音名之一：`C C# D D# E F F# G G# A A# B` |
| `strata.mode` | `major` \| `minor` |
| `strata.time_signature` | `4/4` \| `3/4` \| `2/4` \| `6/8` |
| `strata.texture` | `monophonic` \| `chordal` \| `arpeggio` |
| `strata.density` | `sparse` \| `medium` \| `dense` |
| `license` | `PD` \| `CC0` \| `CC-BY-4.0` |
| `attribution` | `pd_real` 必须有；`synthetic` 可留空 |
| `reference_file` | **公开 manifest 必须为 null**（校验会报错）；仅隐藏 manifest 可用 |

## 抽样（确定性 + 可复算）

```bash
python -m chopinote_bench seeds sample \
  --manifest benchmarks/seeds/v1.1/manifest.jsonl \
  --root benchmarks/seeds/v1.1 \
  --salt 20260101 --n 50 --out snapshot.json
```

- 排序键：`sha256(f"{benchmark_version}|{selection_salt}|{seed_id}")`
- 分层轮转补足（或 `--quota 'key=C|mode=major=4'` 指定配额）
- 输出含 `snapshot_sha256`：对 `version|salt|按 seed_id 排序的 (seed_id, sha256)`
  求 sha256 —— **不含时间戳**，任何人可复算
- 同一 `version + salt` → 所有模型看到**同一批** seed；换 `salt` = 新一轮评测

### 分层配额建议（v1.1）

| 维度 | 配比 |
|---|---|
| 调性 | 12 大调 + 12 小调，各层至少 8 条 |
| 拍号 | 4/4、3/4、2/4、6/8 |
| 织体 | monophonic / chordal / arpeggio |
| 密度 | sparse / medium / dense |
| 来源 | 建议 pd_real 60% + synthetic 40%（合成必须保留） |

## 冻结与轮换

- **版本冻结**：`v1.1` 的 seed 集合、指标、协议常量不再改动（`v1.0` 为历史版本）
- **隐藏测试集**：不公开 seed，只公开评测结果；建议 12 个月轮换一次
- **防数据泄漏**：seed 及其参考续写不得出现在任何模型的训练集里；导入时需做
  与训练语料的 n-gram 重叠检测（可用 `chopinote-bench audit overlap`）

## 当前状态

v1.1 的真实 seed 库**尚未填充**（先实现代码，seed 后补）。
目前可用：

```bash
# 生成合成 seed 库（demo / 测试 / 无版权备用）
python -m chopinote_bench seeds generate-synthetic --out /tmp/seeds --n 16

# 从公开领域 MusicXML 导入（后续 seed 用）
python -m chopinote_bench seeds import-pd --dir <PD目录> --out /tmp/seeds-pd \
    --license PD --attribution "composer / source"
```
