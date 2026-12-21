"""Generate token_lengths.json from metadata_v2 files — required by TokenDataset."""
import argparse
import json
import os
import logging
import sys
from pathlib import Path

# scripts/preprocess/ 距仓库根 3 层；parent.parent 指向 scripts/。
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)

DATA_DIR = os.environ.get('CHOPINOTE_PROCESSED_DIR', '/root/autodl-tmp/data/processed')


def main():
    parser = argparse.ArgumentParser(
        description='扫描 metadata_v0.3.4 生成 token_lengths.json')
    parser.add_argument('--data-dir', default=DATA_DIR,
                        help='processed 数据目录（默认 $CHOPINOTE_PROCESSED_DIR '
                             '或 /root/autodl-tmp/data/processed）')
    parser.add_argument('--meta-dir', default=None,
                        help='metadata 目录（默认 <data-dir>/metadata_v0.3.4）')
    parser.add_argument('--output', default=None,
                        help='输出 JSON（默认 <data-dir>/token_lengths.json）')
    args = parser.parse_args()

    meta_dir = args.meta_dir or os.path.join(args.data_dir, 'metadata_v0.3.4')
    output = args.output or os.path.join(args.data_dir, 'token_lengths.json')
    if not os.path.isdir(meta_dir):
        logger.error("metadata 目录不存在: %s（用 --data-dir/--meta-dir 指定）", meta_dir)
        return 1

    logger.info("Scanning %s ...", meta_dir)
    lengths = {}
    total = 0
    for fname in os.listdir(meta_dir):
        if not fname.endswith('.meta.json'):
            continue
        stem = fname[:-10]  # remove ".meta.json"
        try:
            with open(os.path.join(meta_dir, fname)) as f:
                md = json.load(f)
            lengths[stem] = md.get('num_tokens', 0)
            total += 1
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to read %s: %s", fname, e)

    logger.info("Writing %d entries to %s", total, output)
    with open(output, 'w') as f:
        json.dump(lengths, f)
    logger.info("Done. Total tokens across all files: %d", sum(lengths.values()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
