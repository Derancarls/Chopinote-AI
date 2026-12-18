"""共享 fixtures。"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="module")
def tokenizer():
    # Imported inside the fixture: chopinote_dataset/__init__ pulls music21,
    # so a module-level import would make every test file uncollectable on a
    # bare Python install (the pure-Python contract tests need no dependency).
    from chopinote_dataset.tokenizer import REMITokenizer

    # v0.4.2: production default is grid_size=32 (fixed sixteenth positions);
    # the fixture must match the configuration the model actually ships with.
    return REMITokenizer(grid_size=32, velocity_levels=8)


def pytest_collection_modifyitems(config, items):
    """`@pytest.mark.music21` 的用例在无 music21 环境自动 skip。

    这样 CI 的 contracts job（裸 Python，不装 music21）能跑纯 Python 用例，
    而 full job（装了 music21）会正常执行全部。
    """
    import importlib.util

    have_music21 = importlib.util.find_spec("music21") is not None
    if have_music21:
        return
    skip = pytest.mark.skip(reason="music21 not installed (bare-Python run)")
    for item in items:
        if "music21" in item.keywords:
            item.add_marker(skip)
