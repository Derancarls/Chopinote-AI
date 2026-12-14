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
