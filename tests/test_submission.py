import shutil

import pytest

from tabletop import verify
from tabletop.config import Settings


@pytest.mark.parametrize("filename", ["trials.csv", "summary.csv", "paired.csv"])
def test_changed_export_is_rejected(tmp_path, filename):
    directory = shutil.copytree(verify.EVIDENCE / "benchmark", tmp_path / "run")
    with (directory / filename).open("a") as output:
        output.write("extra,row\n")
    with pytest.raises(ValueError, match="Table differs"):
        verify.check_exports(directory)


def test_changed_checkpoint_is_fatal(monkeypatch):
    monkeypatch.setattr(verify, "check_installation", lambda: ["best.pt"])
    with pytest.raises(ValueError, match="mismatch"):
        verify.main()


@pytest.mark.parametrize("margin", [-0.001, 0.021, float("nan")])
def test_invalid_hand_clearance(margin):
    with pytest.raises(ValueError, match="hand-clearance"):
        Settings(hand_clearance_m=margin)
