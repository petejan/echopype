"""Focused regression tests for arbitrary EK80 Beam_group inventory."""
import numpy as np
import pytest
import xarray as xr
from echopype.convert.api import _beam_group_paths


class FakeEchoData:
    def __init__(self, names):
        self.groups = {"Sonar": xr.Dataset(coords={"beam_group": names})}
        for name in names:
            self.groups[f"Sonar/{name}"] = xr.Dataset(
                {"backscatter_r": (("ping_time", "range_sample"), np.ones((2, 3)))},
                coords={"ping_time": [0, 1], "range_sample": [0, 1, 2], "channel": "A"},
            )

    def __getitem__(self, name):
        return self.groups.get(name)


def test_dynamic_groups_and_scalar_channel():
    ed = FakeEchoData([f"Beam_group{i}" for i in range(1, 6)])
    assert _beam_group_paths(ed) == [f"Sonar/Beam_group{i}" for i in range(1, 6)]
    assert "channel" not in ed["Sonar/Beam_group1"].dims


def test_missing_group_fails_before_write():
    ed = FakeEchoData(["Beam_group1", "Beam_group2"])
    del ed.groups["Sonar/Beam_group2"]
    with pytest.raises(ValueError, match="missing group"):
        _beam_group_paths(ed)


def test_duplicate_group_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        _beam_group_paths(FakeEchoData(["Beam_group1", "Beam_group1"]))
