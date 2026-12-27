import numpy as np
from echopype.convert.ek80_beam_grouping import (
    BeamGroupKey, PingRecord, partition_pings, build_power_dataset,
)


def key(interval):
    return BeamGroupKey.create(channel_id="A", waveform_mode="CW",
        frequency_start=38000, frequency_end=38000,
        pulse_duration=0.001, sample_interval=interval,
        sample_type="power", beam_count=1)


def test_receive_interval_creates_new_group():
    a, b = key(0.000064), key(0.000128)
    records = [PingRecord(a, 1, [1, 2]), PingRecord(b, 2, [3]),
               PingRecord(a, 3, [4])]
    groups = partition_pings(records)
    assert list(groups) == ["Beam_group1", "Beam_group2"]
    assert [p.ping_time for p in groups["Beam_group1"][1]] == [1, 3]
    ds = build_power_dataset(*groups["Beam_group1"])
    assert "channel" not in ds.dims
    assert ds.coords["channel"].ndim == 0
    np.testing.assert_array_equal(ds.backscatter_r.values[0], [1, 2])
    assert np.isnan(ds.backscatter_r.values[1, 1])


def test_numeric_normalization():
    assert key(0.000064) == key("0.0000640")
