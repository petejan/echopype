"""Helpers for channel-free EK80 Beam_group partitioning (issue #1721).

This module is intentionally independent of the parser's internal layout.
The caller supplies one PingRecord for each received ping.
"""
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Iterable


def canonical_number(value: Any) -> str:
    """Normalize numeric metadata without arbitrary tolerance-based grouping."""
    if value is None:
        return ""
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError("Configuration values must be finite")
    return str(number.normalize())


@dataclass(frozen=True)
class BeamGroupKey:
    channel_id: str
    waveform_mode: str
    frequency_start: str
    frequency_end: str
    pulse_duration: str
    sample_interval: str
    sample_type: str
    beam_count: int

    @classmethod
    def create(cls, *, channel_id, waveform_mode, frequency_start,
               frequency_end, pulse_duration, sample_interval,
               sample_type, beam_count):
        if not channel_id or not waveform_mode or not sample_type:
            raise ValueError("Missing channel, waveform, or sample type")
        if int(beam_count) < 1:
            raise ValueError("beam_count must be positive")
        return cls(str(channel_id), str(waveform_mode),
                   canonical_number(frequency_start),
                   canonical_number(frequency_end),
                   canonical_number(pulse_duration),
                   canonical_number(sample_interval),
                   str(sample_type), int(beam_count))


@dataclass
class PingRecord:
    key: BeamGroupKey
    ping_time: Any
    samples: Any


def partition_pings(records: Iterable[PingRecord]):
    """Return insertion-ordered Beam_group name -> (key, records).

    The same configuration reuses its original group even when interleaved.
    """
    partitions = defaultdict(list)
    for record in records:
        partitions[record.key].append(record)
    return {
        f"Beam_group{idx}": (key, pings)
        for idx, (key, pings) in enumerate(partitions.items(), start=1)
    }


def build_power_dataset(key: BeamGroupKey, pings):
    """Build channel-free power samples; pad range only within the group.

    This reference implementation handles scalar power samples. Complex and
    split-beam data need dedicated builders in SetGroupsEK80.
    """
    import numpy as np
    import xarray as xr

    if key.sample_type != "power" or key.beam_count != 1:
        raise ValueError("Only single-beam power samples supported by this builder")
    if not pings:
        raise ValueError("Cannot build an empty Beam_group")
    lengths = [len(p.samples) for p in pings]
    data = np.full((len(pings), max(lengths)), np.nan, dtype=float)
    for i, ping in enumerate(pings):
        data[i, :lengths[i]] = np.asarray(ping.samples, dtype=float)
    return xr.Dataset(
        {"backscatter_r": (("ping_time", "range_sample"), data)},
        coords={
            "ping_time": [p.ping_time for p in pings],
            "range_sample": np.arange(data.shape[1]),
            "channel": key.channel_id,
            "sample_interval": float(key.sample_interval),
            "waveform_mode": key.waveform_mode,
        },
    )
