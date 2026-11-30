from dataclasses import dataclass

import pytest

from data.transfusion.multi_stream_provider import (
    ScheduledDataloader,
    _drop_pending_dataloader_state,
)


class _SequenceStream:
    def __init__(self, values):
        self._values = iter(values)

    def __next__(self):
        value = next(self._values)
        if isinstance(value, BaseException):
            raise value
        return value


@dataclass
class SampleBufferMergedState:
    buffer: list


@dataclass
class ShuffleBufferMergedState:
    buffer: object


@dataclass
class MapGeneratorMergedState:
    dataset_state: object
    generator_sample_keys: list
    generator_offsets: list


@dataclass
class SavableDatasetMergedCheckpoint:
    dataset_state: object
    offset: list


def test_drop_pending_clears_nested_state_and_only_affected_worker_offset():
    checkpoint = SavableDatasetMergedCheckpoint(
        dataset_state=MapGeneratorMergedState(
            dataset_state=ShuffleBufferMergedState(
                buffer=SampleBufferMergedState(buffer=[["pending"], []])
            ),
            generator_sample_keys=["partial", None],
            generator_offsets=[1, None],
        ),
        offset=[7, 9],
    )

    dropped = _drop_pending_dataloader_state(checkpoint)

    assert dropped == 2
    assert checkpoint.dataset_state.dataset_state.buffer.buffer == [[], []]
    assert checkpoint.dataset_state.generator_sample_keys == [None, None]
    assert checkpoint.dataset_state.generator_offsets == [None, None]
    assert checkpoint.offset == [0, 9]


def test_transient_empty_stream_is_retried_without_being_disabled():
    loader = ScheduledDataloader(
        streams={
            "understanding": _SequenceStream([StopIteration(), "und"]),
            "generation": _SequenceStream(["gen"]),
        },
        schedule={"understanding": 1, "generation": 1},
        strict=False,
    )

    assert next(loader) == "gen"
    assert next(loader) == "und"
    assert loader._exhausted_streams == set()
    assert loader.counts == {"generation": 1, "understanding": 1}


def test_repeated_empty_stream_aborts_instead_of_changing_training_mix(monkeypatch):
    monkeypatch.setenv("CHEERS_STREAM_EMPTY_RETRIES", "2")
    loader = ScheduledDataloader(
        streams={
            "understanding": _SequenceStream([StopIteration(), StopIteration()]),
            "generation": _SequenceStream(["gen"]),
        },
        schedule={"understanding": 1, "generation": 1},
        strict=False,
    )

    assert next(loader) == "gen"
    with pytest.raises(RuntimeError, match="Refusing to continue without"):
        next(loader)

    assert loader._exhausted_streams == set()


def test_repeated_timeout_aborts_instead_of_starving_a_stream(monkeypatch):
    monkeypatch.setenv("CHEERS_STREAM_EMPTY_RETRIES", "2")
    loader = ScheduledDataloader(
        streams={
            "understanding": _SequenceStream(
                [RuntimeError("dataloader timed out after 1 seconds"),
                 RuntimeError("dataloader timed out after 1 seconds")]
            ),
            "generation": _SequenceStream(["gen", "gen", "gen"]),
        },
        schedule={"understanding": 1, "generation": 1},
        strict=False,
    )

    assert next(loader) == "gen"
    with pytest.raises(RuntimeError, match="stream timed out 2 consecutive times"):
        next(loader)
