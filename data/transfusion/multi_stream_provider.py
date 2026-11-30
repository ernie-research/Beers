"""多流 Energon 数据 Provider：每个模态独立 pipeline，调度器按比例轮转输出。"""

import logging
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from glob import glob
from typing import Any, Callable, Dict, Optional, Tuple

import torch

from megatron.bridge.data.energon.base_energon_datamodule import (
    EnergonMultiModalDataModule,
)
from megatron.bridge.data.utils import DatasetBuildContext, DatasetProvider

logger = logging.getLogger(__name__)


def _data_parallel_topology() -> Tuple[int, int]:
    """Return the current DP rank and world size without requiring initialized MCore."""
    import megatron.core.parallel_state as parallel_state

    if not parallel_state.is_initialized():
        return 0, 1
    return (
        parallel_state.get_data_parallel_rank(),
        parallel_state.get_data_parallel_world_size(),
    )


def _positive_float_env(name: str, default: float) -> float:
    """Read a positive float without making data-loader startup fragile."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using %.1f", name, raw, default)
        return default
    if not math.isfinite(value) or value <= 0:
        logger.warning("Ignoring non-positive %s=%r; using %.1f", name, raw, default)
        return default
    return value


def _positive_int_env(name: str, default: int) -> int:
    """Read a positive integer environment override."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using %d", name, raw, default)
        return default
    if value <= 0:
        logger.warning("Ignoring non-positive %s=%r; using %d", name, raw, default)
        return default
    return value


def _allocate_stream_workers(
    streams: Dict[str, Any], schedule: Dict[str, int], total_workers: int
) -> Dict[str, int]:
    """Split one per-rank worker budget across streams by schedule weight."""
    stream_names = list(streams)
    if not stream_names:
        raise ValueError("At least one data stream is required")
    if set(stream_names) != set(schedule):
        missing = sorted(set(stream_names) - set(schedule))
        extra = sorted(set(schedule) - set(stream_names))
        raise ValueError(
            f"data_streams and batch_schedule must have identical keys; "
            f"missing_schedule={missing}, unknown_schedule={extra}"
        )
    if isinstance(total_workers, bool) or not isinstance(total_workers, int):
        raise ValueError(f"num_workers must be an integer, got {total_workers!r}")
    if total_workers < len(stream_names):
        raise ValueError(
            f"num_workers={total_workers} must be at least the number of streams "
            f"({len(stream_names)}) so every stream has a worker"
        )
    if any(
        isinstance(schedule[name], bool)
        or not isinstance(schedule[name], (int, float))
        or schedule[name] <= 0
        for name in stream_names
    ):
        raise ValueError(f"All batch_schedule weights must be positive: {schedule}")

    weight_sum = sum(schedule[name] for name in stream_names)
    ideal = {
        name: total_workers * schedule[name] / weight_sum for name in stream_names
    }
    allocation = {name: max(1, int(ideal[name])) for name in stream_names}
    stream_order = {name: index for index, name in enumerate(stream_names)}

    while sum(allocation.values()) > total_workers:
        candidates = [name for name in stream_names if allocation[name] > 1]
        if not candidates:
            raise ValueError("Unable to allocate at least one worker per stream")
        selected = max(
            candidates,
            key=lambda name: (
                allocation[name] - ideal[name],
                -schedule[name],
                -stream_order[name],
            ),
        )
        allocation[selected] -= 1

    while sum(allocation.values()) < total_workers:
        selected = max(
            stream_names,
            key=lambda name: (
                ideal[name] - allocation[name],
                schedule[name],
                -stream_order[name],
            ),
        )
        allocation[selected] += 1

    return allocation


class ScheduledDataloader:
    """包装多条 EnergonDataloader，按 deficit 确定性调度。"""

    def __init__(
        self,
        streams: Dict[str, Any],
        schedule: Dict[str, int],
        rank_offset: int = 0,
        strict: bool = True,
    ):
        """初始化调度器。

        Args:
            streams: {modality_name: EnergonDataloader} 各模态的独立 dataloader
            schedule: {modality_name: weight} 各模态的目标比例
            rank_offset: 当前 rank 的调度偏移步数，使各 rank 覆盖周期的不同位置
            strict: True 时任一流超时/结束即报错；False 时允许有限次恢复重试，
                但不会无限期用其他流替代故障流
        """
        self.streams = streams
        total = sum(schedule.values())
        self.weights = {n: w / total for n, w in schedule.items()}
        self.deficit = {n: 0.0 for n in schedule}
        self.step = 0
        self.counts: Dict[str, int] = defaultdict(int)
        self.strict = strict
        self._exhausted_streams: set[str] = set()
        # A restored worker-backed stream can transiently return no samples
        # while its iterator is rebuilt.  Do not permanently remove it from
        # the schedule after that first empty cycle.
        self._stream_failure_retries: Dict[str, int] = defaultdict(int)
        self._max_empty_stream_retries = _positive_int_env(
            "CHEERS_STREAM_EMPTY_RETRIES", 3
        )
        self._timeout_cooldown_until: Dict[str, float] = {}
        self._timeout_cooldown_seconds = _positive_float_env(
            "CHEERS_STREAM_TIMEOUT_COOLDOWN_SECONDS", 60.0
        )
        self._slow_wait_seconds = _positive_float_env(
            "CHEERS_SLOW_DATA_WAIT_SECONDS", 10.0
        )
        self._slow_wait_log_interval_seconds = _positive_float_env(
            "CHEERS_SLOW_DATA_LOG_INTERVAL_SECONDS", 60.0
        )
        self._last_slow_wait_log: Dict[str, float] = defaultdict(
            lambda: float("-inf")
        )

        # 按 rank 偏移 deficit 状态，使各 rank 错开调度相位
        for _ in range(rank_offset):
            for name, w in self.weights.items():
                self.deficit[name] += w
            selected = max(self.deficit, key=lambda n: self.deficit[n])
            self.deficit[selected] -= 1.0

    def __iter__(self):
        """返回自身作为迭代器。"""
        return self

    def __next__(self):
        """按 deficit 调度返回下一个 batch。"""
        for name, w in self.weights.items():
            self.deficit[name] += w

        now = time.monotonic()
        candidates = [
            name
            for name in sorted(self.deficit, key=lambda n: -self.deficit[n])
            if name not in self._exhausted_streams
            and self._timeout_cooldown_until.get(name, float("-inf")) <= now
        ]
        if not candidates:
            active_streams = [
                name for name in self.streams if name not in self._exhausted_streams
            ]
            if active_streams:
                cooldowns = {
                    name: max(
                        0.0,
                        self._timeout_cooldown_until.get(name, now) - now,
                    )
                    for name in active_streams
                }
                raise RuntimeError(
                    "[MultiStream] all active streams are in timeout cooldown; "
                    f"cooldowns={cooldowns}, scheduler_step={self.step}, "
                    f"rank={os.getenv('RANK', 'unknown')}"
                )
            raise StopIteration

        recoverable_failures = []
        for name in candidates:
            wait_started = time.monotonic()
            try:
                batch = next(self.streams[name])
            except StopIteration as error:
                message = (
                    f"[MultiStream] stream exhausted: stream={name}, "
                    f"scheduler_step={self.step}, rank={os.getenv('RANK', 'unknown')}, "
                    f"local_rank={os.getenv('LOCAL_RANK', 'unknown')}"
                )
                if self.strict:
                    raise RuntimeError(message) from error
                self._stream_failure_retries[name] += 1
                retries = self._stream_failure_retries[name]
                if retries >= self._max_empty_stream_retries:
                    raise RuntimeError(
                        f"{message}; stream stayed empty for {retries} consecutive "
                        "cycles. Refusing to continue without a configured modality "
                        "because that would change the training objective."
                    ) from error

                # Keep the accumulated scheduler deficit and leave the stream
                # eligible on the next scheduler call. The Energon wrapper has
                # already rebuilt its iterator. A different ready stream may
                # provide this call while the empty stream gets another chance.
                recoverable_failures.append(
                    f"{name}: empty cycle ({retries}/{self._max_empty_stream_retries})"
                )
                logger.warning(
                    "%s; retrying stream (%d/%d)",
                    message,
                    retries,
                    self._max_empty_stream_retries,
                )
                continue
            except TimeoutError as error:
                message = self._handle_stream_timeout(name, error, cooldown=self.strict)
                if self.strict:
                    raise RuntimeError(message) from error
                self._stream_failure_retries[name] += 1
                retries = self._stream_failure_retries[name]
                if retries >= self._max_empty_stream_retries:
                    raise RuntimeError(
                        f"{message}; stream timed out {retries} consecutive times. "
                        "Refusing to continue without a configured modality because "
                        "that would change the training objective."
                    ) from error
                recoverable_failures.append(f"{name}: timeout")
                logger.warning(
                    "%s; retrying stream (%d/%d)",
                    message,
                    retries,
                    self._max_empty_stream_retries,
                )
                continue
            except RuntimeError as error:
                if not _is_dataloader_timeout(error):
                    raise
                message = self._handle_stream_timeout(name, error, cooldown=self.strict)
                if self.strict:
                    raise RuntimeError(message) from error
                self._stream_failure_retries[name] += 1
                retries = self._stream_failure_retries[name]
                if retries >= self._max_empty_stream_retries:
                    raise RuntimeError(
                        f"{message}; stream timed out {retries} consecutive times. "
                        "Refusing to continue without a configured modality because "
                        "that would change the training objective."
                    ) from error
                recoverable_failures.append(f"{name}: timeout")
                logger.warning(
                    "%s; retrying stream (%d/%d)",
                    message,
                    retries,
                    self._max_empty_stream_retries,
                )
                continue

            wait_seconds = time.monotonic() - wait_started
            if (
                wait_seconds >= self._slow_wait_seconds
                and wait_started - self._last_slow_wait_log[name]
                >= self._slow_wait_log_interval_seconds
            ):
                self._last_slow_wait_log[name] = wait_started
                logger.warning(
                    "[MultiStream] slow data wait: stream=%s wait=%.2fs "
                    "scheduler_step=%d rank=%s local_rank=%s",
                    name,
                    wait_seconds,
                    self.step,
                    os.getenv("RANK", "unknown"),
                    os.getenv("LOCAL_RANK", "unknown"),
                )
            # A failed candidate keeps its accumulated deficit. Only a batch
            # that will actually be consumed earns this scheduler slot.
            self.deficit[name] -= 1.0
            self._timeout_cooldown_until.pop(name, None)
            self._stream_failure_retries.pop(name, None)
            self.step += 1
            self.counts[name] += 1
            if self.step % 100 == 0:
                total = self.step
                ratios = {
                    name: f"{self.counts.get(name, 0)}/{total}"
                    f"({self.counts.get(name, 0) / total * 100:.1f}%)"
                    for name in self.weights
                }
                logger.info(
                    "[MultiStream] step %d, modality ratios=%s, exhausted=%s",
                    total,
                    ratios,
                    sorted(self._exhausted_streams),
                )
            return batch

        raise RuntimeError(
            "[MultiStream] no stream produced a batch after recoverable failures: "
            f"failures={recoverable_failures}, scheduler_step={self.step}, "
            f"rank={os.getenv('RANK', 'unknown')}"
        )

    def _handle_stream_timeout(
        self, name: str, error: BaseException, *, cooldown: bool = True
    ) -> str:
        if cooldown:
            self._timeout_cooldown_until[name] = (
                time.monotonic() + self._timeout_cooldown_seconds
            )
        return (
            f"[MultiStream] data timeout: stream={name}, error={error}, "
            f"cooldown={self._timeout_cooldown_seconds if cooldown else 0.0:.1f}s, "
            f"scheduler_step={self.step}, rank={os.getenv('RANK', 'unknown')}, "
            f"local_rank={os.getenv('LOCAL_RANK', 'unknown')}"
        )

    def save_state(self):
        """保存所有子流状态和调度器状态。"""
        dp_rank, dp_world_size = _data_parallel_topology()
        stream_states = {}
        unavailable_streams = self._exhausted_streams | set(
            self._timeout_cooldown_until
        )
        any_rank_unavailable = bool(unavailable_streams)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            import megatron.core.parallel_state as parallel_state

            unavailable_flag = torch.tensor(
                int(any_rank_unavailable),
                dtype=torch.int32,
                device=torch.cuda.current_device(),
            )
            torch.distributed.all_reduce(
                unavailable_flag,
                op=torch.distributed.ReduceOp.MAX,
                group=parallel_state.get_data_parallel_group(),
            )
            any_rank_unavailable = bool(unavailable_flag.item())
        if any_rank_unavailable:
            # Publishing a checkpoint with a missing child-stream state makes
            # the new tracker point at a checkpoint that exact resume must
            # reject.  Abort this save before Megatron publishes its tracker;
            # the previous complete checkpoint remains the recovery point.
            raise RuntimeError(
                "[MultiStream] refusing to save a non-restorable dataloader "
                "checkpoint because at least one DP rank has unavailable "
                f"streams; local_unavailable={sorted(unavailable_streams)}"
            )
        for name, stream in self.streams.items():
            stream_states[name] = stream.save_state()
        return {
            # Current saves only contain restoreable sample keys.  The marker
            # lets restore_state skip the expensive compatibility walk through
            # every nested packing/shuffle buffer; unmarked legacy states still
            # take the defensive validation path below.
            "state_format_version": 2,
            "stream_states": stream_states,
            "deficit": dict(self.deficit),
            "step": self.step,
            "counts": dict(self.counts),
            "exhausted_streams": sorted(self._exhausted_streams),
            "data_parallel_topology": {
                "rank": dp_rank,
                "world_size": dp_world_size,
            },
        }

    def restore_state(self, state_dict: dict) -> None:
        """从保存的状态恢复调度器和所有子流。

        必须在训练第一次 next() 调用之前执行（build_datasets 阶段）。
        子流的 EnergonDataloader 内部 cyclic_iter generator 在首次 next() 前
        不会触发 dataloader.__iter__()，因此此时调用 restore_state_rank() 安全。

        新 checkpoint 会完整保存 shuffle/packing buffer 的 restore key，并原样恢复。
        旧 checkpoint 可能包含 None restore key；这类状态无法精确重建，
        必须显式拒绝恢复，不能把它伪装成精确续训。
        """
        stream_states = state_dict.get("stream_states")
        if not isinstance(stream_states, dict):
            raise RuntimeError(
                "[MultiStream] checkpoint stream set does not match the current "
                f"configuration: saved={sorted(stream_states or {})}, "
                f"current={sorted(self.streams)}"
            )
        missing_streams = set(self.streams) - set(stream_states)
        if missing_streams:
            raise RuntimeError(
                "[MultiStream] checkpoint stream set does not match the current "
                f"configuration: saved={sorted(stream_states)}, "
                f"current={sorted(self.streams)}, missing={sorted(missing_streams)}"
            )
        # Checkpoints written before zero-weight streams were omitted contain
        # state for inactive streams.  They cannot affect the current schedule,
        # so discard only those extra entries while retaining strict validation
        # for every stream that is actually active now.
        extra_streams = set(stream_states) - set(self.streams)
        if extra_streams:
            logger.info(
                "[MultiStream] ignoring checkpoint state for inactive streams: %s",
                sorted(extra_streams),
            )
            stream_states = {
                name: stream_states[name] for name in self.streams
            }
        unavailable = [name for name, stream_state in stream_states.items() if stream_state is None]
        if unavailable:
            raise RuntimeError(
                "[MultiStream] checkpoint has no restorable state for streams: "
                f"{unavailable}"
            )

        saved_deficit = state_dict.get("deficit", {})
        self.deficit = {
            name: saved_deficit[name]
            for name in self.streams
            if name in saved_deficit
        }
        if len(self.deficit) != len(self.streams):
            raise RuntimeError(
                "[MultiStream] checkpoint scheduler state is missing active streams: "
                f"saved={sorted(saved_deficit)}, current={sorted(self.streams)}"
            )
        self.step = state_dict["step"]
        self.counts = defaultdict(int, state_dict["counts"])
        logger.info(
            "[MultiStream] scheduler state restored: step=%d counts=%s",
            self.step,
            dict(self.counts),
        )
        restored_exhausted = set(state_dict.get("exhausted_streams", []))
        if self.strict:
            if restored_exhausted:
                raise RuntimeError(
                    "[MultiStream] checkpoint contains unavailable streams and "
                    f"cannot be restored in strict mode: {sorted(restored_exhausted)}"
                )
            self._exhausted_streams = restored_exhausted
        else:
            # Current saves refuse unavailable streams.  Any marker here is
            # therefore from an older/hand-edited checkpoint and must not
            # silently disable a modality forever after restart.
            self._exhausted_streams.clear()
            self._stream_failure_retries.clear()
            if restored_exhausted:
                logger.warning(
                    "[MultiStream] ignoring legacy exhausted stream markers on "
                    "relaxed resume: %s",
                    sorted(restored_exhausted),
                )
        self._timeout_cooldown_until.clear()
        validate_buffer_keys = state_dict.get("state_format_version", 0) < 2
        for name, stream_state in stream_states.items():
            if validate_buffer_keys:
                cleared_samples = _clear_unrestorable_buffer_states(stream_state)
                if cleared_samples:
                    raise RuntimeError(
                        f"[MultiStream] 流 '{name}' 的 checkpoint 含 "
                        f"{cleared_samples} 个不可恢复的 buffer 样本；"
                        "精确续训被拒绝"
                    )
            # streams[name] 是 EnergonDataloader；_dataloader 是 SavableDataLoader
            self.streams[name]._dataloader.restore_state_rank(stream_state)
            logger.info(f"[MultiStream] 流 '{name}' 状态已恢复")


def _is_dataloader_timeout(error: RuntimeError) -> bool:
    """Match only the timeout raised by torch DataLoader, not arbitrary worker errors."""
    return "dataloader timed out after" in str(error).lower()


def _clear_unrestorable_buffer_states(obj: Any, depth: int = 0) -> int:
    """递归清空旧 checkpoint 中含 None restore key 的 buffer。

    新代码生成的 buffer key 均有效，本函数不会修改它们。返回被清空的样本数，
    供恢复日志区分完整恢复与旧格式降级恢复。

    pre_packing_buffer.buffer[i] 与 pre_packing_lengths[i] 是配对结构，
    必须同步清空：单独清空 buffer 而保留 lengths 会导致 next_final_pack()
    以空 buffer 取切片得到空 pack，触发 final_packer([]) 崩溃（IndexError）。
    """
    if depth > 20 or obj is None:
        return 0

    cleared_samples = 0

    # 检测 PackingDatasetMergedState（同时持有 pre_packing_buffer + pre_packing_lengths）
    pb = getattr(obj, "pre_packing_buffer", None)
    pl = getattr(obj, "pre_packing_lengths", None)
    if (
        pb is not None
        and type(pb).__name__ == "SampleBufferMergedState"
        and hasattr(pb, "buffer")
        and isinstance(pl, list)
    ):
        for i, worker_buf in enumerate(pb.buffer):
            if any(key is None for key in worker_buf):
                cleared_samples += len(worker_buf)
                pb.buffer[i] = []
                if i < len(pl):
                    pl[i] = []
        # 继续递归其他字段（如 reading_buffer），跳过已处理的 pb/pl
        for v in vars(obj).values():
            if v is not pb and v is not pl:
                cleared_samples += _clear_unrestorable_buffer_states(
                    v, depth + 1
                )
        return cleared_samples

    type_name = type(obj).__name__
    if type_name == "SampleBufferMergedState" and hasattr(obj, "buffer"):
        for i, worker_buf in enumerate(obj.buffer):
            if any(key is None for key in worker_buf):
                cleared_samples += len(worker_buf)
                obj.buffer[i] = []
        return cleared_samples
    if hasattr(obj, "__dict__"):
        for v in obj.__dict__.values():
            cleared_samples += _clear_unrestorable_buffer_states(v, depth + 1)
    elif isinstance(obj, dict):
        for value in obj.values():
            cleared_samples += _clear_unrestorable_buffer_states(
                value, depth + 1
            )
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            cleared_samples += _clear_unrestorable_buffer_states(
                item, depth + 1
            )

    return cleared_samples


def _drop_pending_dataloader_state(
    obj: Any, depth: int = 0, _dropped_workers: Optional[set[int]] = None
) -> int:
    """Drop samples buffered at checkpoint time while keeping source position.

    Energon checkpoints contain both the state of the underlying source and
    restore keys for samples already pulled into shuffle/packing buffers.  The
    latter can be stale after a restart (for example when the shuffle buffer
    size changed), and a MapDataset generator can also point into a partially
    encoded sample.  Clearing these pending objects keeps the source RNG and
    position.  Worker offsets are reset only when a pending object was removed,
    because the source state is already past those discarded samples.

    The state classes are dataclasses from Energon, but using their class names
    keeps this helper compatible with minor Energon releases without importing
    private implementation classes.
    """
    if obj is None or depth > 24:
        return 0

    if _dropped_workers is None:
        _dropped_workers = set()

    type_name = type(obj).__name__
    dropped = 0

    if type_name == "SampleBufferMergedState" and hasattr(obj, "buffer"):
        buffers = getattr(obj, "buffer")
        if isinstance(buffers, list):
            for worker_id, worker_buffer in enumerate(buffers):
                if isinstance(worker_buffer, (list, tuple)):
                    dropped += len(worker_buffer)
                    if worker_buffer:
                        _dropped_workers.add(worker_id)
            obj.buffer = [[] for _ in buffers]
        return dropped

    if type_name == "PackingMergedState":
        lengths = getattr(obj, "pre_packing_lengths", None)
        if isinstance(lengths, list):
            for worker_id, worker_lengths in enumerate(lengths):
                if isinstance(worker_lengths, (list, tuple)):
                    dropped += len(worker_lengths)
                    if worker_lengths:
                        _dropped_workers.add(worker_id)
            obj.pre_packing_lengths = [[] for _ in lengths]

    # A MapDataset/BatchDataset generator state means a worker was inside an
    # encoded sample when the checkpoint was captured.  Do not replay its
    # partial generator output on resume.
    if type_name in {"MapGeneratorMergedState", "BatchGeneratorMergedState"}:
        keys = getattr(obj, "generator_sample_keys", None)
        offsets = getattr(obj, "generator_offsets", None)
        if isinstance(keys, list):
            for worker_id, key in enumerate(keys):
                if key is not None:
                    dropped += 1
                    _dropped_workers.add(worker_id)
            obj.generator_sample_keys = [None for _ in keys]
        if isinstance(offsets, list):
            for worker_id, offset in enumerate(offsets):
                if offset is not None:
                    _dropped_workers.add(worker_id)
            obj.generator_offsets = [None for _ in offsets]

    # A nested BlendDataset can remember that one of its inputs reached the
    # end. Training streams are built with repeat=True, so this flag is stale
    # after a drop_pending restart and must not disable an input forever.
    if type_name == "BlendDatasetMergedState":
        exhausted = getattr(obj, "exhausted", None)
        if isinstance(exhausted, list):
            for worker_id, flags in enumerate(exhausted):
                if isinstance(flags, (list, tuple)):
                    if any(flags):
                        _dropped_workers.add(worker_id)
                    exhausted[worker_id] = [False for _ in flags]

    # SavableDataLoader stores an older dataset checkpoint plus an offset used
    # to replay outputs up to the main process' latest consumed sample. Once a
    # worker's pending buffer/generator is discarded, the nested source state is
    # already past those objects; replaying the old offset would skip additional
    # fresh outputs. Reset only affected workers. Unaffected workers retain exact
    # replay semantics.
    if type_name == "SavableDatasetMergedCheckpoint":
        for field_name, value in vars(obj).items():
            if field_name != "offset":
                dropped += _drop_pending_dataloader_state(
                    value, depth + 1, _dropped_workers
                )
        offsets = getattr(obj, "offset", None)
        if isinstance(offsets, list):
            obj.offset = [
                0 if worker_id in _dropped_workers else offset
                for worker_id, offset in enumerate(offsets)
            ]
        return dropped

    if hasattr(obj, "__dict__"):
        for value in vars(obj).values():
            # Walk nested state objects as well.  In particular,
            # ShuffleBufferMergedState stores its SampleBufferMergedState in a
            # field named ``buffer``; skipping that field leaves stale pending
            # samples in place and defeats drop_pending resume.
            dropped += _drop_pending_dataloader_state(
                value, depth + 1, _dropped_workers
            )
    elif isinstance(obj, dict):
        for value in obj.values():
            dropped += _drop_pending_dataloader_state(
                value, depth + 1, _dropped_workers
            )
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            dropped += _drop_pending_dataloader_state(
                value, depth + 1, _dropped_workers
            )

    return dropped


@dataclass(kw_only=True)
class MultiStreamEnergonProvider(DatasetProvider):
    """多流 Energon Provider：每个模态一条独立 pipeline，调度器统一输出。"""

    streams: Dict[str, str]
    schedule: Dict[str, int]
    seq_length: int
    micro_batch_size: int = 1
    global_batch_size: int = 32
    # Total worker budget per training rank, shared across all streams.
    num_workers: int = 8
    packing_buffer_size: Optional[int] = None
    # shuffle 缓冲区大小(每 worker)。调小可缩短启动预热、减小早期吞吐波动，
    # 代价是 shuffle 随机性略降。有效随机窗口 ≈ num_workers * shuffle_buffer_size。
    shuffle_buffer_size: int = 100
    task_encoder_factory: Callable = None
    dataloader_save: Optional[str] = None
    # exact: replay all saved buffers; drop_pending: keep source position but
    # discard buffered/partially encoded samples; fresh: ignore data state.
    dataloader_resume_mode: str = "exact"
    # Bounds one next() call on a worker-backed stream. This is intentionally
    # longer than per-image read retries because packing may skip many samples.
    dataloader_timeout_seconds: Optional[float] = 300.0
    batch_schedule_strict: bool = True
    dataloader_type: str = "external"

    def build_datasets(
        self, context: DatasetBuildContext
    ) -> Tuple[Any, Optional[Any], Optional[Any]]:
        """构建多条独立 Energon pipeline 并包装为 ScheduledDataloader。"""
        import megatron.core.parallel_state as parallel_state

        if set(self.streams) != set(self.schedule):
            missing = sorted(set(self.streams) - set(self.schedule))
            extra = sorted(set(self.schedule) - set(self.streams))
            raise ValueError(
                "data_streams and batch_schedule must have identical keys; "
                f"missing_schedule={missing}, unknown_streams={extra}"
            )
        schedule_sum = sum(self.schedule.values())
        if schedule_sum != self.global_batch_size:
            raise ValueError(
                f"batch_schedule 权重之和 ({schedule_sum}) "
                f"必须等于 global_batch_size ({self.global_batch_size})"
            )

        # A zero-weight stream is intentionally disabled.  Keeping it in the
        # provider would still build its dataset and worker pool, so generation-
        # only stages would pay startup and shared-filesystem costs for text and
        # understanding pipelines that can never produce a batch.
        active_streams = {
            name: path for name, path in self.streams.items() if self.schedule[name] > 0
        }
        active_schedule = {
            name: weight for name, weight in self.schedule.items() if weight > 0
        }
        if not active_streams:
            raise ValueError("batch_schedule must enable at least one data stream")
        disabled_streams = sorted(set(self.streams) - set(active_streams))
        if disabled_streams:
            logger.info(
                "[MultiStream] skipping zero-weight streams during dataloader build: %s",
                disabled_streams,
            )
        workers_by_stream = _allocate_stream_workers(
            active_streams, active_schedule, self.num_workers
        )
        logger.info(
            "[MultiStream] worker budget per rank: total=%d allocation=%s",
            self.num_workers,
            workers_by_stream,
        )

        train_loaders = {}
        for name, path in active_streams.items():
            task_encoder = self.task_encoder_factory(stream_name=name)
            # 子流不传 dataloader_save：续训状态由顶层 ScheduledDataloader 统一管理，
            # 避免 EnergonMultiModalDataModule._maybe_restore_dataloader_state 因找不到
            # 各子目录的 tracker file 而产生误导性日志或错误恢复行为。
            module = EnergonMultiModalDataModule(
                path=path,
                tokenizer=None,
                image_processor=None,
                seq_length=self.seq_length,
                micro_batch_size=self.micro_batch_size,
                global_batch_size=self.global_batch_size,
                num_workers=workers_by_stream[name],
                packing_buffer_size=self.packing_buffer_size,
                shuffle_buffer_size=self.shuffle_buffer_size,
                task_encoder=task_encoder,
                dataloader_save=None,
                dataloader_timeout_seconds=self.dataloader_timeout_seconds,
            )
            train_loaders[name] = module.train_dataloader()
            logger.info(
                f"[MultiStream] 流 '{name}' 初始化完成, path={path}"
            )

        # 计算 rank 偏移，使各 rank 覆盖调度周期的不同区段
        dp_rank = 0
        steps_per_iter = self.global_batch_size // self.micro_batch_size
        steps_per_rank = steps_per_iter
        if parallel_state.is_initialized():
            dp_rank = parallel_state.get_data_parallel_rank()
            dp_world = parallel_state.get_data_parallel_world_size()
            steps_per_rank = steps_per_iter // dp_world

        # 用户配置 schedule sum = gbs，内部除以 mbs 得到 scheduler 实际周期
        mbs = self.micro_batch_size
        # 每个 scheduler step 产出 mbs 条 packed seq，所以周期 = sum/mbs
        scaled_schedule = {}
        for name, w in active_schedule.items():
            if w % mbs != 0:
                logger.warning(
                    f"batch_schedule['{name}']={w} 不能被 "
                    f"micro_batch_size={mbs} 整除，"
                    f"每 iter 比例会有轻微波动"
                )
            scaled_schedule[name] = w / mbs

        rank_offset = dp_rank * steps_per_rank

        composite = ScheduledDataloader(
            train_loaders,
            scaled_schedule,
            rank_offset=rank_offset,
            strict=self.batch_schedule_strict,
        )
        logger.info(
            f"[MultiStream] 调度器就绪, "
            f"流: {list(active_streams.keys())}, "
            f"用户配比: {self.schedule}, "
            f"实际调度周期: {scaled_schedule} (mbs={mbs}), "
            f"strict={self.batch_schedule_strict}, "
            f"timeout={self.dataloader_timeout_seconds}s"
        )

        # 续训恢复：与单流模式相同的 tracker + 状态文件逻辑
        _maybe_restore_scheduled_dataloader(
            composite,
            self.dataloader_save,
            resume_mode=self.dataloader_resume_mode,
        )

        return (composite, None, None)


def _maybe_restore_scheduled_dataloader(
    loader: ScheduledDataloader,
    dataloader_save: Optional[str],
    resume_mode: str = "exact",
) -> None:
    """从 checkpoint 恢复 ScheduledDataloader 状态（对齐单流续训行为）。

    与单流的 _maybe_restore_dataloader_state 逻辑完全相同：
    读取 {dataloader_save}/latest_checkpointed_iteration.txt 确定 iter，
    再加载对应的 train_dataloader_dprank{rank}.pt。

    必须在训练循环第一次调用 next() 之前执行，此时各子流
    EnergonDataloader 内的 cyclic_iter generator 尚未触发
    dataloader.__iter__()，restore_state_rank() 可以安全调用。
    """
    if resume_mode not in {"exact", "drop_pending", "fresh"}:
        raise ValueError(
            "dataloader_resume_mode must be one of 'exact', 'drop_pending', "
            f"or 'fresh'; got {resume_mode!r}"
        )
    if not dataloader_save:
        return

    bridge_tracker = os.path.join(dataloader_save, "latest_train_state.pt")
    legacy_tracker = os.path.join(dataloader_save, "latest_checkpointed_iteration.txt")
    iteration = None
    if os.path.isfile(bridge_tracker):
        try:
            tracker_state = torch.load(
                bridge_tracker, map_location="cpu", weights_only=False
            )
            iteration = int(tracker_state["step"])
        except Exception as error:
            raise RuntimeError(
                f"[MultiStream] 无法读取 checkpoint tracker {bridge_tracker}: {error}"
            ) from error
    if os.path.isfile(legacy_tracker):
        try:
            with open(legacy_tracker) as tracker_file:
                legacy_iteration = int(tracker_file.read().strip())
        except (OSError, ValueError) as error:
            raise RuntimeError(
                f"[MultiStream] 无法读取 checkpoint tracker {legacy_tracker}: {error}"
            ) from error
        if iteration is not None and iteration != legacy_iteration:
            logger.warning(
                "[MultiStream] legacy tracker=%d differs from authoritative "
                "latest_train_state.pt=%d; using Bridge tracker",
                legacy_iteration,
                iteration,
            )
        else:
            iteration = legacy_iteration
    if iteration is None:
        logger.info(
            f"[MultiStream] 未找到 checkpoint tracker in {dataloader_save}，从头开始"
        )
        return

    dp_rank, current_dp_world_size = _data_parallel_topology()
    iter_dir = os.path.join(dataloader_save, f"iter_{iteration:07d}")
    rank_files = glob(os.path.join(iter_dir, "train_dataloader_dprank*.pt"))
    saved_dataloader_dp = len(rank_files)
    if resume_mode == "fresh":
        logger.warning(
            "[MultiStream] dataloader_resume_mode=fresh: ignoring saved "
            "data state from iter=%d",
            iteration,
        )
        return
    if saved_dataloader_dp != current_dp_world_size:
        message = (
            "[MultiStream] DataLoader DP topology changed or is incomplete "
            f"(saved_state_files={saved_dataloader_dp}, "
            f"current_world_size={current_dp_world_size})"
        )
        if resume_mode == "exact":
            raise RuntimeError(message + "; exact Energon state resharding is unsupported")
        logger.warning(
            "%s; dataloader_resume_mode=%s will start a fresh data stream",
            message,
            resume_mode,
        )
        return

    state_file = os.path.join(
        iter_dir,
        f"train_dataloader_dprank{dp_rank:03d}.pt",
    )

    if not os.path.isfile(state_file):
        raise RuntimeError(
            f"[MultiStream] checkpoint tracker points to {iteration}, but data state "
            f"is missing: {state_file}"
        )

    try:
        state_dict = torch.load(state_file, map_location="cpu", weights_only=False)
        loader_state = state_dict["dataloader_state_dict"]
        saved_topology = loader_state.get("data_parallel_topology")
        saved_dp_rank = None
        saved_dp_world_size = None
        topology_source = "checkpoint metadata"
        if isinstance(saved_topology, dict):
            saved_dp_rank = saved_topology.get("rank")
            saved_dp_world_size = saved_topology.get("world_size")
        else:
            # Legacy checkpoints did not store topology. On the shared
            # checkpoint filesystem, one state file exists per saved DP rank.
            legacy_rank_files = glob(
                os.path.join(
                    os.path.dirname(state_file),
                    "train_dataloader_dprank*.pt",
                )
            )
            if legacy_rank_files:
                saved_dp_world_size = len(legacy_rank_files)
                saved_dp_rank = dp_rank
                topology_source = "legacy dprank file count"

        if (
            saved_dp_world_size is not None
            and int(saved_dp_world_size) != current_dp_world_size
        ):
            message = (
                "[MultiStream] DataLoader DP topology changed "
                f"({topology_source}: saved_world_size={saved_dp_world_size}, "
                f"current_world_size={current_dp_world_size})"
            )
            if resume_mode == "exact":
                raise RuntimeError(message + "; exact Energon state resharding is unsupported")
            logger.warning(
                "%s; dataloader_resume_mode=%s will start a fresh data stream",
                message,
                resume_mode,
            )
            return
        if saved_dp_rank is not None and int(saved_dp_rank) != dp_rank:
            message = (
                "[MultiStream] DataLoader state rank mismatch: "
                f"saved_rank={saved_dp_rank}, current_rank={dp_rank}"
            )
            if resume_mode == "exact":
                raise RuntimeError(message)
            logger.warning(
                "%s; dataloader_resume_mode=%s will start a fresh data stream",
                message,
                resume_mode,
            )
            return

        stream_states = loader_state.get("stream_states", {})
        incompatible_workers = {}
        for name, stream_state in stream_states.items():
            if name not in loader.streams or stream_state is None:
                continue
            merged_state = getattr(stream_state, "dataset_state", None)
            saved_offsets = getattr(merged_state, "offset", None)
            if not isinstance(saved_offsets, list):
                continue
            saved_workers = len(saved_offsets)
            current_workers = loader.streams[name]._dataloader.worker_config.num_workers
            if saved_workers != current_workers:
                incompatible_workers[name] = {
                    "saved": saved_workers,
                    "current": current_workers,
                }
        if incompatible_workers:
            message = (
                "[MultiStream] DataLoader worker allocation changed; exact "
                f"state restore is unsupported: {incompatible_workers}"
            )
            if resume_mode == "exact":
                raise RuntimeError(message)
            logger.warning(
                "%s; dataloader_resume_mode=%s will start a fresh data stream",
                message,
                resume_mode,
            )
            return

        if resume_mode == "drop_pending":
            # Process each child loader independently so a pending sample in
            # one modality cannot reset the worker offsets of another
            # modality's checkpoint state.
            stream_states = (
                loader_state.get("stream_states")
                if isinstance(loader_state, dict)
                else None
            )
            if isinstance(stream_states, dict):
                dropped = sum(
                    _drop_pending_dataloader_state(stream_state)
                    for stream_state in stream_states.values()
                )
            else:
                dropped = _drop_pending_dataloader_state(loader_state)
            logger.warning(
                "[MultiStream] drop_pending resume: discarded %d buffered/generated "
                "data items from iter=%d; continuing with fresh samples",
                dropped,
                iteration,
            )

        loader.restore_state(loader_state)
        logger.info(
            f"[MultiStream] 续训恢复成功: iter={iteration}, "
            f"dp_rank={dp_rank}, mode={resume_mode}, file={state_file}"
        )
    except Exception as error:
        raise RuntimeError(
            f"[MultiStream] checkpoint data state restore failed: {error}"
        ) from error
