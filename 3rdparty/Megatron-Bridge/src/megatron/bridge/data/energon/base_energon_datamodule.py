# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import math
import os
from glob import glob
from typing import Any, Literal, Optional

import torch
from megatron.core import parallel_state
from megatron.energon import WorkerConfig, get_savable_loader, get_train_dataset


logger = logging.getLogger(__name__)


class EnergonMultiModalDataModule:
    """
    A DataModule for handling multimodal datasets with images and text.

    This data module is designed to work with multimodal datasets that involve both images and text.
    It provides a seamless interface to load training and validation data, manage batching, and handle
    the state of the data pipeline across training epochs. The module integrates with the Megatron-Energon
    framework for efficient data handling in large-scale distributed training.

    Attributes:
    path (str): Path to the energon dataset.
    tokenizer (Tokenizer): The tokenizer used for processing text.
    image_processor (ImageProcessor): The image processor used for preprocessing images.
    seq_length (int): The maximum sequence length for tokenized text.
    micro_batch_size (int): The batch size for training and validation.
    num_workers (int): Number of workers for data loading.
    pin_memory (bool): Whether to pin memory in the DataLoader.
    multimodal_sample_config (MultiModalSampleConfig): Configuration object for multimodal samples.
    task_encoder (MultiModalTaskEncoder): Encoder responsible for encoding and batching samples.
    init_global_step (int): The initial global step for the trainer, used for resuming training.
    train_dataloader_object (Optional): The DataLoader object for training data.
    val_dataloader_object (Optional): The DataLoader object for validation data.
    """

    def __init__(
        self,
        path: str,
        tokenizer,
        image_processor,
        seq_length: int = 2048,
        micro_batch_size: int = 1,
        global_batch_size: int = 1,
        num_workers: int = 1,
        num_val_workers: int | None = None,
        pin_memory: bool = True,
        shuffle_buffer_size: int = 100,
        max_samples_per_sequence: int | None = None,
        multimodal_sample_config: Optional[Any] = None,
        task_encoder: Optional[Any] = None,
        decoder_seq_length: Optional[int] = None,
        packing_buffer_size: Optional[int] = None,
        validation_task_encoder: Optional[Any] = None,
        dataloader_save: Optional[str] = None,
        dataloader_timeout_seconds: Optional[float] = None,
        dataloader_resume_mode: str = "exact",
        **kwargs,
    ) -> None:
        """
        Initialize the EnergonMultiModalDataModule.

        Parameters:
        path (str): Path to the dataset.
        tokenizer (Tokenizer): The tokenizer used for processing text.
        image_processor (ImageProcessor): The image processor used for preprocessing images.
        seq_length (int, optional): The maximum sequence length for tokenized text. Defaults to 2048.
        micro_batch_size (int, optional): The batch size for training and validation. Defaults to 1.
        num_workers (int, optional): Number of workers for data loading. Defaults to 1.
        num_val_workers (int, optional): Number of workers for validation data loading. Defaults to num_workers.
        pin_memory (bool, optional): Whether to pin memory in the DataLoader. Defaults to True.
        multimodal_sample_config (MultiModalSampleConfig, optional): Configuration object for multimodal samples.
        Defaults to MultiModalSampleConfig().
        shuffle_buffer_size (int, optional): Size of the shuffle buffer. Defaults to 100.
        max_samples_per_sequence (int, optional): Maximum number of samples per sequence to load from memory.
        Defaults to None (loads the whole tar file at once).
        task_encoder (MultiModalTaskEncoder, optional): Encoder responsible for encoding and batching samples.
        If not provided, a default (MultimodalTaskEncoder) encoder will be created. Defaults to None.
        decoder_seq_length (int, optional): The max sequence length for the decoder. Used in encoder-decoder models
        packing_buffer_size (int, optional): Size of the packing buffer for batched samples. Defaults to None.
        validation_task_encoder (MultiModalTaskEncoder, optional): Encoder responsible for encoding
        and batching samples for validation. Defaults to None and will be the same as task_encoder.
        dataloader_timeout_seconds (float, optional): Maximum wait for one worker-backed batch.
        Defaults to None, which leaves the torch DataLoader timeout disabled.
        **kwargs: Additional keyword arguments. Will be passed to get_train_dataset() of Energon
        """

        super().__init__()
        self.path = path
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.seq_length = seq_length
        self.decoder_seq_length = decoder_seq_length
        self.micro_batch_size = micro_batch_size
        self.global_batch_size = global_batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.multimodal_sample_config = multimodal_sample_config
        self.shuffle_buffer_size = shuffle_buffer_size
        self.max_samples_per_sequence = max_samples_per_sequence
        self.task_encoder = task_encoder
        self.init_global_step = 0
        self.train_dataloader_object = None
        self.val_dataloader_object = None
        self.packing_buffer_size = packing_buffer_size
        self.validation_task_encoder = validation_task_encoder or self.task_encoder
        self.num_val_workers = num_val_workers or self.num_workers
        self.dataloader_save = dataloader_save
        if dataloader_resume_mode not in {"exact", "drop_pending", "fresh"}:
            raise ValueError(
                "dataloader_resume_mode must be one of 'exact', "
                f"'drop_pending', or 'fresh'; got {dataloader_resume_mode!r}"
            )
        self.dataloader_resume_mode = dataloader_resume_mode
        if dataloader_timeout_seconds is not None:
            if (
                isinstance(dataloader_timeout_seconds, bool)
                or not isinstance(dataloader_timeout_seconds, (int, float))
                or not math.isfinite(float(dataloader_timeout_seconds))
                or dataloader_timeout_seconds <= 0
            ):
                raise ValueError(
                    "dataloader_timeout_seconds must be a finite positive number or None"
                )
            dataloader_timeout_seconds = float(dataloader_timeout_seconds)
        self.dataloader_timeout_seconds = dataloader_timeout_seconds
        self.kwargs = kwargs

    def datasets_provider(self, worker_config, split: Literal["train", "val"] = "val"):
        """
        Provide the dataset for training or validation.

        This method retrieves the dataset for the specified split (either 'train' or 'val') and configures
        it according to the worker configuration.

        Parameters:
        worker_config: Configuration for the data loader workers.
        split (Literal['train', 'val'], optional): The data split to retrieve ('train' or 'val'). Defaults to 'val'.

        Returns:
        Dataset: The dataset configured for the specified split.
        """

        if split not in {"train", "val"}:
            raise ValueError("Invalid value for split. Allowed values are 'train' or 'val'.")

        if split == "train":
            task_encoder = self.task_encoder
        else:
            task_encoder = self.validation_task_encoder

        _dataset = get_train_dataset(
            self.path,
            batch_size=self.micro_batch_size,
            task_encoder=task_encoder,
            worker_config=worker_config,
            packing_buffer_size=self.packing_buffer_size,
            split_part=split,
            shuffle_buffer_size=self.shuffle_buffer_size,
            max_samples_per_sequence=self.max_samples_per_sequence,
            **self.kwargs,
        )

        return _dataset

    def build(self):
        return self.train_dataloader(), self.val_dataloader()

    def train_dataloader(self) -> Any:
        """
        Initialize and return the training DataLoader.

        Returns:
        TRAIN_DATALOADERS: The DataLoader for the training dataset.
        """

        logger.info(f"Multimodal train dataloader initializing with init_global_step {self.init_global_step}")
        if self.train_dataloader_object:
            return self.train_dataloader_object
        if not parallel_state.is_initialized():
            logger.info(
                f"Muiltimodal data loader parallel state is not initialized,"
                f"using default worker config with no_workers {self.num_workers}"
            )
            worker_config = WorkerConfig.default_worker_config(self.num_workers)
        else:
            rank = parallel_state.get_data_parallel_rank()
            world_size = parallel_state.get_data_parallel_world_size()
            data_parallel_group = parallel_state.get_data_parallel_group()
            logger.info(
                f" Multimodal  train dataloader initializing with"
                f"rank {rank} world_size {world_size} data_parallel_group {data_parallel_group} ****** "
            )
            worker_config = WorkerConfig(
                rank=rank,
                world_size=world_size,
                num_workers=self.num_workers,
                data_parallel_group=data_parallel_group,
                worker_debug_path=None,
                worker_log_level=0,
            )
        train_dataset = self.datasets_provider(worker_config, split="train")
        energon_dataloader = get_savable_loader(train_dataset, worker_config=worker_config)
        if self.num_workers > 0 and self.dataloader_timeout_seconds is not None:
            # Energon does not expose torch DataLoader.timeout. Set it before
            # EnergonDataloader creates the persistent iterator so a dead worker
            # raises back to the multi-stream scheduler instead of waiting forever.
            energon_dataloader.timeout = self.dataloader_timeout_seconds

        # Restore dataloader state for resume training (before iter() is called)
        self._maybe_restore_dataloader_state(energon_dataloader)

        self.train_dataloader_object = energon_dataloader
        return EnergonDataloader(self.train_dataloader_object)

    def _maybe_restore_dataloader_state(self, savable_loader):
        """Restore dataloader state from checkpoint if dataloader_save is configured.

        Must be called BEFORE wrapping in EnergonDataloader (which calls iter()),
        because SavableDataLoader.restore_state_rank() requires iteration not started.
        """
        if not self.dataloader_save:
            return

        # Match Bridge's tracker precedence.  During an interrupted publish,
        # the legacy text tracker can lag behind latest_train_state.pt; using
        # different steps for model and data silently breaks exact resume.
        bridge_tracker = os.path.join(self.dataloader_save, "latest_train_state.pt")
        legacy_tracker = os.path.join(self.dataloader_save, "latest_checkpointed_iteration.txt")
        iteration = None
        if os.path.isfile(bridge_tracker):
            try:
                tracker_state = torch.load(
                    bridge_tracker, map_location="cpu", weights_only=False
                )
                iteration = int(tracker_state["step"])
            except Exception as error:
                raise RuntimeError(
                    f"Cannot read checkpoint tracker {bridge_tracker}: {error}"
                ) from error
        if os.path.isfile(legacy_tracker):
            try:
                with open(legacy_tracker, "r") as f:
                    legacy_iteration = int(f.read().strip())
            except (ValueError, OSError) as error:
                raise RuntimeError(
                    f"Cannot read checkpoint tracker {legacy_tracker}: {error}"
                ) from error
            if iteration is not None and iteration != legacy_iteration:
                logger.warning(
                    "Legacy tracker=%d differs from authoritative "
                    "latest_train_state.pt=%d; using Bridge tracker",
                    legacy_iteration,
                    iteration,
                )
            else:
                iteration = legacy_iteration
        if iteration is None:
            logger.info(
                f"No checkpoint tracker file found at {self.dataloader_save}, "
                "skipping dataloader state restore"
            )
            return

        iter_dir = os.path.join(self.dataloader_save, f"iter_{iteration:07d}")
        # Energon state is partitioned by DP rank and cannot be resharded: the
        # saved source offsets were generated with the old worker_config
        # world_size.  Model/optimizer checkpoints may still be reshardable, so
        # for non-exact modes we deliberately restart only the data stream.
        dp_rank = (
            parallel_state.get_data_parallel_rank()
            if parallel_state.is_initialized()
            else 0
        )
        current_dp_world_size = (
            parallel_state.get_data_parallel_world_size()
            if parallel_state.is_initialized()
            else 1
        )
        saved_dataloader_dp = len(
            glob(os.path.join(iter_dir, "train_dataloader_dprank*.pt"))
        )
        if self.dataloader_resume_mode == "fresh":
            logger.warning(
                "dataloader_resume_mode=fresh: ignoring saved data state "
                "from iteration %d",
                iteration,
            )
            return
        if saved_dataloader_dp != current_dp_world_size:
            message = (
                "DataLoader DP topology changed or is incomplete "
                f"(saved_state_files={saved_dataloader_dp}, "
                f"current_world_size={current_dp_world_size})"
            )
            if self.dataloader_resume_mode == "exact":
                raise RuntimeError(
                    message + "; exact Energon state resharding is unsupported"
                )
            logger.warning(
                "%s; dataloader_resume_mode=%s will start a fresh data stream",
                message,
                self.dataloader_resume_mode,
            )
            return

        # Construct the state file path (same convention as maybe_save_dataloader_state)
        state_file = os.path.join(iter_dir, f"train_dataloader_dprank{dp_rank:03d}.pt")

        if not os.path.isfile(state_file):
            raise RuntimeError(
                f"Checkpoint tracker points to iteration {iteration}, but "
                f"dataloader state is missing: {state_file}"
            )

        try:
            state_dict = torch.load(state_file, map_location="cpu")
            loader_state = state_dict["dataloader_state_dict"]
            if self.dataloader_resume_mode == "drop_pending":
                # Import lazily so the base Bridge module remains usable
                # without the project-specific multi-stream provider.
                from data.transfusion.multi_stream_provider import (
                    _drop_pending_dataloader_state,
                )

                dropped = _drop_pending_dataloader_state(loader_state)
                logger.warning(
                    "dataloader_resume_mode=drop_pending: discarded %d "
                    "buffered/generated data items from iter=%d",
                    dropped,
                    iteration,
                )
            savable_loader.restore_state_rank(loader_state)
            logger.info(
                f"Restored dataloader state from {state_file} "
                f"(iteration {iteration}, mode={self.dataloader_resume_mode})"
            )
        except Exception as error:
            raise RuntimeError(
                f"Failed to restore dataloader state from {state_file}: {error}"
            ) from error

    def val_dataloader(self):
        """
        Initialize and return the validation DataLoader.

        This method initializes the DataLoader for the validation dataset. It ensures that the parallel state
        is initialized correctly for distributed training and returns a configured DataLoader object.

        Returns:
        EVAL_DATALOADERS: The DataLoader for the validation dataset.
        """
        if self.val_dataloader_object:
            return self.val_dataloader_object

        if not parallel_state.is_initialized():
            logger.info(
                f"Muiltimodal val data loader parallel state is not initialized,"
                f"using default worker config with no_workers {self.num_workers}"
            )
            worker_config = WorkerConfig.default_worker_config(self.num_val_workers)
        else:
            rank = parallel_state.get_data_parallel_rank()
            world_size = parallel_state.get_data_parallel_world_size()
            data_parallel_group = parallel_state.get_data_parallel_group()

            logger.info(f"rank {rank} world_size {world_size} data_parallel_group {data_parallel_group}")
            worker_config = WorkerConfig(
                rank=rank,
                world_size=world_size,
                num_workers=self.num_workers,
                data_parallel_group=data_parallel_group,
                worker_debug_path=None,
                worker_log_level=0,
            )
        val_dataset = self.datasets_provider(worker_config, split="val")
        energon_loader = get_savable_loader(val_dataset, worker_config=worker_config)
        if self.num_val_workers > 0 and self.dataloader_timeout_seconds is not None:
            energon_loader.timeout = self.dataloader_timeout_seconds
        self.val_dataloader_object = energon_loader
        return EnergonDataloader(self.val_dataloader_object)

    def test_dataloader(self) -> None:
        """
        Return None as test dataset split does not exist.

        This method overrides the test_dataloader method and returns None since the test dataset split
        is not defined or used in this module.

        Returns:
        None
        """
        logger.warning("Multimodal dataloader test dataset split does not exist")
        return None


class EnergonDataloader:
    """A wrapper to use Megatron Energon dataloader with the Megatron-LM training loop."""

    def __init__(self, dataloader):
        self._dataloader = dataloader
        self._iter = iter(cyclic_iter(dataloader))

    def _restart_iterator(self) -> None:
        """Recreate a finished iterator after a transient empty read.

        A restored worker-backed loader can report ``StopIteration`` once while
        its internal iterator is being rebuilt.  ``cyclic_iter`` is a generator,
        so an exhausted instance cannot be resumed by calling ``next`` again.
        SavableDataLoader creates a new worker iterator after its previous one
        is marked finished; rebuild the wrapper around that iterator as well.
        """
        self._iter = iter(cyclic_iter(self._dataloader))

    def __next__(self):
        try:
            return self._iter.__next__()
        except StopIteration:
            # RepeatDataset-backed training streams are expected to be
            # indefinite.  A single empty cycle is therefore usually a
            # restart race rather than proof that the stream is exhausted.
            self._restart_iterator()
            try:
                return self._iter.__next__()
            except StopIteration:
                # Let the multi-stream scheduler decide whether this stream is
                # genuinely empty after its retry budget is exhausted.
                raise
        except RuntimeError as error:
            if "dataloader timed out after" in str(error).lower():
                # A propagated exception closes both cyclic_iter and Energon's
                # _epoch_iter generator. Recreate them so relaxed multi-stream
                # scheduling can retry this stream after its cooldown.
                if hasattr(self._dataloader, "_epoch_iterator"):
                    self._dataloader._epoch_iterator = None
                self._restart_iterator()
            raise

    def __iter__(self):
        return self._iter.__iter__()

    def save_state(self):
        return self._dataloader.save_state_rank()


def cyclic_iter(iter):
    """
    Create a cyclic iterator that loops over the given iterable indefinitely.

    Args:
        iter (iterable): The input iterable to cycle through.

    Yields:
        Any: The next item from the iterable, looping back to the start when exhausted.
    """
    while True:
        yielded = False
        for x in iter:
            yielded = True
            yield x
        if not yielded:
            # Avoid a tight main-process loop when a stream is empty (or all of
            # its samples are filtered). Multi-stream scheduling can then mark
            # this stream exhausted and continue according to strict mode.
            return
