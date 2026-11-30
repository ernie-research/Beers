"""One-shot per-image HiGate contribution monitor."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
from megatron.core import parallel_state


class HiGateMonitor:
    def __init__(self, enabled: bool = False, step: int = 1000, output_dir: Optional[str] = None):
        self.enabled = bool(enabled)
        self.step = int(step)
        self.output_dir = Path(output_dir).expanduser() if output_dir else None
        self._iteration: Optional[int] = None
        self._microbatch = 0
        self._records: list[dict[str, Any]] = []

    def begin_step(self, iteration: int) -> None:
        if self.enabled and (int(iteration) + 1) % self.step == 0:
            self._iteration = int(iteration)

    def active(self, iteration: Optional[int] = None) -> bool:
        return self.enabled and self._iteration is not None and (
            iteration is None or iteration == self._iteration
        )

    def record(self, low_info: torch.Tensor, hi_term: torch.Tensor,
               token_splits: Sequence[int], timesteps: torch.Tensor,
               sigmas: Optional[torch.Tensor], keep_mask: Optional[torch.Tensor]) -> None:
        if not self.active() or low_info.numel() == 0:
            return
        low = low_info.detach().float()
        hi = hi_term.detach().float()
        if low.shape != hi.shape or sum(map(int, token_splits)) != low.shape[0]:
            raise ValueError("HiGate monitor inputs do not match image token splits")
        ts = timesteps.detach().float().reshape(-1).cpu().tolist()
        ss = (sigmas.detach().float().reshape(-1).cpu().tolist()
              if sigmas is not None else [float(t) / 1000.0 for t in ts])
        if len(ts) != len(token_splits) or len(ss) != len(token_splits):
            raise ValueError("HiGate monitor timestep/image count mismatch")
        offset = 0
        for image_index, count_value in enumerate(token_splits):
            count = int(count_value)
            part_low, part_hi = low[offset:offset + count], hi[offset:offset + count]
            low_rms = float(part_low.square().mean().sqrt().cpu()) if count else 0.0
            hi_rms = float(part_hi.square().mean().sqrt().cpu()) if count else 0.0
            denom = low_rms + hi_rms
            kept = True if keep_mask is None else bool(keep_mask[offset, 0].detach().cpu())
            effective_hi = hi_rms if kept else 0.0
            effective_denom = low_rms + effective_hi
            self._records.append({
                "step": int(self._iteration) + 1, "microbatch": self._microbatch,
                "image_index": image_index, "t": float(ts[image_index]),
                "sigma": float(ss[image_index]), "token_count": count,
                "low_rms": low_rms, "g_hi_rms": hi_rms,
                "ratio": hi_rms / denom if denom else float("nan"),
                "kept": int(kept),
                "effective_ratio": effective_hi / effective_denom if effective_denom else float("nan"),
            })
            offset += count
        self._microbatch += 1

    def flush(self, iteration: Optional[int] = None) -> Optional[Path]:
        if not self.active(iteration):
            return None
        train_step = int(self._iteration) + 1
        records = [dict(record, global_rank=torch.distributed.get_rank())
                   for record in self._records]
        if torch.distributed.is_initialized():
            dp_group = parallel_state.get_data_parallel_group(with_context_parallel=True)
            dp_rank = parallel_state.get_data_parallel_rank(with_context_parallel=True)
            group_rank = torch.distributed.get_rank(group=dp_group)
            for record in records:
                record["dp_rank"] = dp_rank
            gathered = [None] * torch.distributed.get_world_size(group=dp_group)
            torch.distributed.all_gather_object(gathered, records, group=dp_group)
            records = [
                record
                for group_records in gathered
                for record in (group_records or [])
            ]
            is_writer = (
                group_rank == 0
                and parallel_state.get_tensor_model_parallel_rank() == 0
            )
        else:
            is_writer = True
        self._records.clear()
        self._iteration = None
        self._microbatch = 0
        if not is_writer or self.output_dir is None:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stem = self.output_dir / f"hi_gate_step_{train_step:06d}"
        fields = ["step", "global_rank", "dp_rank", "microbatch", "image_index", "t", "sigma",
                  "token_count", "low_rms", "g_hi_rms", "ratio", "kept", "effective_ratio"]
        with stem.with_suffix(".csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        self._plot(stem.with_suffix(".png"), records, train_step)
        return stem

    def _plot(self, path: Path, records, train_step: int) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        valid = [r for r in records if math.isfinite(r["ratio"])]
        fig, ax = plt.subplots(figsize=(8, 5))
        for kept, marker, label in ((1, "o", "kept"), (0, "x", "dropped")):
            rows = [r for r in valid if r["kept"] == kept]
            if rows:
                ax.scatter([r["t"] for r in rows], [r["ratio"] for r in rows], marker=marker, label=label)
        ax.set_xlabel("t")
        ax.set_ylabel("RMS(g * norm(hi)) / (RMS(g * norm(hi)) + RMS(lo))")
        ax.set_title(f"Hi Gate contribution at training step {train_step}")
        ax.set_ylim(0, 1)
        if valid:
            ax.legend()
        else:
            ax.text(.5, .5, "No valid image records", ha="center", va="center", transform=ax.transAxes)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)


_GLOBAL_MONITOR = HiGateMonitor()


def configure_monitor(enabled=False, step=1000, output_dir=None):
    global _GLOBAL_MONITOR
    _GLOBAL_MONITOR = HiGateMonitor(enabled=enabled, step=step, output_dir=output_dir)
    return _GLOBAL_MONITOR


def get_monitor():
    return _GLOBAL_MONITOR
