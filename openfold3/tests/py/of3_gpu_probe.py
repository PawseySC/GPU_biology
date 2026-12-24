#!/usr/bin/env python3
"""Run `run_openfold` with a passive per-rank GPU probe. Run inside the container:

  OF3_PROBE_DIR=DIR python3 of3_gpu_probe.py predict --query-json ... [any run_openfold arguments]

The probe appends one read-only Lightning callback to the Trainer that OpenFold3
builds. Every rank writes JSON lines to DIR/rank<global rank>_pid<pid>.jsonl:

  start  world size, local/global rank, cluster environment, distributed backend,
         the device the model sits on and that GPU's identity (PCI address, UUID,
         ROCR/HIP_VISIBLE_DEVICES), hostname, pid
  batch  for every predict batch: query ids, seeds, padding flag, whether the model
         returned an output, the devices of the model, the input batch and the
         predicted coordinates, the peak GPU memory torch allocated during the
         batch, and the wall-clock window
  end    number of batches this rank saw

The callback does not change OpenFold3's computation. It only reads state, resets
the per-device peak-memory counter at batch start (OpenFold3 does not use it) and
synchronises the device at batch end. If the probe cannot be installed,
run_openfold still runs and multi_gpu_evidence.py reports INCONCLUSIVE.

Lightning's single-task launcher re-executes sys.argv[0] for ranks 1..N-1, so
spawned ranks run this wrapper too and also get the probe.
"""
import functools
import json
import os
import socket
import sys
import time
from pathlib import Path

TAG = "[of3_gpu_probe]"


def _flat(x):
    """Tensor / list / scalar -> flat Python list."""
    if x is None:
        return []
    if hasattr(x, "detach"):
        return x.detach().cpu().reshape(-1).tolist()
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            out.extend(_flat(v))
        return out
    return [x]


def _first_tensor_device(obj, depth=0):
    if hasattr(obj, "device") and hasattr(obj, "detach"):
        return str(obj.device)
    if depth > 3:
        return None
    if isinstance(obj, dict):
        items = obj.values()
    elif isinstance(obj, (list, tuple)):
        items = obj
    else:
        return None
    for v in items:
        d = _first_tensor_device(v, depth + 1)
        if d is not None:
            return d
    return None


def _output_device(outputs):
    """Device of the predicted coordinates (OpenFold3 predict_step returns (batch, outputs))."""
    if outputs is None:
        return None
    if isinstance(outputs, (list, tuple)) and len(outputs) == 2 and isinstance(outputs[1], dict):
        pos = outputs[1].get("atom_positions_predicted")
        if pos is not None and hasattr(pos, "device"):
            return str(pos.device)
        return _first_tensor_device(outputs[1])
    return _first_tensor_device(outputs)


def _visible(name):
    v = os.environ.get(name)
    return [s.strip() for s in v.split(",") if s.strip()] if v else None


def gpu_identity(device):
    import torch

    info = {"device": str(device), "type": device.type, "hostname": socket.gethostname()}
    for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        info[name] = os.environ.get(name)
    if device.type != "cuda":
        return info
    idx = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    info.update(index=idx, name=props.name, total_memory=int(props.total_memory),
                arch=getattr(props, "gcnArchName", None))
    pci = [getattr(props, a, None) for a in ("pci_domain_id", "pci_bus_id", "pci_device_id")]
    if all(isinstance(v, int) for v in pci):
        info["pci"] = "{:04x}:{:02x}:{:02x}".format(*pci)
    uuid = getattr(props, "uuid", None)
    if uuid is not None:
        info["uuid"] = str(uuid)
    # Logical index -> HIP/CUDA_VISIBLE_DEVICES entry -> ROCR_VISIBLE_DEVICES entry (node-level id)
    phys = str(idx)
    hip = _visible("HIP_VISIBLE_DEVICES") or _visible("CUDA_VISIBLE_DEVICES")
    if hip and idx < len(hip):
        phys = hip[idx]
    rocr = _visible("ROCR_VISIBLE_DEVICES")
    if rocr and phys.isdigit() and int(phys) < len(rocr):
        phys = rocr[int(phys)]
    info["node_gpu_id"] = phys if (hip or rocr) else None
    return info


def make_callback_class(pl):
    import torch

    class GpuProbe(pl.Callback):
        def __init__(self, out_dir):
            super().__init__()
            self.out_dir = Path(out_dir)
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.path = self.out_dir / f"pid{os.getpid()}.jsonl"
            self.rank = None
            self.n_batches = 0
            self.cur = None

        def _write(self, rec):
            rec.setdefault("rank", self.rank)
            rec.setdefault("pid", os.getpid())
            with open(self.path, "a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")

        def _safe(self, fn, *args):
            try:
                fn(*args)
            except Exception as exc:  # never break the prediction run
                try:
                    self._write({"event": "probe_error", "time": time.time(), "error": f"{type(exc).__name__}: {exc}"})
                except Exception:
                    pass

        def on_predict_start(self, trainer, pl_module):
            self._safe(self._start, trainer, pl_module)

        def _start(self, trainer, pl_module):
            self.rank = int(trainer.global_rank)
            self.path = self.out_dir / f"rank{self.rank}_pid{os.getpid()}.jsonl"
            dev = pl_module.device
            backend = None
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                backend = str(torch.distributed.get_backend())
            env = getattr(trainer.strategy, "cluster_environment", None)
            self._write({
                "event": "start",
                "time": time.time(),
                "world_size": int(trainer.world_size),
                "global_rank": self.rank,
                "local_rank": int(trainer.local_rank),
                "node_rank": int(trainer.node_rank),
                "num_devices": int(trainer.num_devices),
                "strategy": type(trainer.strategy).__name__,
                "cluster_environment": type(env).__name__ if env is not None else None,
                "dist_backend": backend,
                "gpu": gpu_identity(dev),
                "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_PROCID",
                                                          "SLURM_LOCALID", "SLURM_NTASKS", "SLURM_NTASKS_PER_NODE")},
            })

        def on_predict_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
            self._safe(self._batch_start, pl_module, batch, batch_idx)

        def _batch_start(self, pl_module, batch, batch_idx):
            dev = pl_module.device
            alloc0 = None
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
                alloc0 = int(torch.cuda.memory_allocated(dev))
            valid = _flat(batch.get("valid_sample"))
            self.cur = {
                "batch_idx": int(batch_idx),
                "query_ids": [str(q) for q in _flat(batch.get("query_id"))],
                "seeds": [int(s) for s in _flat(batch.get("seed"))],
                "repeated": bool(any(_flat(batch.get("repeated_sample")))),
                "valid": bool(all(valid)) if valid else None,
                "batch_device": _first_tensor_device(batch),
                "alloc_before_bytes": alloc0,
                "t_start": time.time(),
            }

        def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
            self._safe(self._batch_end, pl_module, outputs)

        def _batch_end(self, pl_module, outputs):
            dev = pl_module.device
            rec = {"event": "batch", **(self.cur or {})}
            peak = None
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                peak = int(torch.cuda.max_memory_allocated(dev))
            rec.update(
                t_end=time.time(),
                has_output=outputs is not None,
                model_device=str(dev),
                output_device=_output_device(outputs),
                peak_alloc_bytes=peak,
            )
            self.n_batches += 1
            self.cur = None
            self._write(rec)

        def on_predict_end(self, trainer, pl_module):
            self._safe(lambda: self._write({"event": "end", "time": time.time(), "n_batches": self.n_batches}))

    return GpuProbe


def install(probe_dir):
    import pytorch_lightning as pl

    if getattr(pl.Trainer.__init__, "_of3_gpu_probe", False):
        return
    probe_cls = make_callback_class(pl)
    original = pl.Trainer.__init__

    @functools.wraps(original)
    def patched(self, *args, **kwargs):
        cbs = kwargs.get("callbacks")
        if cbs is None:
            cbs = []
        elif isinstance(cbs, pl.Callback):
            cbs = [cbs]
        kwargs["callbacks"] = list(cbs) + [probe_cls(probe_dir)]
        return original(self, *args, **kwargs)

    patched._of3_gpu_probe = True
    pl.Trainer.__init__ = patched


def main():
    probe_dir = os.environ.get("OF3_PROBE_DIR")
    if probe_dir:
        try:
            install(probe_dir)
            print(f"{TAG} installed in pid {os.getpid()}, writing to {probe_dir}", file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"{TAG} WARNING: probe not installed ({type(exc).__name__}: {exc}); "
                  "the multi-GPU verdict will be INCONCLUSIVE", file=sys.stderr, flush=True)
    else:
        print(f"{TAG} OF3_PROBE_DIR not set; running without the probe", file=sys.stderr, flush=True)

    from openfold3.run_openfold import cli

    return cli(prog_name="run_openfold")


if __name__ == "__main__":
    sys.exit(main())
