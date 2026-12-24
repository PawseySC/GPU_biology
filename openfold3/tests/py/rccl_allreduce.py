#!/usr/bin/env python3
"""RCCL sanity check across GPUs. Launch with:

  torchrun --standalone --nproc_per_node=N rccl_allreduce.py

Checks all_reduce, broadcast and all_gather results, that every rank sits on a
different physical GPU, and reports all_reduce bus bandwidth (informational).
"""
import os
import sys
import time

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    failures = []

    def check(ok, name, detail=""):
        if rank == 0:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
        if not ok:
            failures.append(name)

    props = torch.cuda.get_device_properties(local)
    ident = (local, getattr(props, "pci_bus_id", None), props.name)
    idents = [None] * world
    dist.all_gather_object(idents, ident)
    if rank == 0:
        for r, i in enumerate(idents):
            print(f"[INFO] rank {r}: cuda:{i[0]} pci_bus_id={i[1]} {i[2]}")
    buses = [i[1] for i in idents if i[1] is not None]
    unique = len(set(buses)) == len(buses) if buses else len({i[0] for i in idents}) == world
    check(unique, "each rank uses a distinct GPU")

    x = torch.full((1024,), float(rank + 1), device=dev)
    dist.all_reduce(x)
    expected = world * (world + 1) / 2
    check(bool((x == expected).all()), "all_reduce(sum)", f"expected {expected}, got {x[0].item()}")

    b = torch.full((16,), float(rank), device=dev)
    dist.broadcast(b, src=0)
    check(bool((b == 0).all()), "broadcast from rank 0")

    mine = torch.tensor([rank], device=dev)
    gathered = [torch.zeros_like(mine) for _ in range(world)]
    dist.all_gather(gathered, mine)
    check([int(g.item()) for g in gathered] == list(range(world)), "all_gather rank ids")

    nbytes = 256 * 2**20
    big = torch.ones(nbytes // 4, device=dev)
    for _ in range(2):
        dist.all_reduce(big)
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    iters = 5
    for _ in range(iters):
        dist.all_reduce(big)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    if rank == 0:
        busbw = 2 * (world - 1) / world * nbytes / dt / 1e9
        print(f"[INFO] all_reduce 256 MiB: {dt * 1e3:.1f} ms, bus bandwidth {busbw:.1f} GB/s")

    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        print(f"RESULT: {'FAIL' if failures else 'PASS'} (world size {world})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
