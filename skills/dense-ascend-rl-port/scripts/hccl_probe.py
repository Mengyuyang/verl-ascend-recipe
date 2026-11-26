"""Check forward/backward on one NPU or all-reduce in a torchrun HCCL group."""
import json
import os

import torch


def main():
    import torch_npu  # register the NPU device
    import torch.distributed as dist

    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank >= torch.npu.device_count():
        raise ValueError("local rank has no visible NPU")
    torch.npu.set_device(local_rank)
    device = f"npu:{local_rank}"
    x = torch.tensor([2.], device=device, requires_grad=True)
    x.square().sum().backward()
    torch.npu.synchronize()
    if x.grad.item() != 4:
        raise ValueError("device backward mismatch")
    if world == 1:
        print(json.dumps(dict(world=1, backward=True)))
        return
    dist.init_process_group("hccl")
    try:
        rank = dist.get_rank()
        value = torch.tensor([rank + 1.], device=device)
        dist.all_reduce(value)
        torch.npu.synchronize()
        expected = world * (world + 1) // 2
        if value.item() != expected:
            raise ValueError(f"rank {rank} expected {expected}, got {value.item()}")
        print(json.dumps(dict(rank=rank, world=world, backward=True, sum=expected)))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
