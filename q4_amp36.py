"""Local NPU-only guards for FSDPTurbo chunk GDN. No change to global module registration."""
from functools import wraps, partial
import torch

autocast_custom_fwd = partial(torch.amp.custom_fwd, device_type='npu')
autocast_custom_bwd = partial(torch.amp.custom_bwd, device_type='npu')

def input_guard(func):
    @wraps(func)
    def guarded(ctx, *args, **kwargs):
        tensors = [x for x in (*args, *kwargs.values()) if torch.is_tensor(x)]
        if not tensors or tensors[0].device.type != 'npu' or any(x.device != tensors[0].device for x in tensors):
            raise ValueError('chunk GDN expects tensors on a single NPU')
        def contiguous(x):
            return x.contiguous() if torch.is_tensor(x) else x
        with torch.npu.device(tensors[0].device):
            return func(ctx, *(contiguous(x) for x in args), **{k: contiguous(v) for k, v in kwargs.items()})
    return guarded
