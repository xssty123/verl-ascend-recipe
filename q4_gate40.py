from contextvars import ContextVar
depth_var = ContextVar("q4_depth")
import torch,os,json
from pathlib import Path

def recompute(q,k,v,raw_gate,beta,do,measured,depth):
    # Preserve the A5 VJP for Q/K/V and beta. Evaluate only the log-decay derivative
    # with the model's FP32 triangular solve for the same upstream derivative.
    from fsdp_turbo.models.qwen.qwen4_moe.modeling_qwen4_moe import torch_chunk_gated_delta_rule
    assert q.shape[0]==1 and raw_gate.dtype==torch.float32 and do.shape==v.shape
    with torch.enable_grad(),torch.autocast('npu',enabled=False):
        g=raw_gate.detach().requires_grad_(True)
        o,_=torch_chunk_gated_delta_rule(q.detach(),k.detach(),v.detach(),g=g,beta=beta.detach(),use_qk_l2norm_in_kernel=True)
        stable,=torch.autograd.grad(o,g,do.detach())
    return stable
