"""Single unpadded Actor sequence. Compute discrete selections from its own hidden states."""
import torch
from types import SimpleNamespace

@torch.no_grad()
def select(indexer,x,rotary):
    from vllm_ascend.models.qwen4_exp.lightning_indexer import qsa_select_paged_tokens_lightning_v2
    from vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache import try_qsa_compress_groups_norm_rope_store
    from vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope import triton_qsa_rmsnorm_mrope
    t=len(x);dev=x.device;integer=dict(device=dev,dtype=torch.int32)
    assert x.ndim==2 and x.dtype==rotary.dtype==torch.bfloat16 and rotary.shape==(t,64)
    assert (indexer.token_budget,indexer.compress_ratio,indexer.index_head_dim,indexer.index_n_heads,indexer.index_kv_heads)==(2048,4,128,4,1)
    pos=torch.arange(t,**integer)
    d_n=min(t,2048);d_pos=pos[:d_n]
    groups=(d_pos[:,None]+1)//4;cols=torch.arange(512,**integer)[None,:]
    tail=groups*4+torch.arange(3,**integer)[None,:]
    dense=torch.cat([torch.where(cols<groups,cols,-1),torch.where(tail<=d_pos[:,None],tail,-1)],1).int()
    if t<=2048:
        return dense
    req=torch.zeros_like(pos);cu=torch.tensor([0,t],**integer)
    with torch.autocast('npu',enabled=False):
        qk=torch.nn.functional.linear(x,indexer.index_qk_proj.weight.bfloat16())
        q,k=qk.split([512,128],-1);k=k.view(t,1,128)
        n_sp=t-2048
        q_sp=triton_qsa_rmsnorm_mrope(q[2048:].view(n_sp,4,128).contiguous(),indexer.q_layernorm.weight.bfloat16(),rotary[2048:].contiguous(),indexer.q_layernorm.eps,[],64)
        # With one full prefill every group is local. The rotary table has already selected the three image axes.
        pages=(t+511)//512;table=torch.arange(pages,**integer).view(1,-1)
        slots=torch.where(pos%4==3,pos//4,-1).contiguous()
        cache=x.new_zeros((pages,128,1,128));scratch=x.new_zeros((1,4,1,128))
        xyz=pos.long().view(t,1,1).expand(-1,1,3).contiguous()
        ok=try_qsa_compress_groups_norm_rope_store(k,xyz,scratch,torch.zeros((1,1),**integer),req,cu,pos,slots,4,None,indexer.k_layernorm.weight.bfloat16(),rotary,cache,indexer.k_layernorm.eps)
        if not ok:raise RuntimeError('QSA compression rejected input')
        # Match vLLM decode layout (1 query token per request) so cann_ops_transformer.lightning_indexer
        # executes the identical decode kernel with 0.0 FP32 score discrepancy vs vLLM B=1..64.
        sp_meta=SimpleNamespace(
            seq_lens=torch.arange(2049,t+1,**integer),
            query_start_loc=torch.arange(n_sp+1,**integer),
            num_actual_tokens=n_sp,
            token_to_req=torch.arange(n_sp,**integer),
            logical_positions=pos[2048:].contiguous(),
            block_table=table.expand(n_sp,-1).contiguous(),
            slot_mapping=slots[2048:].contiguous(),
        )
        sparse=qsa_select_paged_tokens_lightning_v2(q_sp,cache,sp_meta,2048,4)[:,:515].contiguous()
        return torch.cat([dense,sparse],0).contiguous()
