import torch
import torch.nn.functional as F

class Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,idx):
        from q4_order22 import _ordered_qsa_gbsa, _ordered_qsa_exact
        ctx.save_for_backward(q,k,v,idx)
        dev=q.device;t=len(q);pages=(t+127)//128
        table=torch.arange(pages,device=dev,dtype=torch.int32).view(1,-1)
        pos=torch.arange(t,device=dev,dtype=torch.int32)
        zeros=torch.zeros_like(pos)
        lens=torch.tensor([t],device=dev,dtype=torch.int32)
        def pad(z):return F.pad(z,(0,0,0,pages*128-t)).view(pages,128,1,256)
        kc=pad(k);vc=pad(v);out=torch.empty_like(q)
        with torch.autocast('npu',enabled=False):
            if t<=2048:
                _ordered_qsa_gbsa(q,kc,vc,idx,table,zeros,pos,lens,out)
            else:
                _ordered_qsa_gbsa(q[:2048],kc,vc,idx[:2048],table,zeros[:2048],pos[:2048],lens,out[:2048])
                _ordered_qsa_exact(q[2048:],kc,vc,idx[2048:],table,zeros[2048:],pos[2048:],lens,out[2048:])
        return out
    @staticmethod
    def backward(ctx,dy):
        q,k,v,idx=ctx.saved_tensors
        n,h,d=q.shape
        if n<=2048:
            # For n <= 2048 (QSA budget), every token attends to all causal positions 0..pos.
            with torch.enable_grad(),torch.autocast('npu',enabled=False):
                q_s=q.detach().transpose(0,1).unsqueeze(0).contiguous().requires_grad_(True)
                k_s=k.detach().view(1,1,n,d).expand(1,h,n,d).contiguous().requires_grad_(True)
                v_s=v.detach().view(1,1,n,d).expand(1,h,n,d).contiguous().requires_grad_(True)
                o_s=F.scaled_dot_product_attention(q_s,k_s,v_s,is_causal=True)
                dq_s,dk_s,dv_s=torch.autograd.grad(o_s,(q_s,k_s,v_s),dy.detach().transpose(0,1).unsqueeze(0).contiguous())
            return dq_s[0].transpose(0,1).contiguous().to(q.dtype),dk_s[0].sum(0).to(k.dtype),dv_s[0].sum(0).to(v.dtype),None
        with torch.autocast('npu',enabled=False):
            dev=q.device;scale=d**-0.5
            kf=k.float();vf=v.float();dk=torch.zeros_like(kf);dv=torch.zeros_like(vf);dq=torch.empty_like(q)
            off=torch.arange(4,device=dev);pos=torch.arange(n,device=dev)
            for lo in range(0,n,128):
                hi=min(n,lo+128);size=hi-lo
                ids=idx[lo:hi].long();group,tail=ids[:,:-3],ids[:,-3:]
                keys=torch.cat([(4*group.unsqueeze(-1)+off).flatten(1),tail],1)
                invalid=(keys<0)|(keys>pos[lo:hi,None]);keys=keys.masked_fill(invalid,n)
                mask=torch.zeros((size,n+1),device=dev,dtype=torch.int32).scatter_(1,keys,1)[:,:n].bool()
                x=q[lo:hi].float().reshape(-1,d);g=dy[lo:hi].float().reshape(-1,d)
                s=(x@kf.t()*scale).view(size,h,n).masked_fill(~mask[:,None],-torch.inf)
                p=s.softmax(-1).view(-1,n);dp=g@vf.t();ds=p*(dp-(dp*p).sum(-1,keepdim=True))*scale
                dq[lo:hi]=(ds@kf).view(size,h,d);dk.add_(ds.t()@x);dv.add_(p.t()@g)
        return dq,dk.to(k.dtype),dv.to(v.dtype),None
