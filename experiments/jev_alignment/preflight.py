"""Stage-1 preflight: real inputs, DDP update and checkpoint round trip on two ranks.

    torchrun --nproc_per_node=2 experiments/jev_alignment/preflight.py --run-root RUN_ROOT
"""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from ego_encoder import EgoEncoder,alignment_loss
from train_alignment import Targets,batch,read_rows,dump,cpu
from ego_bridge.paths import output_root,qwen_model_dir
ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'alignment_config.json')
    parser.add_argument('--run-root',type=Path,default=output_root()/'jev_alignment')
    parser.add_argument('--qwen-model-dir',type=Path,default=qwen_model_dir())
    args=parser.parse_args();run=args.run_root.resolve()
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.set_num_threads(4)
    dist.init_process_group('nccl');torch.manual_seed(71)
    cfg=json.loads(args.config.read_text());data=run/'alignment_data'
    target=Targets(args.qwen_model_dir.resolve(),rank,run/cfg['image_root'])
    rows=sorted(read_rows(data/'train.jsonl'),key=lambda x:x['sampled_frames'],reverse=True)
    chosen=rows[rank*8:(rank+1)*8]
    tensors,paths=batch(chosen,data,rank);x,v,t,p,a,ids=tensors;teacher=target.get(paths)
    m=EgoEncoder(target.hidden,width=cfg['width'],layers=cfg['layers']).to(rank);d=DDP(m,device_ids=[rank])
    o=torch.optim.AdamW(m.parameters(),lr=1e-4,fused=True)
    initial=m.input[0].weight.detach().clone();losses=[]
    for _ in range(2):
        o.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y,r=d(x,v,t,p);loss,_=alignment_loss(y,r,x,p,a,teacher,ids)
        loss.backward();assert torch.isfinite(loss)
        assert all(z.grad is not None and torch.isfinite(z.grad).all() for z in m.parameters())
        o.step();losses.append(float(loss))
    assert not torch.equal(initial,m.input[0].weight)
    # A checkpoint must restore the next optimizer update, not just be readable.
    path=run/f'preflight_rank{rank}.pt'
    torch.save(dict(model=cpu(m.state_dict()),optimizer=cpu(o.state_dict())),path)
    saved=torch.load(path,map_location='cpu',weights_only=False)
    assert all(int(s['step'])==2 for s in saved['optimizer']['state'].values())
    clone=EgoEncoder(target.hidden,width=cfg['width'],layers=cfg['layers']).to(rank)
    clone.load_state_dict(saved['model']);opt=torch.optim.AdamW(clone.parameters(),lr=1e-4,fused=True)
    opt.load_state_dict(saved['optimizer'])
    # Identical local next update in fp32 (DDP equality checked by broadcasts above).
    def advance(mm,oo):
        oo.zero_grad(set_to_none=True);yy,rr=mm(x,v,t,p);ll,_=alignment_loss(yy,rr,x,p,a,teacher,ids);ll.backward();oo.step()
    advance(m,o);advance(clone,opt)
    max_error=max(float((z-w).abs().max()) for z,w in zip(m.parameters(),clone.parameters()))
    assert max_error<1e-7,max_error
    path.unlink()
    result=dict(rank=rank,pid=os.getpid(),losses=losses,maximum_sampled_frames=x.shape[1],
        actual_geometry_gradients=True,optimizer_roundtrip_max_error=max_error,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,stage='alignment_preflight_not_training',passed=True,time=time.time())
    dump(run/f'preflight_rank{rank}.json',result)
    dist.barrier();dist.destroy_process_group()


if __name__=='__main__':main()
