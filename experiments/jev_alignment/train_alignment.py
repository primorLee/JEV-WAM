"""JEV stage 1: exact-time EGO to frozen Qwen3.5 vision-merger alignment.

No choice labels, B future, task names or candidate IDs are inputs.
This trains the EGO temporal encoder and projection, not the stage-2 decision LoRA.

The run root is the directory prepared by tools/build_jev_alignment_data.py
(alignment_data/, images_dataset/, dataset_verified.json). Launch with two ranks:

    torchrun --nproc_per_node=2 experiments/jev_alignment/train_alignment.py --config experiments/jev_alignment/alignment_config.json --run-root RUN_ROOT
"""
import argparse
from collections import OrderedDict
from contextlib import nullcontext
from datetime import timedelta
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from PIL import Image
from safetensors import safe_open
from ego_encoder import EgoEncoder,alignment_loss

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'src'))
from ego_bridge.paths import output_root,qwen_model_dir


def dump(p,x):
    tmp=p.with_suffix(p.suffix+'.writing')
    with tmp.open('w') as f:json.dump(x,f,indent=2);f.flush();os.fsync(f.fileno())
    tmp.replace(p)


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(8<<20),b''):h.update(x)
    return h.hexdigest()


def cpu(x):
    if torch.is_tensor(x):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu(v) for v in x)
    return x


def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch']);torch.cuda.set_rng_state(state['cuda'])


def read_rows(path):return [json.loads(s) for s in path.read_text().splitlines() if s]


class Targets:
    def __init__(self,root,device,image_root,cache_limit=20000):
        from transformers import AutoConfig,AutoImageProcessor
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
        cfg=AutoConfig.from_pretrained(root,local_files_only=True)
        cfg.vision_config._attn_implementation='sdpa'
        self.model=Qwen3_5VisionModel(cfg.vision_config).to(dtype=torch.bfloat16)
        if (root/'vision.safetensors').exists():
            with safe_open(root/'vision.safetensors',framework='pt',device='cpu') as stream:
                index={k:'vision.safetensors' for k in stream.keys()}
        else:index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
        names=[k for k in index if k.startswith('model.visual.')]
        assert names
        state={}
        for part in sorted(set(index[n] for n in names)):
            with safe_open(root/part,framework='pt',device='cpu') as stream:
                for n in names:
                    if index[n]==part:state[n.removeprefix('model.visual.')]=stream.get_tensor(n)
        self.model.load_state_dict(state,strict=True);del state
        self.model.requires_grad_(False);self.model.eval();self.model.to(device)
        self.processor=AutoImageProcessor.from_pretrained(root,local_files_only=True)
        self.hidden=cfg.text_config.hidden_size
        self.device=device;self.root=image_root;self.cache=OrderedDict();self.cache_limit=int(cache_limit)

    @torch.no_grad()
    def get(self,paths):
        if paths and isinstance(paths[0], (list, tuple)):
            if any(len(group) != 3 for group in paths):
                raise ValueError('Three synchronized anchor views required')
            features = self.get([p for group in paths for p in group])
            return features.reshape(len(paths), 3, self.hidden).mean(1)
        missing=list(dict.fromkeys(p for p in paths if p not in self.cache))
        for start in range(0,len(missing),16):
            group=missing[start:start+16]
            images=[]
            for p in group:
                with Image.open(self.root/p) as im:images.append(im.convert('RGB'))
            inputs=self.processor(images=images,return_tensors='pt',size={'shortest_edge':4096,'longest_edge':65536})
            pixels=inputs['pixel_values'].to(self.device,dtype=torch.bfloat16)
            grid=inputs['image_grid_thw'].to(self.device)
            features=self.model(pixels,grid_thw=grid).pooler_output
            sizes=(grid.prod(-1)//self.model.spatial_merge_size**2).tolist()
            for p,f in zip(group,features.split(sizes)):
                pooled=f.float().mean(0).cpu();assert pooled.shape==(self.hidden,) and torch.isfinite(pooled).all()
                self.cache[p]=pooled
        result=torch.stack([self.cache[p] for p in paths]).to(self.device)
        # Bounded cache: no dataset-sized persistent GPU allocation.
        while len(self.cache)>self.cache_limit:self.cache.popitem(last=False)
        return result


def batch(items,data,device):
    records=[]
    for row in items:
        with np.load(data/row['geometry_file'],allow_pickle=False) as f:records.append({k:f[k] for k in ('ict','valid','times')})
    length=max(len(x['times']) for x in records);n=len(items)
    x=torch.zeros(n,length,2,29);valid=torch.zeros(n,length,2,dtype=torch.bool)
    times=torch.zeros(n,length);pad=torch.ones(n,length,dtype=torch.bool)
    anchors=[];paths=[];identities=[]
    for i,(row,d) in enumerate(zip(items,records)):
        t=len(d['times']);x[i,:t]=torch.from_numpy(d['ict']);valid[i,:t]=torch.from_numpy(d['valid'])
        times[i,:t]=torch.from_numpy(d['times']);times[i,t:]=times[i,t-1];pad[i,:t]=False
        for a in row['anchors']:
            anchor_images = a.get('images', a['image'])
            anchors.append([i,a['time_index']]);paths.append(anchor_images)
            identity = '|'.join(anchor_images) if isinstance(anchor_images, list) else anchor_images
            identities.append(int(hashlib.sha256(identity.encode()).hexdigest()[:15],16))
    tensors=[x,valid,times,pad,torch.tensor(anchors),torch.tensor(identities,dtype=torch.long)]
    return [t.to(device) for t in tensors],paths


def verify_checkpoint(path,step,parameters):
    c=torch.load(path,map_location='cpu',weights_only=False)
    assert c['step']==step and len(c['rng'])==2 and len(c['optimizer']['state'])==parameters
    for state in c['optimizer']['state'].values():
        assert int(state['step'])==step
        assert all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v))
    assert all(torch.isfinite(t).all() for t in c['model'].values())
    return c


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--target-updates',type=int,help='Extend verified resume without resetting the original LR schedule')
    parser.add_argument('--resume-code-sha256',help='Audited previous trainer SHA, required for an explicit code migration')
    parser.add_argument('--run-root',type=Path,default=output_root()/'jev_alignment',
        help='Prepared alignment run (default: $EGO_OUTPUT_ROOT/jev_alignment)')
    parser.add_argument('--qwen-model-dir',type=Path,default=qwen_model_dir(),
        help='Local Qwen3.5-4B snapshot providing the frozen vision tower (default: $QWEN_MODEL_DIR)')
    parser.add_argument('--image-root',type=Path,help='Anchor images (default: RUN_ROOT/<config image_root>)')
    args=parser.parse_args();cfg=json.loads(Path(args.config).read_text())
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    if world!=2 or cfg['global_batch']!=cfg['micro_batch']*world*cfg['accumulation'] or cfg['global_batch']!=128:
        raise ValueError('The alignment recipe uses two ranks: micro_batch x 2 x accumulation = 128')
    torch.cuda.set_device(local);torch.set_num_threads(4)
    dist.init_process_group('nccl',timeout=timedelta(minutes=30))
    random.seed(cfg['seed']+rank);np.random.seed(cfg['seed']+rank);torch.manual_seed(cfg['seed']+rank)
    run=args.run_root.resolve()
    out=run/cfg['output'];data=run/'alignment_data';image_root=args.image_root or run/cfg['image_root']
    if rank==0:out.mkdir(parents=True,exist_ok=True)
    dist.barrier()
    assert not (out/'SAVE_AND_STOP').exists(), 'Resolve the existing stop request before verified resume'
    identity=dict(config_sha256=sha(Path(args.config)),dataset_inventory_sha256=sha(data/'inventory.json'),
                  base_manifest_sha256=sha(ROOT/'base_manifest.json'),code_sha256={p:sha(ROOT/p) for p in ('ego_encoder.py','train_alignment.py')})
    if (image_root/'file_inventory.json').exists():identity['image_inventory_sha256']=sha(image_root/'file_inventory.json')
    if (run/'compatibility_receipt.json').exists():identity['runtime_compatibility_sha256']=sha(run/'compatibility_receipt.json')
    if (run/'base_status.json').exists():assert json.loads((run/'base_status.json').read_text())['state']=='verified'
    assert json.loads((run/'dataset_verified.json').read_text())['inventory_sha256']==identity['dataset_inventory_sha256']
    train=read_rows(data/'train.jsonl')
    validation={s:read_rows(data/(s+'.jsonl')) for s in ('validation_seen','validation_unseen')}
    # Test files are neither loaded nor evaluated during fitting/model selection.
    teacher=Targets(args.qwen_model_dir.resolve(),local,image_root,cache_limit=cfg.get('teacher_cache_limit',20000))
    writer=None
    if rank==0:
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(out/'tensorboard'))
    model=EgoEncoder(teacher.hidden,width=cfg['width'],layers=cfg['layers']).to(local)
    ddp=DDP(model,device_ids=[local],find_unused_parameters=False)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=.01,fused=True)
    per_epoch=len(train)//cfg['global_batch'];assert per_epoch>0
    original_total=per_epoch*cfg['epochs'];total=args.target_updates or original_total
    assert total>=original_total and (args.resume or total==original_total), 'Extensions require a verified resume'
    warm=max(1,round(.03*original_total))
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:(s+1)/warm if s<warm else .1+.45*(1+math.cos(math.pi*min(1,(s-warm)/max(1,original_total-warm)))))
    step=0;start_epoch=0;start_group=0
    if args.resume:
        c=verify_checkpoint(out/'latest.pt',json.loads((out/'latest.json').read_text())['step'],len(list(model.parameters())))
        assert c['config']==cfg
        if c['identity']!=identity:
            previous=json.loads(json.dumps(identity))
            assert args.resume_code_sha256==c['identity']['code_sha256']['train_alignment.py']
            previous['code_sha256']['train_alignment.py']=args.resume_code_sha256
            assert previous==c['identity'], 'Only the explicitly audited trainer code may change'
        assert total>c['step'], 'Requested training target is already complete'
        model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);schedule.load_state_dict(c['scheduler'])
        step,start_epoch,start_group=c['step'],c['next_epoch'],c['next_group'];restore_rng(c['rng'][rank]);del c
    elif (out/'latest.json').exists():raise ValueError('Checkpoint exists; explicit verified resume required')
    dump(out/f'rank_{rank}.json',dict(pid=os.getpid(),parent=os.getppid(),rank=rank,device=local,
        gpu_name=torch.cuda.get_device_name(local),stage='ego_visual_alignment',trainable=sum(p.numel() for p in model.parameters()),
        language_lora_training=False,base='Qwen/Qwen3.5-4B',started_at=time.time(),identity=identity))

    def save(step,next_epoch,next_group):
        states=[None]*world;dist.all_gather_object(states,rng())
        if rank==0:
            with (out/'checkpoint.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                weights=cpu(model.state_dict())
                full=dict(schema='jev-ego-alignment-v1',stage='representation_alignment',step=step,
                    next_epoch=next_epoch,next_group=next_group,model=weights,optimizer=cpu(opt.state_dict()),
                    scheduler=schedule.state_dict(),rng=states,config=cfg,identity=identity,output_dim=teacher.hidden)
                wp=out/f'weights-{step:06d}.pt';torch.save({k:v for k,v in full.items() if k not in ('optimizer','scheduler','rng')},wp.with_suffix('.tmp'))
                wp.with_suffix('.tmp').replace(wp)
                torch.save(full,out/'latest.pt.tmp')
                verify_checkpoint(out/'latest.pt.tmp',step,len(list(model.parameters())))
                check=torch.load(wp,map_location='cpu',weights_only=False)
                assert all(torch.equal(check['model'][k],v) for k,v in weights.items())
                for p in [wp,out/'latest.pt.tmp']:
                    with p.open('rb') as f:os.fsync(f.fileno())
                (out/'latest.pt.tmp').replace(out/'latest.pt')
                meta=dict(step=step,updated_at=time.time(),complete=True,optimizer_states=len(full['optimizer']['state']),
                    bytes=(out/'latest.pt').stat().st_size,sha256=sha(out/'latest.pt'),weights_file=wp.name,weights_sha256=sha(wp),identity=identity)
                dump(out/'latest.json',meta)
                dump(out/f'checkpoint-{step:06d}.json',meta)
                with (out/'conversion_journal.jsonl').open('a') as f:
                    f.write(json.dumps(dict(step=step,model_tensor_bytes_equal=True,weights_readable=True,old_optimizer_not_retained=True))+'\n');f.flush();os.fsync(f.fileno())
        dist.barrier()

    def evaluate(step):
        model.eval()
        for split,rows in validation.items():
            # Fixed grouped development subset for warmup speed; exact IDs saved.
            chosen=sorted(rows,key=lambda x:hashlib.sha256(x['id'].encode()).hexdigest())[:cfg['validation_limit']]
            sums=torch.zeros(5,dtype=torch.float64,device=local)
            for row in chosen[rank::world]:
                data_batch,paths=batch([row],data,local);x,v,t,p,a,ids=data_batch
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                    targets=teacher.get(paths);y,r=model(x,v,t,p);loss,parts=alignment_loss(y,r,x,p,a,targets,ids)
                sums+=torch.tensor([float(loss),float(parts['cosine']),float(parts['contrastive']),float(parts['reconstruction']),1],device=local)
            dist.all_reduce(sums)
            if rank==0 and sums[4]>0:
                result=dict(step=step,split=split,loss=float(sums[0]/sums[4]),cosine=float(sums[1]/sums[4]),
                    contrastive=float(sums[2]/sums[4]),reconstruction=float(sums[3]/sums[4]),examples=int(sums[4]),
                    example_ids=[r['id'] for r in chosen],time=time.time(),decision_accuracy_measured=False)
                with (out/'validation.jsonl').open('a') as f:f.write(json.dumps(result)+'\n');f.flush()
                if writer:
                    for key in ('loss','cosine','contrastive','reconstruction'):
                        writer.add_scalar(split+'/'+key,result[key],step)
                if split=='validation_seen':
                    best_path=out/'best_alignment.json'
                    previous=json.loads(best_path.read_text()) if best_path.exists() else None
                    if previous is None or result['loss']<previous['loss']:
                        dump(best_path,dict(step=step,loss=result['loss'],split=split,
                            weights_file=f'weights-{step:06d}.pt',selection_basis='fixed development alignment loss; never test',
                            retrieval='local weights file in the run output directory'))
        model.train()

    if rank==0 and args.target_updates:dump(out/'extension.json',dict(from_step=step,target_updates=total,original_schedule_steps=original_total,learning_rate_floor=cfg['learning_rate']*.1,optimizer_and_rng_restored=True,previous_trainer_sha256=args.resume_code_sha256,identity=identity,time=time.time()))
    for epoch in range(start_epoch,math.ceil(total/per_epoch)):
        order=list(range(len(train)));random.Random(cfg['seed']+epoch).shuffle(order)
        for group in range(start_group if epoch==start_epoch else 0,per_epoch):
            if step>=total:break
            tic=time.monotonic();opt.zero_grad(set_to_none=True);sums=torch.zeros(4,device=local)
            selected=order[group*128:(group+1)*128][rank::world]
            for micro in range(cfg['accumulation']):
                ids0=selected[micro*cfg['micro_batch']:(micro+1)*cfg['micro_batch']]
                data_batch,paths=batch([train[i] for i in ids0],data,local);x,v,t,p,a,ids=data_batch
                targets=teacher.get(paths)
                with ddp.no_sync() if micro+1<cfg['accumulation'] else nullcontext():
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        y,r=ddp(x,v,t,p);loss,parts=alignment_loss(y,r,x,p,a,targets,ids)
                    assert torch.isfinite(loss)
                    (loss/cfg['accumulation']).backward()
                sums+=torch.stack([loss.detach(),*parts.values()])/cfg['accumulation']
            grad=float(model.input[0].weight.grad.abs().max());norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
            assert math.isfinite(norm) and math.isfinite(grad) and grad>0
            opt.step();schedule.step();step+=1;dist.all_reduce(sums);sums/=world
            if rank==0:
                result=dict(stage='ego_visual_alignment',step=step,total_steps=total,epoch=epoch+1,
                    loss=float(sums[0]),cosine=float(sums[1]),contrastive=float(sums[2]),reconstruction=float(sums[3]),
                    geometry_gradient_max=grad,gradient_norm=norm,lr=schedule.get_last_lr()[0],global_batch=128,
                    examples_seen=step*128,seconds=time.monotonic()-tic,time=time.time(),
                    peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,world_size=world,decision_training_started=False)
                with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(result)+'\n');f.flush()
                dump(out/'status.json',result);print(json.dumps(result),flush=True)
                if writer:
                    for key in ('loss','cosine','contrastive','reconstruction','gradient_norm','lr'):
                        writer.add_scalar('train/'+key,result[key],step)
            ne,ng=(epoch+1,0) if group+1==per_epoch else (epoch,group+1)
            # Stop only at a complete optimizer update, with every rank agreeing.
            stop=torch.tensor(int(rank==0 and (out/'SAVE_AND_STOP').exists()),device=local)
            dist.broadcast(stop,src=0)
            if step==1 or step%cfg['save_every']==0 or group+1==per_epoch or step==total or stop.item():save(step,ne,ng)
            if stop.item():
                if writer:writer.close()
                if rank==0:dump(out/'stopped.json',dict(step=step,time=time.time(),reason='SAVE_AND_STOP',complete=False))
                dist.barrier();dist.destroy_process_group();return
            if step==1 or group+1==per_epoch:evaluate(step)
        start_group=0
    if rank==0:dump(out/'completed.json',dict(step=step,time=time.time(),stage='ego_visual_alignment',selection_training_started=False,
        next_stage='stage 2 trains the next-segment selector with tools/train_jev_full_ego.py'))
    if writer:writer.close()
    dist.barrier();dist.destroy_process_group()


if __name__=='__main__':main()
