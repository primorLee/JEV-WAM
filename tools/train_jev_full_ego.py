"""JEV stage 2: train the next-segment selector (Qwen3.5 language LoRA only).

The frozen stage-1 EGO encoder turns every complete candidate segment into
time-preserving tokens that replace placeholder tokens in the Qwen prompt,
next to the three current B views and the task text. Only a fresh language
LoRA is optimized, with an accepted-set loss over single-token candidate IDs.

Launch with torchrun (at least two ranks, micro batch 1, global batch 128):

    torchrun --nproc_per_node=8 tools/train_jev_full_ego.py --config configs/jev_selector.json --train

Configuration paths may use ${QWEN_MODEL_DIR}, ${EGO_OUTPUT_ROOT}, etc.
"""
import argparse
from contextlib import nullcontext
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'experiments/jev_alignment')]
from ego_encoder import EgoEncoder
from ego_bridge.jev_full_ego import GeometryChoiceModel, encode_choice, encode_geometry
from ego_bridge.paths import expand
from ego_bridge.task_partitions import VALIDATION_TASKS
from ego_bridge.training_runtime import file_sha256, trainable_signature, audit_optimizer
from train_alignment import cpu, rng, restore_rng


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.writing')
    temporary.write_text(json.dumps(value, indent=2)+'\n'); temporary.replace(path)


def save_pt(path, value):
    temporary = path.with_suffix('.writing')
    with temporary.open('wb') as stream:
        torch.save(value, stream); stream.flush(); os.fsync(stream.fileno())
    check = torch.load(temporary, map_location='cpu', weights_only=False)
    if check['step'] != value['step'] or set(check['adapter']) != set(value['adapter']):
        raise ValueError('LoRA checkpoint readback failed')
    if any(not torch.equal(tensor, check['adapter'][name]) for name, tensor in value['adapter'].items()):
        raise ValueError('LoRA model values changed during checkpoint publication')
    temporary.replace(path)


def full_input_preflight(core, model, encoder, optimizer, schedule, processor, rows,
                         image_root, alignment, output, cfg, rank, world, device, identity):
    """Use the longest real candidate sequences and verify a recovered update."""
    longest=sorted(rows,key=lambda row:sum(c['token_count'] for c in row['candidates']),reverse=True)
    record=longest[rank]
    encoded,mapping=encode_choice(processor,record,image_root,max_length=cfg.get('max_length',16384))
    encoded={key:value.to(device) for key,value in encoded.items()}
    encoded['geometry_tokens']=encode_geometry(encoder,record['candidates'],alignment,device)
    parameters={name:p for name,p in core.named_parameters() if p.requires_grad}
    def advance():
        started=time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):result=model(**encoded)
        if not bool(torch.isfinite(result['loss'])):raise FloatingPointError('Nonfinite real multimodal loss')
        result['loss'].backward()
        if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in parameters.values()):
            raise RuntimeError('Every language LoRA tensor needs a finite gradient')
        norm=torch.nn.utils.clip_grad_norm_(parameters.values(),1.,error_if_nonfinite=True)
        if not float(norm)>0:raise RuntimeError('Zero real multimodal LoRA gradient')
        optimizer.step();schedule.step();torch.cuda.synchronize()
        result=dict(loss=float(result['loss'].detach()),gradient_norm=float(norm),seconds=time.monotonic()-started)
        print(json.dumps(dict(stage='real_multimodal_preflight_update',rank=rank,**result)),flush=True)
        return result
    core.train();updates=[advance(),advance()]
    states=[None]*world;dist.all_gather_object(states,rng())
    path=output/'checkpoint-step2.pt'
    if rank==0:
        payload=dict(step=2,adapter={name:p.detach().cpu() for name,p in parameters.items()},
            optimizer=cpu(optimizer.state_dict()),scheduler=schedule.state_dict(),rng=states,
            identity=identity,checkpoint_kind='full_multimodal_preflight')
        audit_optimizer(payload['optimizer'],core,2);save_pt(path,payload)
        del payload
    dist.barrier()
    expected=advance();reference={name:p.detach().cpu().clone() for name,p in parameters.items()}
    saved=torch.load(path,map_location='cpu',weights_only=False)
    audit_optimizer(saved['optimizer'],core,2)
    with torch.no_grad():
        for name,p in parameters.items():p.copy_(saved['adapter'][name])
    optimizer.load_state_dict(saved['optimizer']);schedule.load_state_dict(saved['scheduler'])
    restore_rng(saved['rng'][rank]);del saved
    actual=advance();error=0.
    for name,p in parameters.items():
        value=p.detach().cpu();target=reference.pop(name)
        error=max(error,float((value-target).abs().max()))
        torch.testing.assert_close(value,target,rtol=1e-5,atol=1e-6,msg=name)
    total=torch.cuda.get_device_properties(device).total_memory/2**30
    reserved=torch.cuda.max_memory_reserved()/2**30
    if total-reserved<8:raise RuntimeError('Multimodal preflight must retain 8GiB headroom')
    write(output/f'preflight_rank{rank}.json',dict(passed=True,rank=rank,scope='real full Qwen3.5-4B plus complete EGO candidates',
        prompt_tokens=encoded['input_ids'].shape[-1],geometry_tokens=encoded['geometry_tokens'].shape[0],
        candidates=len(record['candidates']),current_B_views=3,language_lora_only=True,
        updates=updates,reference_next_update=expected,restored_next_update=actual,
        max_parameter_error=error,peak_reserved_gib=reserved,headroom_gib=total-reserved,
        geometry_checkpoint_sha256=identity['encoder_sha256'],decision_ids=mapping['segment_ids']))
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--continue-from',type=Path,
                        help='Explicitly continue a completed selector under a new (expanded) validation set.')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--preflight-output',type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    for key in ('backbone', 'backbone_status', 'backbone_source', 'alignment_checkpoint', 'alignment_data',
                'dataset', 'image_root', 'output', 'continuation_source'):
        if cfg.get(key):
            cfg[key] = str(expand(cfg[key]))
    if args.continue_from and args.resume:raise ValueError('Select same-run resume or explicit continuation')
    if cfg.get('continuation_source') and not (args.continue_from or args.resume or args.preflight):
        raise ValueError('This configuration requires its declared continuation checkpoint')
    if cfg.get('deterministic_algorithms',True):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    if args.preflight:
        if args.resume or args.preflight_output is None:raise ValueError('A separate fresh preflight output is required')
        cfg['output']=str(args.preflight_output.resolve())
    if not args.train:
        print(json.dumps(dict(mode='inspect_only', config=cfg), indent=2)); return
    rank, world, local = (int(os.environ.get(k, d)) for k, d in [('RANK',0),('WORLD_SIZE',1),('LOCAL_RANK',0)])
    if world < 2 or 128 % (world*cfg['micro_batch']) or cfg['micro_batch'] != 1:
        raise ValueError('Start with two ranks, microbatch1 and global batch128')
    accumulation = 128//world
    torch.cuda.set_device(local); torch.set_num_threads(4)
    if cfg.get('deterministic_algorithms',True):
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    device = torch.device('cuda', local)
    dist.init_process_group('nccl')
    random.seed(cfg['seed']+rank); np.random.seed(cfg['seed']+rank); torch.manual_seed(cfg['seed']+rank)
    model_root, output = Path(cfg['backbone']), Path(cfg['output'])
    dataset, image_root, alignment = Path(cfg['dataset']), Path(cfg['image_root']), Path(cfg['alignment_data'])
    if cfg.get('backbone_status') and json.loads(Path(cfg['backbone_status']).read_text())['phase'] != 'complete':
        raise ValueError('The full official Qwen weights are not content-verified yet')
    image_receipt = json.loads((dataset/'dataset_verified.json').read_text())
    if not image_receipt.get('images_verified'):
        raise ValueError('Complete current-B images are required')
    train = [json.loads(x) for x in (dataset/'train.jsonl').read_text().splitlines()]
    validation = [json.loads(x) for x in (dataset/'validation.jsonl').read_text().splitlines()]
    if cfg.get('full_validation'):
        if len(validation)<500 or cfg.get('validation_limit') not in (None,len(validation)):
            raise ValueError('Full validation requires every held-out pseudo-label example (at least 500)')
        if len({(r['provenance']['query_id'],r['provenance']['query_frame']) for r in validation})!=len(validation):
            raise ValueError('Validation query times must be unique')
        if not {r['task_id'] for r in validation}<=set(VALIDATION_TASKS):raise ValueError('Validation tasks changed')
    groups = len(train)//128
    if groups < 1 or not validation:
        raise ValueError('A complete global batch and held-out validation are required')
    total = groups*cfg.get('epochs', 3)
    identity = dict(config_sha256=file_sha256(args.config),
        train_sha256=file_sha256(dataset/'train.jsonl'), validation_sha256=file_sha256(dataset/'validation.jsonl'),
        encoder_sha256=file_sha256(cfg['alignment_checkpoint']),
        backbone_manifest_sha256=file_sha256(cfg.get('backbone_source') or model_root/'config.json'),
        geometry_inventory_sha256=file_sha256(alignment/'inventory.json'),
        trainer_sha256=file_sha256(__file__),
        code_sha256={str(p.relative_to(ROOT)):file_sha256(p) for p in
            sorted((ROOT/'src/ego_bridge').glob('*.py'))})
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from peft import LoraConfig, get_peft_model
    processor = AutoProcessor.from_pretrained(model_root, local_files_only=True)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(model_root, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'':str(device)})
    base.requires_grad_(False)
    suffixes = ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj',
                'in_proj_qkv','in_proj_z','in_proj_a','in_proj_b','out_proj')
    targets = [name for name, module in base.named_modules() if name.startswith('model.language_model.')
               and isinstance(module, torch.nn.Linear) and name.rsplit('.',1)[-1] in suffixes]
    if not targets:
        raise ValueError('No language-only LoRA targets found')
    base = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.,
        target_modules=targets, bias='none', task_type='CAUSAL_LM'))
    if any('lora_' not in n or 'language_model' not in n for n,p in base.named_parameters() if p.requires_grad):
        raise ValueError('Only new language LoRA may be trained')
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    base.enable_input_require_grads()
    core = GeometryChoiceModel(base).to(device)
    saved_encoder = torch.load(cfg['alignment_checkpoint'], map_location='cpu', weights_only=False)
    ecfg = saved_encoder['config']
    encoder = EgoEncoder(saved_encoder['output_dim'], ecfg['width'], ecfg['layers']).to(device)
    encoder.load_state_dict(saved_encoder['model'], strict=True); encoder.eval().requires_grad_(False)
    del saved_encoder
    optimizer = torch.optim.AdamW([p for p in core.parameters() if p.requires_grad],
        lr=cfg.get('learning_rate',1e-4), betas=(.9,.95), weight_decay=.01, fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer,
        (lambda step:1.) if cfg.get('schedule')=='constant_terminal_lr' else
        (lambda step: min((step+1)/cfg.get('warmup_steps',20),1.) *
        max(.1, .5*(1+math.cos(math.pi*min(step/max(total,1),1))))))
    model = DDP(core, device_ids=[local], broadcast_buffers=False, find_unused_parameters=False)
    output.mkdir(parents=True, exist_ok=True)
    if args.preflight:
        identity['preflight']=True
        full_input_preflight(core,model,encoder,optimizer,schedule,processor,train,image_root,
                            alignment,output,cfg,rank,world,device,identity)
        dist.destroy_process_group();return
    stop_file, latest = output/'SAVE_AND_STOP', output/'latest.pt'
    if stop_file.exists():
        raise ValueError('Resolve the old stop request before resuming this run')
    parameters = {n:p for n,p in core.named_parameters() if p.requires_grad}
    step = first_epoch = first_group = 0
    continued_rng=None
    if args.resume:
        saved = torch.load(latest, map_location='cpu', weights_only=False)
        if saved['identity'] != identity or saved['world_size'] != world:
            raise ValueError('Full multimodal resume identity or topology changed')
        if set(saved['adapter']) != set(parameters):
            raise ValueError('Language LoRA parameter identities changed')
        with torch.no_grad():
            for name,p in parameters.items():p.copy_(saved['adapter'][name])
        audit_optimizer(saved['optimizer'], core, saved['step'])
        optimizer.load_state_dict(saved['optimizer']); schedule.load_state_dict(saved['scheduler'])
        step, first_epoch, first_group = saved['step'], saved['next_epoch'], saved['next_group']
        restore_rng(saved['rng'][rank]); del saved
    elif args.continue_from:
        if latest.exists():raise ValueError('Continuation needs a new output; use --resume afterwards')
        if str(args.continue_from.resolve())!=str(Path(cfg['continuation_source']).resolve()):
            raise ValueError('Continuation source differs from the declared checkpoint')
        if file_sha256(args.continue_from)!=cfg['continuation_source_sha256']:
            raise ValueError('Continuation checkpoint content changed')
        saved=torch.load(args.continue_from,map_location='cpu',weights_only=False)
        for key in ('train_sha256','encoder_sha256','backbone_manifest_sha256','geometry_inventory_sha256','code_sha256'):
            if saved['identity'][key]!=identity[key]:raise ValueError('Continuation changes trained model/data: '+key)
        if saved['world_size']!=world or set(saved['adapter'])!=set(parameters):
            raise ValueError('Continuation topology or language LoRA identities changed')
        with torch.no_grad():
            for name,p in parameters.items():p.copy_(saved['adapter'][name])
        audit_optimizer(saved['optimizer'],core,saved['step'])
        optimizer.load_state_dict(saved['optimizer'])
        if cfg.get('schedule')!='constant_terminal_lr':raise ValueError('Declare a continuous terminal learning rate')
        for group in optimizer.param_groups:
            if not math.isclose(group['lr'],cfg['learning_rate'],rel_tol=1e-6):
                raise ValueError('Continuation must retain the previous terminal learning rate')
            group['initial_lr']=cfg['learning_rate']
        step,first_epoch,first_group=saved['step'],saved['next_epoch'],saved['next_group']
        continued_rng=saved['rng'][rank]
        if rank==0:write(output/'continuation.json',dict(source=str(args.continue_from),
            sha256=cfg['continuation_source_sha256'],source_step=step,source_identity=saved['identity'],
            new_identity=identity,learning_rate=cfg['learning_rate'],max_total_epochs=cfg['epochs'],
            change='expand fixed held-out validation; continue with terminal LR and original optimizer/cursor'))
        del saved
    elif latest.exists():
        raise ValueError('Explicit resume required for an existing run')
    writer = None
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(output/'tensorboard'))
        write(output/'run.json',dict(config=cfg,identity=identity,language_lora_only=True,
            global_batch=128,world_size=world,accumulation=accumulation,
            trainable=trainable_signature(core),gpu_indices=list(range(world))))
    if continued_rng is not None:restore_rng(continued_rng)
    def inputs(record, b_mode='normal', replacement=None):
        batch, mapping = encode_choice(processor,record,image_root,
            max_length=cfg.get('max_length',16384),b_mode=b_mode,replacement_images=replacement)
        batch = {k:v.to(device) for k,v in batch.items()}
        batch['geometry_tokens'] = encode_geometry(encoder,record['candidates'],alignment,device)
        return batch,mapping
    def save(epoch, group):
        states=[None]*world;dist.all_gather_object(states,rng())
        if rank == 0:
            payload=dict(step=step,next_epoch=epoch,next_group=group,rng=states,
                world_size=world,identity=identity,config=cfg,adapter={n:p.detach().cpu() for n,p in parameters.items()},
                optimizer=cpu(optimizer.state_dict()),scheduler=schedule.state_dict(),checkpoint_kind='full_resumable')
            audit_optimizer(payload['optimizer'],core,step)
            save_pt(latest,payload)
            history={k:v for k,v in payload.items() if k not in ('optimizer','scheduler','rng')}
            history['checkpoint_kind']='historical_lora_weights'
            path=output/f'weights-{step:06d}.pt'
            if path.exists():raise ValueError('Never overwrite a historical LoRA model')
            save_pt(path,history)
            write(output/'latest.json',dict(step=step,file=latest.name,sha256=file_sha256(latest),
                bytes=latest.stat().st_size,history=path.name,history_sha256=file_sha256(path)))
            writer.flush()
        dist.barrier()
    def validate():
        core.eval()
        chosen=sorted(validation,key=lambda x:hashlib.sha256(x['id'].encode()).hexdigest())
        if not cfg.get('full_validation'):chosen=chosen[:cfg.get('validation_limit',64)]
        metrics=torch.zeros(4,device=device)
        tasks=list(VALIDATION_TASKS);task_metrics=torch.zeros(len(tasks),3,device=device)
        with torch.no_grad():
            for item in chosen[rank::world]:
                batch,_=inputs(item)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    value=core(**batch)
                guess=int(value['scores'].argmax())
                metrics+=torch.tensor([float(value['loss']),float(batch['accepted_mask'][guess]),1.,
                                       len(item['candidates'])],device=device)
                task_metrics[tasks.index(item['task_id'])]+=torch.tensor(
                    [float(value['loss']),float(batch['accepted_mask'][guess]),1.],device=device)
        dist.all_reduce(metrics)
        dist.all_reduce(task_metrics)
        should_stop=False
        if rank==0:
            row=dict(step=step,loss=float(metrics[0]/metrics[2]),pseudo_label_accuracy=float(metrics[1]/metrics[2]),
                     examples=int(metrics[2]),mean_candidates=float(metrics[3]/metrics[2]),human_reviewed=False,
                     epoch=step/groups,full_validation=bool(cfg.get('full_validation')),
                     per_task={str(t):dict(examples=int(task_metrics[i,2]),
                         accuracy=float(task_metrics[i,1]/task_metrics[i,2])) for i,t in enumerate(tasks) if task_metrics[i,2]>0})
            with (output/'validation.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            writer.add_scalar('validation/pseudo_label_accuracy',row['pseudo_label_accuracy'],step)
            if cfg.get('early_stopping_patience'):
                path=output/'selector_selection.json'
                state=json.loads(path.read_text()) if path.exists() else dict(best_accuracy=-1.,best_step=None,without_improvement=0)
                if row['pseudo_label_accuracy']>state['best_accuracy']+1e-12:
                    state.update(best_accuracy=row['pseudo_label_accuracy'],best_step=step,without_improvement=0)
                else:state['without_improvement']+=1
                should_stop=state['without_improvement']>=cfg['early_stopping_patience']
                state.update(plateau_reached=should_stop,last_step=step,validation_examples=len(chosen),
                    validation_sha256=identity['validation_sha256'])
                write(path,state)
        flag=torch.tensor(int(should_stop),device=device);dist.broadcast(flag,0)
        core.train()
        return bool(flag.item())
    last_saved=step if args.resume else -1
    stop=False;plateau_stop=False
    if args.continue_from:
        save(first_epoch,first_group);last_saved=step
        validate()
    for epoch in range(first_epoch,cfg.get('epochs',3)):
        order=list(range(len(train)));random.Random(cfg['seed']+epoch).shuffle(order)
        for group in range(first_group if epoch==first_epoch else 0,groups):
            if stop:break
            flag=torch.tensor(int(stop_file.exists()),device=device);dist.broadcast(flag,0)
            if flag.item():stop=True;break
            tic=time.monotonic();optimizer.zero_grad(set_to_none=True);loss_sum=0.
            selected=order[group*128:(group+1)*128][rank::world]
            for micro,index in enumerate(selected):
                batch,_=inputs(train[index])
                context=model.no_sync() if micro+1<accumulation else nullcontext()
                with context:
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        result=model(**batch);loss=result['loss']/accumulation
                    if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite choice loss')
                    loss.backward()
                loss_sum+=float(loss.detach())
            if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in parameters.values()):
                raise RuntimeError('Missing or nonfinite language LoRA gradients')
            norm=torch.nn.utils.clip_grad_norm_(parameters.values(),1.,error_if_nonfinite=True)
            if not float(norm)>0:raise RuntimeError('Zero language LoRA gradient')
            optimizer.step();schedule.step();step+=1
            global_loss=torch.tensor(loss_sum,device=device);dist.all_reduce(global_loss);global_loss/=world
            first_epoch,first_group=(epoch+1,0) if group+1==groups else (epoch,group+1)
            if rank==0:
                row=dict(step=step,loss=float(global_loss),gradient_norm=float(norm),seconds_per_update=time.monotonic()-tic,
                         peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                         peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                with (output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                writer.add_scalar('train/choice_loss',loss_sum,step)
                print(json.dumps(row),flush=True)
            flag=torch.tensor(int(stop_file.exists()),device=device);dist.broadcast(flag,0);stop=bool(flag.item())
            if step%cfg.get('save_every',50)==0 or step%cfg.get('validate_every',50)==0 or stop or step==total:
                save(first_epoch,first_group);last_saved=step
            if step%cfg.get('validate_every',50)==0:
                plateau_stop=validate()
                stop=stop or plateau_stop
        if stop:break
    if step>0 and last_saved!=step:save(first_epoch,first_group)
    if rank==0:
        writer.close();write(output/'status.json',dict(step=step,
            status='save_and_stop' if stop and not plateau_stop else 'complete',
            reason='validation_plateau' if plateau_stop else 'save_and_stop' if stop else 'epoch_limit',
            completed_epochs=step/groups,max_total_epochs=cfg.get('epochs',3)))
    dist.destroy_process_group()


if __name__=='__main__':main()
