"""Dynamic optimizer and source identities for independently trained variants."""
import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def trainable_signature(model):
    parameters = [dict(name=name, shape=list(p.shape), dtype=str(p.dtype))
                  for name, p in model.named_parameters() if p.requires_grad]
    return dict(parameters=parameters, tensors=len(parameters),
                sha256=hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest())


@torch.no_grad()
def synchronize_trainable_parameters(model):
    """Host-staged training has no DDP constructor to synchronize fresh heads."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        for parameter in model.parameters():
            if parameter.requires_grad:
                dist.broadcast(parameter.data, 0)


def restore_sharded_optimizer(optimizer, state, rank):
    """Restore only owned moments, releasing previous CUDA states first."""
    if not hasattr(optimizer, '_param_to_rank'):
        optimizer.load_state_dict(state)
        return
    optimizer.optim.state.clear()
    optimizer._sync_param_groups(state['param_groups'], optimizer.param_groups)
    local = {}
    for index, value in state['state'].items():
        parameter = optimizer._index_to_param[index]
        if optimizer._param_to_rank[parameter] == rank:
            local[parameter] = {name: item.to(parameter.device) if torch.is_tensor(item) else item
                                for name, item in value.items()}
    optimizer.optim.state.update(local)
    optimizer._sync_param_groups(optimizer.param_groups, optimizer.optim.param_groups)


def audit_optimizer(state, model, step):
    expected = sum(p.requires_grad for p in model.parameters())
    indices = [index for group in state['param_groups'] for index in group['params']]
    if len(indices) != expected or len(set(indices)) != expected or set(indices) != set(state['state']):
        raise ValueError('Optimizer states do not cover every trainable parameter exactly once')
    for value in state['state'].values():
        if int(value['step']) != step:
            raise ValueError('Optimizer state has another update count')
        if any(not bool(torch.isfinite(v).all()) for v in value.values() if torch.is_tensor(v)):
            raise ValueError('Optimizer contains a nonfinite tensor')
    return dict(optimizer_states=expected, optimizer_steps=[step])
