"""JEV inference: select the next demonstration segment for the current robot state.

The input record uses the same candidate schema as training, without accepted
labels. Only B's current three views, the task text and the complete EGO
candidates are rendered. The output binds the chosen alias to the exact A
episode interval (``BoundSegment``) that conditions the world action model.
"""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments/jev_alignment')]
from ego_encoder import EgoEncoder
from ego_bridge.jev_full_ego import GeometryChoiceModel,encode_choice,encode_geometry
from ego_bridge.paths import expand
from ego_bridge.training_runtime import file_sha256


class Selector:
    def __init__(self,config,checkpoint,device='cuda:0'):
        from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
        from peft import LoraConfig,get_peft_model
        self.cfg=json.loads(Path(config).read_text());self.device=torch.device(device)
        cfg=self.cfg
        for key in ('backbone','alignment_checkpoint','alignment_data'):cfg[key]=str(expand(cfg[key]))
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if file_sha256(cfg['alignment_checkpoint'])!=saved['identity']['encoder_sha256']:
            raise ValueError('JEV alignment encoder differs from the trained selector')
        self.processor=AutoProcessor.from_pretrained(cfg['backbone'],local_files_only=True)
        base=Qwen3_5ForConditionalGeneration.from_pretrained(cfg['backbone'],local_files_only=True,
            dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':str(self.device)})
        base.requires_grad_(False)
        suffixes=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj',
            'in_proj_qkv','in_proj_z','in_proj_a','in_proj_b','out_proj')
        targets=[name for name,module in base.named_modules() if name.startswith('model.language_model.')
            and isinstance(module,torch.nn.Linear) and name.rsplit('.',1)[-1] in suffixes]
        base=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,
            target_modules=targets,bias='none',task_type='CAUSAL_LM'))
        self.model=GeometryChoiceModel(base)
        parameters={n:p for n,p in self.model.named_parameters() if p.requires_grad}
        if parameters.keys()!=saved['adapter'].keys():raise ValueError('Language LoRA identities changed')
        with torch.no_grad():
            for name,p in parameters.items():p.copy_(saved['adapter'][name])
        aligned=torch.load(cfg['alignment_checkpoint'],map_location='cpu',weights_only=False)
        options=aligned['config']
        self.encoder=EgoEncoder(aligned['output_dim'],options['width'],options['layers']).to(self.device)
        self.encoder.load_state_dict(aligned['model'],strict=True)
        self.encoder.eval().requires_grad_(False);self.model.eval().requires_grad_(False)
        self.step=saved['step']

    @torch.inference_mode()
    def select(self,record,image_root):
        record={key:value for key,value in record.items() if key not in ('accepted_segment_ids','provenance')}
        inputs,mapping=encode_choice(self.processor,record,image_root,max_length=self.cfg.get('max_length',16384))
        inputs={key:value.to(self.device) for key,value in inputs.items()}
        inputs['geometry_tokens']=encode_geometry(self.encoder,record['candidates'],self.cfg['alignment_data'],self.device)
        with torch.autocast(self.device.type,dtype=torch.bfloat16):scores=self.model(**inputs)['scores']
        index=int(scores.argmax())
        return dict(selected_segment=record['candidates'][index]['segment'],
            probability=float(scores.softmax(0)[index]),selector_step=self.step,
            binding=mapping['segment_ids'][index],query_future_used=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--record',type=Path,required=True);p.add_argument('--image-root',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    args=p.parse_args();selector=Selector(args.config,args.checkpoint,args.device)
    result=selector.select(json.loads(args.record.read_text()),args.image_root)
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
