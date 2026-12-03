import copy
import hashlib
import math
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments/jev_alignment')]
from ego_bridge.jev_full_ego import SCHEMA,prompt,encode_choice,accepted_set_loss,GeometryChoiceModel,encode_geometry
from ego_encoder import EgoEncoder


class Tokenizer:
    pad_token='<G>'
    pad_token_id=0
    def encode(self,text,add_special_tokens=False):
        if len(text)==1:return [1+ord(text)%120]
        return [1+ord(char)%120 for char in text]


class Processor:
    tokenizer=Tokenizer()
    def apply_chat_template(self,messages,**kwargs):
        text=''.join(m['content'] if isinstance(m['content'],str) else
                     ''.join(x.get('text','') for x in m['content']) for m in messages)
        tokens=[]
        for part in re.split('(<G>)',text):
            tokens.extend([0] if part=='<G>' else self.tokenizer.encode(part))
        ids=torch.tensor([tokens+[7]])
        return dict(input_ids=ids,attention_mask=torch.ones_like(ids),mm_token_type_ids=torch.zeros_like(ids))


def example():
    bank=[dict(segment=dict(segment_id='BOUND'+str(i),episode_id='SECRET_SOURCE',
              start_seconds=i,end_seconds=i+1),demo_group=i,token_count=i+2) for i in range(3)]
    return dict(schema=SCHEMA,task_text='pick bottle',candidates=bank,
        query_images=[dict(view=v,image='current.jpg') for v in ('head','left_wrist','right_wrist')],
        accepted_segment_ids=['BOUND1'],provenance=dict(query_frame=999999,future='SECRET_FUTURE'))


class FullEgoTests(unittest.TestCase):
    def test_prompt_whitelist_and_B_removal(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'current.jpg').write_bytes(b'fixture')
            item=example()
            messages=prompt(item,['A','B','C'],'<G>',image_root=folder)
            content=str(messages)
            for forbidden in ['SECRET_SOURCE','SECRET_FUTURE','999999','BOUND1']:
                self.assertNotIn(forbidden,content)
            removed=prompt(item,['A','B','C'],'<G>',image_root=folder,b_mode='remove')
            self.assertEqual(sum(x.get('type')=='image' for x in messages[1]['content']),3)
            self.assertFalse(any(x.get('type')=='image' for x in removed[1]['content']))

    def test_all_retained_tokens_injected_and_candidate_alias_binding(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'current.jpg').write_bytes(b'fixture')
            item=example();batch,mapping=encode_choice(Processor(),item,folder)
            self.assertEqual(len(batch['geometry_positions']),9)
            self.assertEqual(mapping['segment_ids'][int(batch['accepted_mask'].nonzero()[0])],'BOUND1')
            item['candidates'].reverse()
            reordered,newmap=encode_choice(Processor(),item,folder)
            selected=int(reordered['accepted_mask'].nonzero()[0])
            self.assertEqual(newmap['segment_ids'][selected],'BOUND1')
            with self.assertRaisesRegex(ValueError,'budget'):
                encode_choice(Processor(),item,folder,max_length=10)

    def test_accepted_set_probability_mass_is_permutation_invariant(self):
        scores=torch.tensor([0.,math.log(2),math.log(3)],requires_grad=True)
        accepted=torch.tensor([True,False,True])
        loss=accepted_set_loss(scores,accepted)
        self.assertAlmostEqual(float(loss),math.log(1.5),places=6)
        torch.testing.assert_close(loss,accepted_set_loss(scores.flip(0),accepted.flip(0)))
        loss.backward();self.assertGreater(float(scores.grad.abs().sum()),0)

    def test_frozen_geometry_encoder_preserves_full_lengths_and_file_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);bank=[]
            for i,n in enumerate([5,9,17]):
                p=root/f'{i}.npz';np.savez_compressed(p,ict=np.ones((n,2,29),np.float32)*i,
                    valid=np.ones((n,2),bool),times=np.arange(n,dtype=np.float32)/20)
                bank.append(dict(geometry_file=p.name,geometry_file_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),token_count=n))
            encoder=EgoEncoder(8,width=16,layers=1)
            tokens=encode_geometry(encoder,bank,root,'cpu')
            self.assertEqual(tokens.shape,(31,8));self.assertFalse(tokens.requires_grad)
            class Backbone(torch.nn.Module):
                def __init__(self):
                    super().__init__();self.embedding=torch.nn.Embedding(128,8);self.head=torch.nn.Linear(8,128)
                def get_input_embeddings(self):return self.embedding
                def forward(self,inputs_embeds,**kwargs):
                    return SimpleNamespace(logits=self.head(inputs_embeds.mean(1))[:,None])
            model=GeometryChoiceModel(Backbone())
            output=model(geometry_tokens=tokens,geometry_positions=torch.arange(31),
                choice_token_ids=torch.tensor([3,4,5]),accepted_mask=torch.tensor([False,True,False]),
                input_ids=torch.ones((1,33),dtype=torch.long),attention_mask=torch.ones((1,33),dtype=torch.long))
            output['loss'].backward();self.assertGreater(float(model.backbone.head.weight.grad.abs().sum()),0)
            self.assertTrue(all(p.grad is None for p in encoder.parameters()))
            (root/'0.npz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):
                encode_geometry(encoder,bank,root,'cpu')


if __name__=='__main__':unittest.main()
