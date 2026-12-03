import copy
import unittest
import torch
from ego_encoder import EgoEncoder,alignment_loss


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(17)
        self.model=EgoEncoder(32,width=32,layers=1)
        self.x=torch.randn(2,7,2,29)
        self.valid=torch.ones(2,7,2,dtype=torch.bool)
        self.times=torch.arange(7)[None].repeat(2,1)*.05
        self.pad=torch.zeros(2,7,dtype=torch.bool)

    def forward(self,m=None,x=None):
        return (m or self.model)(self.x if x is None else x,self.valid,self.times,self.pad)

    def test_geometry_and_temporal_order_change_tokens(self):
        a,_=self.forward();b,_=self.forward(x=self.x.flip(1))
        self.assertGreater((a-b).abs().max().item(),.1)

    def test_padding_does_not_change_valid_tokens(self):
        self.pad[:,5:]=True
        a,_=self.forward();x=self.x.clone();x[:,5:]=1e4;b,_=self.forward(x=x)
        torch.testing.assert_close(a[:,:5],b[:,:5])

    def test_no_grad_on_masked_hand(self):
        self.valid[:,:,1]=False;x=self.x.clone().requires_grad_()
        a,b=self.forward(x=x);(a.sum()+b.sum()).backward()
        self.assertEqual(x.grad[:,:,1].count_nonzero().item(),0)
        self.assertGreater(x.grad[:,:,0].abs().sum().item(),0)

    def test_same_image_has_multiple_positives(self):
        a,b=self.forward();idx=torch.tensor([[0,1],[0,1]])
        targets=torch.randn(1,32).repeat(2,1)
        loss,parts=alignment_loss(a,b,self.x,self.pad,idx,targets,torch.tensor([4,4]))
        self.assertAlmostEqual(parts['contrastive'].item(),0.,places=6)
        loss.backward();self.assertGreater(self.model.input[0].weight.grad.abs().max().item(),0)

    def test_optimizer_resume_next_update(self):
        def step(m,o):
            o.zero_grad(set_to_none=True);a,b=self.forward(m);loss=a.square().mean()+b.square().mean();loss.backward();o.step()
        opt=torch.optim.AdamW(self.model.parameters(),lr=1e-4)
        step(self.model,opt)
        m2=copy.deepcopy(self.model);o2=torch.optim.AdamW(m2.parameters(),lr=1e-4)
        o2.load_state_dict(copy.deepcopy(opt.state_dict()))
        step(self.model,opt);step(m2,o2)
        for a,b in zip(self.model.parameters(),m2.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)
        for s in o2.state.values():self.assertEqual(int(s['step']),2)


if __name__=='__main__':unittest.main()
