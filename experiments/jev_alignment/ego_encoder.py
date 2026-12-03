"""Time-preserving EGO tokens. This module has no choice labels or B future."""
import torch
from torch import nn
from torch.nn import functional as F


class EgoEncoder(nn.Module):
    def __init__(self, output_dim, width=256, layers=4):
        super().__init__()
        self.output_dim=output_dim
        self.input=nn.Sequential(nn.Linear(58+2+10,width),nn.LayerNorm(width),nn.GELU())
        block=nn.TransformerEncoderLayer(width,8,width*4,dropout=0.,activation='gelu',
                                         batch_first=True,norm_first=True)
        self.temporal=nn.TransformerEncoder(block,layers,enable_nested_tensor=False)
        self.project=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,output_dim))
        self.reconstruct=nn.Linear(width,58)

    def forward(self,ict,valid,times,padding):
        # A is a complete demonstration; bidirectional attention over A is legal.
        # Real seconds and deltas remain available; no B episode fraction exists.
        if ict.ndim!=4 or ict.shape[-2:]!=(2,29): raise ValueError('Expected B,T,2,29')
        clean=ict*valid.unsqueeze(-1)
        dt=torch.cat((times[:,:1]*0,times[:,1:]-times[:,:-1]),1)
        freq=times.new_tensor([.25,.5,1.,2.])
        phase=times.unsqueeze(-1)*freq
        clock=torch.cat((times.unsqueeze(-1),dt.unsqueeze(-1),phase.sin(),phase.cos()),-1)
        x=self.input(torch.cat((clean.flatten(-2),valid.to(ict.dtype),clock),-1))
        x=self.temporal(x,src_key_padding_mask=padding)
        return self.project(x),self.reconstruct(x)


def alignment_loss(output,reconstruction,ict,padding,anchors,targets,identities):
    """Exact time supervision; same-image positives cannot become negatives.

    targets are frozen Qwen vision-merger frame embeddings. The contrastive
    auxiliary is representation matching, never semantic decision accuracy.
    """
    b,t=anchors.unbind(-1)
    prediction=F.normalize(output[b,t].float(),dim=-1)
    teacher=F.normalize(targets.float(),dim=-1)
    cosine=(1-(prediction*teacher).sum(-1)).mean()
    logits=prediction@teacher.T/.07
    positive=identities[:,None]==identities[None,:]
    nce=(torch.logsumexp(logits,1)-torch.logsumexp(logits.masked_fill(~positive,-torch.inf),1)).mean()
    reconstruction_loss=F.smooth_l1_loss(reconstruction[~padding].float(),ict.flatten(-2)[~padding].float())
    total=cosine+.1*nce+.1*reconstruction_loss
    return total,dict(cosine=cosine.detach(),contrastive=nce.detach(),reconstruction=reconstruction_loss.detach())
