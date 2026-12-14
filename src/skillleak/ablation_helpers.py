"""View removals from the archived frozen-model ablation."""

import numpy as np

import torch

import gc

from improve_skill_sequence_verifier import Verifier

from paper_validation_main import member_inputs, zero_relation_group

from run_interaction_coexecution_observation import corrected_view, teacher_model

from run_interaction_crosschannel import encode as encode_relation

NAMES = ['quantity','process','morphology','context']

class MaskedParent(Verifier):
    def __init__(self,omitted=None):
        super().__init__(normalized=True);self.omitted=omitted
    def forward(self,q,qm,g,gm):
        similarity=torch.einsum('bcid,bcjd->bcij',q,g);mask=qm[:,:,:,None]&gm[:,:,None,:]
        count=mask.sum((2,3),keepdim=True).clamp_min(1)
        mean=(similarity*mask).sum((2,3),keepdim=True)/count
        variance=((similarity-mean).square()*mask).sum((2,3),keepdim=True)/count
        centered=((similarity-mean)/(variance+1e-4).sqrt()).clamp(-4,4)/4
        keep=torch.ones(4,device=q.device)
        if self.omitted is not None:keep[self.omitted]=0
        raw=similarity*mask*keep[None,:,None,None]
        centered=centered*mask*keep[None,:,None,None]
        h=self.conv(torch.stack((raw,centered),dim=2).flatten(1,2));hm=mask.repeat_interleave(8,dim=1)
        mean=(h*hm).sum((2,3))/hm.sum((2,3)).clamp_min(1)
        peak=h.masked_fill(~hm,-1e4).amax((2,3))
        mean=mean*keep.repeat_interleave(8);peak=peak*keep.repeat_interleave(8)
        branches=torch.stack([head(torch.cat((mean[:,i*8:(i+1)*8],peak[:,i*8:(i+1)*8]),1)).squeeze(-1)
                              for i,head in enumerate(self.branches)],1)*keep
        return branches.mean(1)+.25*self.fuse(torch.cat((mean,peak),1)).squeeze(-1),branches

def omitted_gallery(bank,data,hist):
    gallery,train=bank['gallery_indices'],bank['train_indices'];positions=np.searchsorted(gallery,train)
    compact={k:data[k][gallery] for k in ('flow_x','flow_mask','native_x','native_mask','pairs')}
    result={name:[] for name in NAMES}
    relation=teacher_model(bank['relation_artifact'],bank['refinement_artifact']['widths'])
    for member in bank['members']:
        net,values,ctx,view=member_inputs(member['artifact'],member['context_artifact'],compact,positions)
        corrected=corrected_view(bank['refinement_artifact'],view,compact,positions,hist[gallery])
        for name in NAMES:
            native=encode_relation(relation,zero_relation_group(view,name,'native'),np.arange(len(gallery)),'native')
            flow=encode_relation(relation,zero_relation_group(corrected,name,'flow'),positions,'flow')
            result[name].append(dict(native=native,flow=flow))
        del net,values,ctx,view,corrected;gc.collect();torch.cuda.empty_cache()
    return result
