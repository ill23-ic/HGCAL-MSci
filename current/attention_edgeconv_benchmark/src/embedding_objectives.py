"""Controlled embedding objectives; no dependency on CaloEmbed's data adapter."""
from dataclasses import replace
import math
import torch
from torch.nn import functional as F
from advanced_experiments import ExperimentRun
from data import collate
from io_utils import write_csv
from models import infonce


def validate_objective(spec):
    if spec['name'] not in ('supcon', 'discriminative', 'sphere_discriminative'):
        raise ValueError('Unknown objective')
    if not all(math.isfinite(spec[k]) for k in ('temperature','delta_v','delta_d','reg_weight')):
        raise ValueError('Nonfinite objective setting')
    if spec['temperature'] <= 0 or not 0 <= spec['delta_v'] < spec['delta_d'] or spec['reg_weight'] < 0:
        raise ValueError('Invalid temperature/margins/regularization')
    if spec['name']=='sphere_discriminative' and spec['delta_d'] >= 1:
        raise ValueError('Unit-sphere centre target 2*delta_d must be strictly below 2')
    if spec['name']=='supcon' and spec['energy_weighted']:
        raise ValueError('Energy-weighted SupCon is not implemented; keep weighting ablation separate')


def objective_components(z, labels, energy, spec):
    """Equal events, equal truth groups within event; unknown/padding excluded.

    Singletons participate in discriminative objectives, including one-cluster
    events. Zero-label events contribute a differentiable zero. Energy weighting
    is an explicitly separate variant; zero-energy groups are omitted.
    """
    validate_objective(spec)
    z=z.float()
    if spec['name']=='supcon':
        loss=infonce(z,labels,spec['temperature'])
        return loss, {'supcon':loss}
    if spec['name']=='sphere_discriminative':z=F.normalize(z,dim=-1)
    zero=z.sum()*0
    pulls=[];pushes=[];regs=[]
    for points,y,e in zip(z,labels,energy):
        valid=y>=0;points,y,e=points[valid],y[valid],e[valid].float()
        centers=[];pull=[]
        for group in torch.unique(y):
            x=points[y==group];w=e[y==group] if spec['energy_weighted'] else torch.ones(len(x),device=x.device)
            if not torch.isfinite(w).all() or (w<0).any():raise ValueError('Invalid energy weights')
            if float(w.sum())<=0:continue
            mu=(x*w[:,None]).sum(0)/w.sum();centers.append(mu)
            radius=torch.linalg.vector_norm(x-mu,dim=-1)
            pull.append((w*F.relu(radius-spec['delta_v']).square()).sum()/w.sum())
        if not centers:
            pulls.append(zero);pushes.append(zero);regs.append(zero);continue
        mu=torch.stack(centers);pulls.append(torch.stack(pull).mean())
        if len(mu)>1:
            distance=torch.linalg.vector_norm(mu[:,None]-mu[None,:],dim=-1)
            mask=~torch.eye(len(mu),dtype=torch.bool,device=mu.device)
            pushes.append(F.relu(2*spec['delta_d']-distance[mask]).square().mean())
        else:pushes.append(zero)
        regs.append(torch.linalg.vector_norm(mu,dim=-1).mean())
    parts={'variance':torch.stack(pulls).mean(),'distance':torch.stack(pushes).mean(),'regularization':torch.stack(regs).mean()}
    return parts['variance']+parts['distance']+spec['reg_weight']*parts['regularization'],parts


def objective_events(events,spec):
    # Archived loop gates optimization using has_positive. For margin loss the
    # correct eligibility is any labelled LC, not existence of a positive pair.
    if spec['name']=='supcon':return events
    return [replace(e,has_positive=bool((e.labels>=0).any())) for e in events]


class ObjectiveRun(ExperimentRun):
    def __init__(self,*args,objective,**kwargs):
        validate_objective(objective);self.objective=objective;self.component_sums={}
        super().__init__(*args,**kwargs)

    def batch_loss(self,batch):
        from torch.nn.utils.rnn import pad_sequence
        features,labels,padding=collate(batch,self.device)
        energy=pad_sequence([torch.from_numpy(e.energy) for e in batch],batch_first=True).to(self.device)
        loss,parts=objective_components(self.model(features,padding),labels,energy,self.objective)
        phase='train' if self.model.training else 'validation'
        for name,value in parts.items():
            key=phase+'_'+name
            self.component_sums[key]=self.component_sums.get(key,0.)+float(value.detach())*len(batch)
        return loss

    def train_epoch(self,epoch,order,events,validation,check_stop):
        self.component_sums={}
        row=super().train_epoch(epoch,order,events,validation,check_stop)
        for key,value in self.component_sums.items():
            row[key]=value/(len(events) if key.startswith('train_') else len(validation))
        write_csv(self.output/'loss_curve.csv',self.curves)
        return row


def restore_completed_epoch(runner, path):
    """Resume into a NEW output directory; same horizon/policy, no future best import."""
    import csv
    import json
    import shutil
    source_config=json.loads((path.parent.parent/'config.json').read_text())
    current_config=json.loads((runner.output.parent/'config.json').read_text())
    if any(source_config.get(k)!=current_config.get(k) for k in ('source_sha256','versions')):
        raise ValueError('Resume source code or runtime versions differ')
    state=torch.load(path,map_location='cpu',weights_only=True)
    best_path=path.parent/'best.pt'
    best=torch.load(best_path,map_location='cpu',weights_only=True)
    from dataclasses import asdict
    for saved in (state,best):
        if (not saved.get('epoch_complete') or saved['manifest_sha256']!=runner.digest
            or saved['model_config']!=asdict(runner.model_config)
            or saved['train_config']!=asdict(runner.config)
            or saved.get('model_extension')!=runner.extension
            or saved.get('schedule_policy')!=runner.policy
            or saved['planned_steps']!=runner.planned_steps):
            raise ValueError('Resume checkpoint is partial or provenance/policy/horizon differs')
    if best['epoch']>state['epoch']:raise ValueError('Resume would import a future-selected best checkpoint')
    runner.model.load_state_dict(state['model']);runner.optimizer.load_state_dict(state['optimizer'])
    runner.scheduler.load_state_dict(state['scheduler'])
    for attr in ('epoch','epoch_batches','steps'):setattr(runner,attr,state[attr])
    runner.batches=state['batches_seen'];runner.best_val=best['validation_loss']
    with (path.parent/'loss_curve.csv').open() as f:
        runner.curves=[dict(r) for r in csv.DictReader(f) if int(r['epoch'])<=runner.epoch]
    if (len(runner.curves)!=runner.epoch or int(runner.curves[-1]['epoch'])!=runner.epoch
            or int(runner.curves[-1]['optimizer_steps_total'])!=runner.steps):
        raise ValueError('Resume curve does not cover completed checkpoint epochs/steps')
    runner.elapsed=sum(float(r['train_seconds'])+float(r['validation_seconds']) for r in runner.curves)
    shutil.copy2(best_path,runner.output/'best.pt')
    shutil.copy2(path,runner.output/'last.pt')
    return runner.epoch
