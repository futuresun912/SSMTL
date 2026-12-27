"""Block second moments for the four SSMTLt penalties, with exact block shrinkage."""
import torch
from .depth import DepthAdam, _task_gradient
from .deep import sparse_group_prox_
from .proximal import _solve

AXES = {'diagonal': (), 'neuron': (2,), 'shared': (0,2), 'layer': (0,1,2)}


class BlockAdam(DepthAdam):
    """Reduce only the second moment. Task weights and first moments stay independent.

    Each optional gain multiplies the step of one incoming row by a positive
    fixed scalar. The same step applies to the loss and the regularizer.
    Pass gradients of the prediction loss alone to this optimizer.
    """
    def __init__(self, model, penalties, rates, modes, gains=None):
        super().__init__(model, penalties, rates)
        if gains is None:
            gains = [None]*len(self.param_groups)
        if len(modes)!=len(self.param_groups) or len(gains)!=len(modes):
            raise ValueError('Expected one mode and gain specification per layer')
        for grp,mode,gain in zip(self.param_groups,modes,gains):
            w = grp['params'][0]
            if mode not in AXES:
                raise ValueError('Unknown block metric')
            if gain is not None:
                if (not torch.is_tensor(gain) or gain.shape != (*w.shape[:2],1)
                        or gain.device != w.device or gain.dtype != w.dtype
                        or not torch.isfinite(gain).all() or not (gain>0).all()):
                    raise ValueError('Gains must be finite positive [task, neuron, 1] tensors')
                gain = gain.detach().clone()
            grp.update(mode=mode,gain=gain)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group,p in zip(self.param_groups,self.penalties):
            weight,bias = group['params']
            for w in (weight,bias):
                if w.grad is None:
                    continue
                grad = w.grad
                if w is weight:
                    grad = grad + _task_gradient(w,self.incidence,p)
                axes = AXES[group['mode']] if w is weight else ()
                sample = grad.square()
                if axes:
                    sample = sample.mean(axes,keepdim=True)
                st = self.state[w]
                if not st:
                    st.update(step=0,m=torch.zeros_like(w),v=torch.zeros_like(sample))
                st['step'] += 1
                t = st['step']
                st['m'].lerp_(grad,.1)
                st['v'].lerp_(sample,.001)
                step = group['lr'] / ((st['v']/(1-.999**t)).sqrt()+1e-8)
                if w is weight and group['gain'] is not None:
                    step = step*group['gain']
                w.addcmul_(st['m'],step,value=-1/(1-.9**t))
                if w is weight and (p.entry or p.row or p.direction):
                    if axes:
                        sparse_group_prox_(w,step,p.entry,p.row+p.direction)
                    else:
                        w.copy_(_solve(w,step.reciprocal(),p.entry,p.row+p.direction))
        return loss
