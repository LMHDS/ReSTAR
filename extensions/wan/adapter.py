"""Wan2.2 T2V-A14B self-attention adapter, independent of SoL patches.

Wrap the original self-attention forward with a context-local backend dispatch.
Q/K normalization, RoPE, projections and cross-attention stay in upstream Wan.
This single-GPU integration requires fixed, unpadded, B=1 attention inputs.
"""
import contextvars
import types
from .operator import sparse

_active = contextvars.ContextVar('restar_wan_self_attention', default=None)

class WanAttention:
    def __init__(self, method='osr', tau=0.34430920764383344, *, expected_tokens,
                 dense_steps=0, dense_layers=(), cfg_forwards=2, arch='auto',
                 osr_implementation='legacy'):
        from .runtime import configure_attention
        self.settings = configure_attention('wan', arch)
        if method not in ('dense','osr') or expected_tokens < 64 or tau < 0:
            raise ValueError('Wan supports dense/osr, nonnegative tau and at least 64 tokens')
        if osr_implementation not in ('legacy', 'wan-b1-sm90-v1', 'wan-b1-sm90-v2'):
            raise ValueError('Unknown Wan OSR implementation')
        self.osr_implementation = osr_implementation
        self._sparse = sparse
        if osr_implementation == 'wan-b1-sm90-v1':
            from .osr.selector_v1 import attention
            import torch
            def wan_sparse(q, k, v, method, tau, scale=None):
                q, k, v = (x.to(torch.bfloat16).contiguous() for x in (q, k, v))
                return attention(q, k, v, tau, scale)
            self._sparse = wan_sparse
        if osr_implementation == 'wan-b1-sm90-v2':
            from .osr.selector_v2 import attention
            import torch
            def wan_sparse_v2(q, k, v, method, tau, scale=None):
                # Preserve native BTHD or view-based BHND storage; feature dim is contiguous.
                q, k, v = (x.to(torch.bfloat16) for x in (q, k, v))
                return attention(q, k, v, tau, scale, pool_warps=8, query_warps=8,
                                 stages=1, shape_mode='hybrid', fuse_pool=False, mma_regs=160)
            self._sparse = wan_sparse_v2
        self.method,self.tau,self.expected_tokens = method,tau,expected_tokens
        self.dense_steps,self.dense_layers,self.cfg_forwards = dense_steps,set(dense_layers),cfg_forwards
        self.reset()

    def reset(self):
        self.calls = self.sparse_calls = 0
        self._lengths_checked = False

    def install(self, networks):
        import wan.modules.model as model
        if hasattr(model,'_restar_owner'):
            raise RuntimeError('Uninstall the previous Wan adapter before installing another')
        networks = list(networks)
        counts = {len(net.blocks) for net in networks}
        if len(counts) != 1:
            raise ValueError('Experts must have the same number of transformer blocks')
        self.layers = counts.pop()
        modules = [block.self_attn for net in networks for block in net.blocks]
        if not modules or any(m.head_dim != 128 or m.num_heads != 40 for m in modules):
            raise ValueError('This adapter is validated for Wan2.2 T2V-A14B: MHA40, D128')
        self._module,self._original_backend = model,model.flash_attention
        self._forwards = [(m,m.forward) for m in modules]
        adapter = self
        original_backend = model.flash_attention

        def dispatch(*args, **kwargs):
            if _active.get() is adapter:
                return adapter._attention(original_backend, *args, **kwargs)
            return original_backend(*args, **kwargs)

        for module,original in self._forwards:
            def forward(this, x, seq_lens, grid_sizes, freqs, _original=original):
                if x.shape[0] != 1 or x.shape[1] != adapter.expected_tokens:
                    raise ValueError('Wan OSR requires the configured fixed, unpadded token length')
                if not adapter._lengths_checked:
                    if seq_lens.tolist() != [adapter.expected_tokens]:
                        raise ValueError('Padded/variable-length sequences are not supported by this adapter')
                    adapter._lengths_checked = True
                token = _active.set(adapter)
                try:
                    return _original(x,seq_lens,grid_sizes,freqs)
                finally:
                    _active.reset(token)
            module.forward = types.MethodType(forward,module)
        model.flash_attention = dispatch
        model._restar_owner = self
        return self

    def _attention(self, original, q, k, v, **kwargs):
        if q.shape != k.shape or k.shape != v.shape or q.shape[1] != self.expected_tokens:
            raise ValueError('Expected square fixed-shape Wan self-attention')
        if kwargs.get('causal',False) or kwargs.get('dropout_p',0) or tuple(kwargs.get('window_size',(-1,-1))) != (-1,-1):
            raise ValueError('Only bidirectional, global, dropout-free self-attention is supported')
        if kwargs.get('q_scale') is not None:
            raise ValueError('q_scale is not supported')
        call = self.calls
        self.calls += 1
        step = call // (self.layers*self.cfg_forwards)
        if self.method == 'dense' or step < self.dense_steps or call % self.layers in self.dense_layers:
            return original(q,k,v,**kwargs)
        self.sparse_calls += 1
        return self._sparse(q,k,v,'osr',self.tau,kwargs.get('softmax_scale')).to(q.dtype)

    def uninstall(self):
        if not hasattr(self,'_module'):
            return
        for module,forward in self._forwards:
            module.forward = forward
        self._module.flash_attention = self._original_backend
        del self._module._restar_owner
        del self._module
