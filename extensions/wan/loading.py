"""Stream unchanged Wan base weights into BF16 without a full FP32 RAM copy."""
from contextlib import contextmanager
from collections import defaultdict
import gc
import json
from pathlib import Path

@contextmanager
def streamed_models(device='cuda'):
    import torch
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from wan.modules.model import WanModel
    original = WanModel.__dict__.get('from_pretrained')
    audits = []

    def load(cls, checkpoint_dir, subfolder, **kwargs):
        if subfolder not in ('low_noise_model','high_noise_model') or kwargs:
            raise ValueError('Streaming loader supports unmodified Wan2.2 A14B expert shards')
        directory = Path(checkpoint_dir)/subfolder
        with init_empty_weights():
            model = cls.from_config(cls.load_config(str(directory)))
        expected = {key:tuple(value.shape) for key,value in model.state_dict().items()}
        mapping = json.loads((directory/'diffusion_pytorch_model.safetensors.index.json').read_text())['weight_map']
        if set(mapping) != set(expected):
            raise ValueError('Checkpoint parameters do not match the Wan model configuration')
        shards = defaultdict(list)
        for key,shard in mapping.items():
            shards[shard].append(key)
        for shard,names in sorted(shards.items()):
            with safe_open(directory/shard,framework='pt',device='cpu') as sf:
                if set(sf.keys()) != set(names):
                    raise ValueError('Shard contents do not match its index')
                for name in names:
                    value = sf.get_tensor(name)
                    if tuple(value.shape) != expected[name]:
                        raise ValueError(f'Wrong shape: {name}')
                    set_module_tensor_to_device(model,name,device,value=value,dtype=torch.bfloat16)
                    del value
            gc.collect()
            print('Loaded',subfolder,shard,flush=True)
        if any(p.is_meta for p in model.parameters()):
            raise RuntimeError('A Wan parameter was left on the meta device')
        audits.append({'expert':subfolder,'parameters':len(mapping),'source':str(directory),
                       'placement':'Base checkpoint tensors cast directly to BF16; no LoRA'})
        return model

    WanModel.from_pretrained = classmethod(load)
    try:
        yield audits
    finally:
        if original is None:
            del WanModel.from_pretrained
        else:
            WanModel.from_pretrained = original
