"""Reproduce the ViT comparison. Run from Phase2-AI.
Dependencies: torch, torchvision, transformers, safetensors, numpy, Pillow.
These are the user's own checkpoints and split. There are no downloads.
"""
import csv, time, gc
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from transformers import AutoModelForImageClassification

def extract_all(root, out):
    out.mkdir(exist_ok=True, parents=True)
    with (root/'Data/Test_set.csv').open(encoding='utf-8-sig', newline='') as f:
        rows=list(csv.DictReader(f))
    y=np.array([int(r['y']) for r in rows])
    with (root/'Data/label_to_id_mapping.csv').open(encoding='utf-8-sig',newline='') as f:
        names=[r['label'] for r in sorted(csv.DictReader(f),key=lambda r:int(r['id']))]
    assert names == ['call','dislike','fist','four','like']
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(device,len(y),flush=True)
    def read_image(row):
        with Image.open(root.parent/'Phase2-NoAI'/row['X']) as im:
            return 2*to_tensor(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))-1
    images=torch.stack([read_image(row) for row in rows])
    layers=[1,6,12]
    for name in ('tiny','small','base'):
        t0=time.time()
        checkpoint=root/'job-output/6b16b996544e98e3afe7ed78/best_model'/name
        model=AutoModelForImageClassification.from_pretrained(checkpoint,local_files_only=True).to(device).eval()
        c=model.config
        w2=[m for m in model.vit.modules() if isinstance(m,torch.nn.Linear)
            and m.in_features==c.intermediate_size and m.out_features==c.hidden_size]
        assert len(w2)==12 and (c.image_size,c.patch_size)==(224,16)
        n_patches=(c.image_size//c.patch_size)**2
        act={}
        def tap(layer):
            def capture(module,inputs):
                act[layer]=inputs[0][:,-n_patches:].detach()
            return capture
        hooks=[w2[l-1].register_forward_pre_hook(tap(l)) for l in layers]
        batches={l:[] for l in layers}
        maps={l:torch.zeros(5,n_patches,c.intermediate_size,device=device) for l in layers}
        pred=[]
        try:
            with torch.inference_mode():
                for i in range(0,len(y),16):
                    X=images[i:i+16].to(device)
                    logits=model(pixel_values=X).logits
                    pred.append(logits.argmax(dim=1).cpu().numpy())
                    labels=torch.as_tensor(y[i:i+len(X)],device=device)
                    for l in layers:
                        patches=act[l]
                        batches[l].append(patches.mean(dim=1).cpu().numpy())
                        for j in range(5):
                            maps[l][j]+=patches[labels==j].sum(dim=0)
        finally:
            for hook in hooks: hook.remove()
        counts=np.bincount(y,minlength=5).astype('float32')
        results={f'layer_{l}':np.concatenate(batches[l]) for l in layers}
        results.update({f'spatial_{l}':maps[l].cpu().numpy()/counts[:,None,None] for l in layers})
        pred=np.concatenate(pred)
        for l in layers:
            x=results[f'layer_{l}']
            assert x.shape==(len(y),c.intermediate_size) and np.isfinite(x).all()
            assert np.allclose(results[f'spatial_{l}'].mean(1),np.stack([x[y==j].mean(0) for j in range(5)]),atol=2e-5)
        np.savez(out/f'{name}_layer_activations.npz',y_true=y,y_pred=pred,**results)
        print(name, (pred==y).sum(), len(y), x.shape, round(time.time()-t0,1), flush=True)
        del model, act, maps, batches, w2, patches, hooks
        gc.collect()
        if device=='cuda': torch.cuda.empty_cache()

if __name__=='__main__':
    extract_all(Path.cwd(),Path(__file__).resolve().parent)
