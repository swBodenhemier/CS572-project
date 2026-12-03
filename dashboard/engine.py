"""Interactive ranking matching the benchmark's raw/PCA KNN scoring."""
import numpy as np
from collections import defaultdict

def recommend(x, collab, observed, candidates=None, method='hybrid', weight=.5, k=10):
    observed=list(dict.fromkeys(observed)); seeds=observed[:30]
    if not seeds: return []
    ids=np.array(sorted(set(range(len(x)) if candidates is None else candidates)-set(observed)),dtype=int)
    z=np.asarray(x,dtype=float); z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)
    a=defaultdict(float); c=defaultdict(float); exclude=set(observed); allowed=set(ids)-exclude
    for s in seeds:
        sims=z[ids]@z[s]
        for j in np.lexsort((ids,-sims))[:200]:
            if ids[j] in allowed and sims[j]>0: a[int(ids[j])]+=float(sims[j])
        for i,v in collab.get(s,{}).items():
            if i in allowed and v>0: c[i]+=v
    def norm(d):
        m=max(d.values(),default=0); return {i:v/m for i,v in d.items()} if m else {}
    a,c=norm(a),norm(c)
    scores=a if method=='audio' else c if method=='collaborative' else {i:weight*a.get(i,0)+(1-weight)*c.get(i,0) for i in a.keys()|c.keys()}
    return [(i,scores[i],a.get(i,0),c.get(i,0)) for i in sorted(scores,key=lambda i:(-scores[i],i)) if scores[i]>0][:k]


def representation_matrix(x, cols, representation, results, subset, seed, cold=False):
    from sklearn.decomposition import PCA
    if representation.lower() == 'raw': return x
    if representation.lower() == 'pca':
        return PCA(n_components=min(10,x.shape[1],len(x)-1),random_state=seed).fit_transform(x)
    if representation.lower() == 'umap':
        import umap
        return umap.UMAP(n_components=min(10,x.shape[1],len(x)-2),n_neighbors=min(15,len(x)-1),random_state=seed).fit_transform(x)
    if representation.lower() != 'learned': raise ValueError('Unknown representation')
    if cold: raise ValueError('Cold-start encoder was not saved; select Raw, PCA or UMAP for cold-start.')
    import torch
    from cs572_project.encoder import MLPEncoder
    checkpoint = torch.load(results / f'encoder_{subset}_{seed}.pt', map_location='cpu', weights_only=True)
    if list(checkpoint['features']) != list(cols): raise ValueError('Checkpoint feature order differs from current preprocessing.')
    model = MLPEncoder(x.shape[1],32,hidden_dims=(128,64),dropout=0.1)
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(x[i:i+4096]).float()).numpy() for i in range(0,len(x),4096)])
