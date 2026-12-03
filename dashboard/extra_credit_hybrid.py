"""Adaptive fusion of saved neural embeddings and training-only co-occurrence.
No encoder training. Gate uses observed-track interaction coverage, not targets.
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

class AdaptiveHybrid:
    def __init__(self, embeddings, index):
        z=np.asarray(embeddings,dtype=np.float32)
        self.z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)
        self.index=index

    def components(self, observed, candidates=None):
        obs=list(dict.fromkeys(observed)); seeds=obs[:30]
        ids=np.array(sorted(set(range(len(self.z)) if candidates is None else candidates)-set(obs)),dtype=int)
        a=np.zeros(len(ids)); c=np.zeros(len(ids))
        if not seeds or not len(ids): return ids,a,c,0.
        sim=self.z[seeds]@self.z[ids].T
        for row in sim:
            top=np.lexsort((ids,-row))[:200]; a[top]+=np.maximum(row[top],0)
        lookup={int(i):j for j,i in enumerate(ids)}
        supported=0
        for s in seeds:
            found=False
            for i,v in self.index.get(s,{}).items():
                if i in lookup and v>0: c[lookup[i]]+=v; found=True
            supported+=found
        if a.max()>0: a/=a.max()
        if c.max()>0: c/=c.max()
        return ids,a,c,supported/len(seeds)

    @staticmethod
    def rank(parts, method='adaptive', k=10):
        ids,a,c,coverage=parts
        w=1-.8*coverage if method=='adaptive' else {'fixed':.5,'audio':1.,'collaborative':0.}[method]
        if method=='adaptive' and not np.any(a): w=0.
        score=w*a+(1-w)*c
        order=np.lexsort((ids,-score))[:k]
        return [(int(ids[j]),float(score[j]),float(a[j]),float(c[j])) for j in order if score[j]>0],w

    def recommend(self, observed, candidates=None, k=10):
        return self.rank(self.components(observed,candidates),k=k)

def evaluate(model, queries, candidates=None, k=10):
    records=[]
    with threadpool_limits(limits=1):
        for qid,(obs,targets) in enumerate(queries):
            if not targets: continue
            parts=model.components(obs,candidates)
            for method in ('audio','collaborative','fixed','adaptive'):
                rows,w=model.rank(parts,method,k); hits=sum(i in targets for i,*_ in rows)
                records.append(dict(query=qid,method=method,hit_rate_at_10=int(hits>0),recall_at_10=hits/len(targets),precision_at_10=hits/k,hits=hits,feature_weight=w,coverage=parts[3]))
    return pd.DataFrame(records)
