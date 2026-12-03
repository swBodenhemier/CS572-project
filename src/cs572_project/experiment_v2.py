"""CS572 reproducible, split-safe benchmark. Run: uv run python -m cs572_project.experiment_v2
Requires existing experiment.py and encoder.py; does not modify Sam's setup.
"""
from __future__ import annotations
import argparse, json, random, time, warnings
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors
from .experiment import train_encoder

AUDIO = ['danceability','energy','key','loudness','mode','speechiness','acousticness','instrumentalness','liveness','valence','tempo','time_signature']
EXCLUDED = {'track_uri','track_name','artists','album_name','track_genre','Unnamed: 0'}

def load_raw(folder, max_playlists, seed):
    tracks = pd.read_csv(folder/'tracks.csv', low_memory=False)
    assoc = pd.read_csv(folder/'playlist_tracks.csv', usecols=['pid','track_uri'])
    if 'track_uri' not in tracks: raise ValueError('tracks.csv must contain track_uri')
    for df in (tracks,assoc):
        df['track_uri'] = df['track_uri'].astype('string').str.replace('spotify:track:', '', regex=False).str.strip()
    tracks = tracks.dropna(subset=['track_uri']).drop_duplicates('track_uri').copy()
    assoc = assoc.dropna().drop_duplicates()
    assoc = assoc[assoc.track_uri.isin(set(tracks.track_uri))]
    counts = assoc.groupby('pid').track_uri.nunique()
    ids = counts[counts>=5].index.to_numpy()
    if len(ids)<10: raise ValueError('Fewer than 10 playlists with >=5 matched songs; inspect setup output')
    rng=np.random.default_rng(seed)
    if max_playlists and len(ids)>max_playlists: ids=rng.choice(ids,max_playlists,replace=False)
    assoc=assoc[assoc.pid.isin(ids)]
    tracks=tracks[tracks.track_uri.isin(set(assoc.track_uri))].reset_index(drop=True)
    lookup={uri:i for i,uri in enumerate(tracks.track_uri)}
    playlists=[list(dict.fromkeys(lookup[t] for t in g.track_uri)) for _,g in assoc.groupby('pid')]
    return tracks,playlists

def features(tracks, subset):
    cols=[c for c in tracks if c not in EXCLUDED and (pd.api.types.is_numeric_dtype(tracks[c]) or c=='explicit')]
    if subset=='audio': cols=[c for c in AUDIO if c in cols]
    if len(cols)<3: raise ValueError(f'Only {len(cols)} usable features in {subset}')
    x=tracks[cols].copy()
    if 'explicit' in x: x['explicit']=x['explicit'].astype(str).str.lower().isin(['true','1']).astype(float)
    x=x.apply(pd.to_numeric,errors='coerce')
    # Unsupervised transductive feature scaling: no playlist membership or labels used.
    x=x.replace([np.inf,-np.inf],np.nan)
    x=x.fillna(x.median()).fillna(0)
    x=StandardScaler().fit_transform(x).astype('float32')
    return x,cols

def split(playlists, seed):
    rng=np.random.default_rng(seed)
    ids=rng.permutation(len(playlists)); cut=int(.8*len(ids))
    return [playlists[i] for i in ids[:cut]], [playlists[i] for i in ids[cut:]]

def completion_queries(test, seed, fraction=.2):
    rng=np.random.default_rng(seed); q=[]
    for p in test:
        shuffled=rng.permutation(p).tolist(); n=max(1,int(round(len(p)*fraction)))
        q.append((shuffled[n:],set(shuffled[:n])))
    return [(a,b) for a,b in q if a and b]

def cold_protocol(train,test,seed,fraction=.2):
    """Hold out 20% of unique training-song IDs, remove from all train playlists.
    Evaluate ONLY test playlists that contain held-out IDs; never train on held-out IDs.
    """
    rng=np.random.default_rng(seed)
    unique=np.array(sorted({t for p in train for t in p}),dtype=int)
    if len(unique)<10: raise ValueError('Insufficient training songs')
    held=set(rng.choice(unique,size=max(1,int(round(len(unique)*fraction))),replace=False).tolist())
    filtered=[[t for t in p if t not in held] for p in train]
    filtered=[p for p in filtered if len(p)>=2]
    queries=[([t for t in p if t not in held],set(p)&held) for p in test]
    queries=[(a,b) for a,b in queries if a and b]
    assert not any(t in held for p in filtered for t in p)
    return filtered,queries,held

def collab_index(train):
    counts=Counter(); co=defaultdict(Counter)
    for p in train:
        u=set(p); counts.update(u)
        for i in u: co[i].update(u-{i})
    return {i:{j:v/np.sqrt(counts[i]*counts[j]) for j,v in js.items()} for i,js in co.items()}

def evaluate(x, queries, train, k=10, weight=.5, candidate_filter=None):
    """Candidate filter limits cold-start recommendations to held-out song IDs.
    Audio neighbors use cosine similarity, excluding all observed songs.
    """
    x=np.asarray(x,dtype=np.float32)
    norms=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8); x=x/norms
    candidate_ids=np.array(sorted(candidate_filter) if candidate_filter is not None else range(len(x)),dtype=int)
    if not len(candidate_ids): raise ValueError('Empty candidate catalog')
    nn=NearestNeighbors(n_neighbors=min(len(candidate_ids),200),metric='cosine').fit(x[candidate_ids])
    collab=collab_index(train)
    scores={name:[] for name in ('audio','collaborative','hybrid')}
    for observed,hidden in queries:
        if not observed or not hidden: continue
        seeds=observed[:30]; distances,neighbors=nn.kneighbors(x[seeds]); a=defaultdict(float); c=defaultdict(float)
        for row,dist in zip(neighbors,distances):
            for j,d in zip(row,dist): a[int(candidate_ids[j])]+=max(0.,1.-float(d))
        for s in seeds:
            for j,v in collab.get(s,{}).items(): c[j]+=v
        exclude=set(observed)
        def norm(d):
            d={i:v for i,v in d.items() if i not in exclude and (candidate_filter is None or i in candidate_filter) and v>0}
            m=max(d.values(),default=0)
            return {i:v/m for i,v in d.items()} if m else {}
        a=norm(a); c=norm(c)
        h={i:weight*a.get(i,0)+(1-weight)*c.get(i,0) for i in a.keys()|c.keys()}
        for name,sc in [('audio',a),('collaborative',c),('hybrid',h)]:
            ranking=sorted(sc,key=lambda i:(-sc[i],i))[:k]
            hits=len(set(ranking)&hidden)
            scores[name].append((float(hits>0),hits/len(hidden),hits/k))
    out={}
    for name,rows in scores.items():
        arr=np.asarray(rows,dtype=float)
        out[name]={'hit_rate_at_10':float(arr[:,0].mean()) if len(arr) else None,
                   'recall_at_10':float(arr[:,1].mean()) if len(arr) else None,
                   'precision_at_10':float(arr[:,2].mean()) if len(arr) else None,
                   'n_test_playlists':len(rows)}
    return out

def cluster_benchmark(x,seed,ks,sample_size,do_hdbscan=True):
    rng=np.random.default_rng(seed); ix=rng.choice(len(x),min(len(x),sample_size),replace=False)
    z=x[ix]; records=[]; labels_best=None; best=-np.inf
    for k in ks:
        if k>=len(z): continue
        models={'kmeans':lambda:KMeans(n_clusters=k,n_init=10,random_state=seed).fit_predict(z),
                'gmm':lambda:GaussianMixture(n_components=k,covariance_type='diag',reg_covar=1e-4,random_state=seed).fit_predict(z)}
        for name,fn in models.items():
            start=time.perf_counter()
            try:
                labels=fn(); row=cluster_scores(z,labels)
                if row:
                    row.update(method=name,k=k,runtime_seconds=round(time.perf_counter()-start,3)); records.append(row)
                    if name=='kmeans' and row['silhouette']>best: best=row['silhouette']; labels_best=(ix,labels,k)
            except Exception as exc: warnings.warn(f'{name} k={k} failed: {exc}')
    if do_hdbscan:
        try:
            from sklearn.cluster import HDBSCAN
            for m in (5,10,20):
                start=time.perf_counter(); labels=HDBSCAN(min_cluster_size=m).fit_predict(z)
                row=cluster_scores(z,labels)
                if row: row.update(method='hdbscan',k=None,min_cluster_size=m,runtime_seconds=round(time.perf_counter()-start,3));records.append(row)
        except ImportError: warnings.warn('HDBSCAN unavailable; update scikit-learn')
    return records,labels_best

def cluster_scores(x,labels):
    labels=np.asarray(labels); mask=labels!=-1
    ncl=len(set(labels[mask])); noise=int((~mask).sum())
    if ncl<2 or mask.sum()<=ncl: return None
    # HDBSCAN scores on assigned (non-noise) points only; noise fraction always reported.
    return {'clusters':ncl,'silhouette':float(silhouette_score(x[mask],labels[mask],sample_size=min(1000,mask.sum()),random_state=42)),
            'davies_bouldin':float(davies_bouldin_score(x[mask],labels[mask])),
            'calinski_harabasz':float(calinski_harabasz_score(x[mask],labels[mask])),
            'noise_fraction':noise/len(labels),'assigned_tracks':int(mask.sum())}

def plot_results(out, folder):
    folder.mkdir(parents=True,exist_ok=True)
    def save(name): plt.tight_layout();plt.savefig(folder/name,dpi=180,bbox_inches='tight');plt.close()
    for subset,record in out['experiments'].items():
        loss=record['loss'];plt.figure(figsize=(7,4));plt.plot(range(1,len(loss)+1),loss,marker='o');plt.xlabel('Epoch');plt.ylabel('Contrastive loss');plt.title(f'{subset}: training loss');save(f'{subset}_loss.png')
        fig,ax=plt.subplots(figsize=(8,4)); names=['audio','collaborative','hybrid']; rep=['raw','pca','learned']; width=.25
        for i,r in enumerate(rep):
            vals=[record['standard'][r][m]['hit_rate_at_10']*100 for m in names]
            ax.bar(np.arange(3)+(i-1)*width,vals,width,label=r)
        ax.set_xticks(range(3),names);ax.set_ylabel('Hit Rate@10 (%)');ax.set_title(f'{subset}: test playlist completion');ax.legend();save(f'{subset}_hit_rate.png')
        fig,ax=plt.subplots(figsize=(7,4));
        for r in rep:
            rows=[x for x in record['clusters'][r] if x['method']=='kmeans']
            ax.plot([x['k'] for x in rows],[x['silhouette'] for x in rows],marker='o',label=r)
        ax.set_xlabel('Number of clusters (k)');ax.set_ylabel('Silhouette (higher better)');ax.set_title(f'{subset}: K-Means k selection');ax.legend();save(f'{subset}_k_selection.png')
        fig,ax=plt.subplots(figsize=(7,4));
        for r in ['raw','learned']:
            v=record['cold_start'][r]['audio']['hit_rate_at_10'];ax.bar(r,100*v if v is not None else 0)
        ax.set_ylabel('Hit Rate@10 (%)');ax.set_title(f'{subset}: cold-start, held-out candidates only');save(f'{subset}_cold_start.png')
        fig,ax=plt.subplots(figsize=(8,4))
        for r in rep:
            rows=[v for v in record['clusters'][r] if v['method']=='kmeans']
            ax.plot([v['k'] for v in rows],[v['runtime_seconds'] for v in rows],marker='.',label=r)
        ax.set_xlabel('k');ax.set_ylabel('Fit + metric computation (seconds)');ax.set_title(f'{subset}: K-Means runtime comparison');ax.legend();save(f'{subset}_runtime.png')
        fig,ax=plt.subplots(figsize=(8,4))
        for r in rep:
            rows=[v for v in record['clusters'][r] if v['method']=='kmeans']
            ax.plot([v['k'] for v in rows],[v['davies_bouldin'] for v in rows],marker='.',label=r)
        ax.set_xlabel('k');ax.set_ylabel('Davies–Bouldin (lower better)');ax.set_title(f'{subset}: clustering compactness');ax.legend();save(f'{subset}_davies_bouldin.png')
        z=np.asarray(record['plot_xy']); labels=np.asarray(record['plot_labels'])
        fig,ax=plt.subplots(figsize=(7,5));ax.scatter(z[:,0],z[:,1],c=labels,s=8,cmap='tab20',alpha=.7)
        ax.set_xlabel('PCA component 1');ax.set_ylabel('PCA component 2');ax.set_title(f'{subset}: learned-embedding K-Means labels projected to 2D');save(f'{subset}_clusters_2d.png')

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,default=Path('data'));p.add_argument('--output-dir',type=Path,default=Path('results_v2'))
    p.add_argument('--max-playlists',type=int,default=3000);p.add_argument('--epochs',type=int,default=10);p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--cluster-samples',type=int,default=1200);p.add_argument('--k-min',type=int,default=2);p.add_argument('--k-max',type=int,default=30)
    p.add_argument('--feature-sets',choices=['audio','all','both'],default='both');p.add_argument('--no-hdbscan',action='store_true')
    args=p.parse_args();assert 2<=args.k_min<=args.k_max<args.cluster_samples
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    tracks,playlists=load_raw(args.data_dir,args.max_playlists,args.seed)
    train,test=split(playlists,args.seed); normal_q=completion_queries(test,args.seed+1)
    cold_train,cold_q,held=cold_protocol(train,test,args.seed+2,.2)
    if not cold_q: raise ValueError('No cold-start test playlists; increase max-playlists')
    out={'protocol':{'seed':args.seed,'train_playlists':len(train),'test_playlists':len(test),'tracks':len(tracks),'cold_heldout_songs':len(held),
                     'cold_test_playlists':len(cold_q),'cold_holdout_fraction':.2,'test_hidden_fraction':.2,
                     'note':'Feature scaling/PCA use all track audio features (transductive, no playlist labels). Encoder trained on training playlists only.'},'experiments':{}}
    subsets=['audio','all'] if args.feature_sets=='both' else [args.feature_sets]
    for subset in subsets:
        print(f'Running {subset} feature set',flush=True)
        x,cols=features(tracks,subset)
        # Normal encoder must train on unmodified train playlists; cold encoder is separate.
        model,emb=train_encoder(x,train,args.seed,args.epochs,args.batch_size,'cuda' if torch.cuda.is_available() else 'cpu')
        pca=PCA(n_components=min(10,x.shape[1],len(x)-1),random_state=args.seed).fit_transform(x).astype('float32')
        standard={r:evaluate(z,normal_q,train) for r,z in [('raw',x),('pca',pca),('learned',emb)]}
        cold_model,cold_emb=train_encoder(x,cold_train,args.seed+7,args.epochs,args.batch_size,'cuda' if torch.cuda.is_available() else 'cpu')
        cold={r:evaluate(z,cold_q,cold_train,candidate_filter=held) for r,z in [('raw',x),('learned',cold_emb)]}
        clusters={};best=None
        for name,z in [('raw',x),('pca',pca),('learned',emb)]:
            rows,selection=cluster_benchmark(z,args.seed,range(args.k_min,args.k_max+1),args.cluster_samples,not args.no_hdbscan)
            clusters[name]=rows
            if name=='learned': best=selection
        if best:
            ix,labels,k=best
            xy=PCA(n_components=2,random_state=args.seed).fit_transform(emb[ix])
        else: xy=np.zeros((1,2));labels=np.zeros(1)
        record={'features':cols,'standard':standard,'cold_start':cold,'clusters':clusters,
                'plot_xy':xy.tolist(),'plot_labels':np.asarray(labels).tolist(),'loss':[]}
        # Existing encoder training prints loss but does not return it; don't fabricate loss values.
        out['experiments'][subset]=record
        args.output_dir.mkdir(parents=True,exist_ok=True)
        torch.save({'state_dict':model.state_dict(),'features':cols},args.output_dir/f'encoder_{subset}.pt')
        np.save(args.output_dir/f'embeddings_{subset}.npy',emb)
    # Remove plot data from JSON after creating figures; loss plot only if loss history is provided.
    for record in out['experiments'].values():
        if not record['loss']: record['loss_note']='Existing train_encoder prints loss but does not return history; see terminal output.'
    plot_results_no_loss(out,args.output_dir/'figures')
    for record in out['experiments'].values(): record.pop('plot_xy');record.pop('plot_labels');record.pop('loss')
    (args.output_dir/'metrics_v2.json').write_text(json.dumps(out,indent=2))
    pd.DataFrame([dict(feature_set=s,representation=r,method=m,**v) for s,d in out['experiments'].items() for r,methods in d['standard'].items() for m,v in methods.items()]).to_csv(args.output_dir/'recommendation_metrics.csv',index=False)
    pd.DataFrame([dict(feature_set=s,representation=r,**v) for s,d in out['experiments'].items() for r,rows in d['clusters'].items() for v in rows]).to_csv(args.output_dir/'clustering_metrics.csv',index=False)
    print('Saved:',args.output_dir.resolve());print('SUMMARY:')
    for s,d in out['experiments'].items():
        for r in ('raw','pca','learned'): print(s,r,'audio hit@10',d['standard'][r]['audio']['hit_rate_at_10'])

def plot_results_no_loss(out,folder):
    # Avoid inventing a training-loss curve: existing trainer only prints loss.
    for rec in out['experiments'].values(): rec['loss']=[float('nan')]
    plot_results(out,folder)
    for rec in out['experiments'].values(): rec['loss']=[]
    for f in folder.glob('*_loss.png'): f.unlink()

if __name__=='__main__': main()
