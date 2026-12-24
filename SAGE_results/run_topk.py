"""Frozen SAE feature ablation on the uploaded reduced BigVul experiment.
Usage: python run_topk.py /path/to/SAGE-reproduction.zip --out results
"""
import argparse, csv, io, json, platform, zipfile
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, matthews_corrcoef, precision_score, recall_score, confusion_matrix
import sklearn

KS = [16, 32, 64, 128, 220]
SEEDS = [42, 43, 44]
ROOT = "SAGE-reproduction/"
BASE = "outputs/bigvul_stage2/"
class RepositoryFiles:
    """Read the same archive entries from an unpacked repository."""

    def __init__(self, directory):
        self.directory = directory

    def read(self, name):
        return (self.directory / Path(name).relative_to(ROOT)).read_bytes()


def load_split(z, split):
    rows = [json.loads(s) for s in z.read(ROOT+f"data/bigvul_stage2/{split}.jsonl").splitlines()]
    vectors = []
    for row in rows:
        path = ROOT+BASE+f"fp16_4096_layers_4_6_8/{split}/{row['id']}.npz"
        with np.load(io.BytesIO(z.read(path))) as f:
            assert int(f["id"]) == row["id"] and int(f["target"]) == row["target"]
            x = f["layer_6_last_token"].astype(np.float32)
            assert x.shape == (4096,) and np.isfinite(x).all()
            vectors.append(x)
    return rows, torch.from_numpy(np.stack(vectors)), np.array([r["target"] for r in rows])

def rank_features(a, y):
    pos, neg = a[y==1], a[y==0]
    pm, nm = pos.mean(0), neg.mean(0)
    eligible = ((pos>0).mean(0) > (neg>0).mean(0)) & (pm > nm)
    ids = np.flatnonzero(eligible)
    return ids[np.lexsort((ids, -pm[ids]))]

def bootstrap_ranks(a,y,seed):
    rng = np.random.default_rng(seed)
    pos,neg = np.flatnonzero(y==1),np.flatnonzero(y==0)
    ranks=[]
    for _ in range(20):
        ids=np.r_[rng.choice(pos,len(pos)//2,replace=True),
                  rng.choice(neg,len(neg)//2,replace=True)]
        ranks.append(rank_features(a[ids],y[ids]))
    return ranks

def frequency_rank(ranks,k,width):
    counts=np.zeros(width,dtype=int)
    sums=np.zeros(width,dtype=float)
    for r in ranks:
        picked=r[:k]
        counts[picked]+=1
        sums[picked]+=np.arange(1,len(picked)+1)
    eligible=np.flatnonzero(counts)
    if len(eligible)<k:
        raise ValueError(f"Only {len(eligible)} eligible for K={k}")
    average=sums[eligible]/counts[eligible]
    return eligible[np.lexsort((eligible,average,-counts[eligible]))][:k]

def calibrate(scores, y):
    # optimize on original training labels only; not an independent calibration set
    probs=np.linspace(.1,.9,100)
    thresholds=np.r_[0.,np.log(probs/(1-probs))]
    pred=scores[:,None]>thresholds
    tp=(pred & (y[:,None]==1)).sum(0)
    fp=(pred & (y[:,None]==0)).sum(0)
    fn=(y==1).sum()-tp
    tn=(y==0).sum()-fp
    denom=np.sqrt((tp+fp).astype(float)*(tp+fn)*(tn+fp)*(tn+fn))
    mcc=np.divide(tp*tn-fp*fn,denom,out=np.zeros_like(denom),where=denom>0)
    return thresholds[np.argmax(mcc)]

def evaluate(train_logits,valid_logits,y,t):
    cut=calibrate(train_logits,y)
    auc=roc_auc_score(t,valid_logits)
    record={}
    for name,th in [('fixed',0.),('train_calibrated',cut)]:
        pred=valid_logits>th
        tn,fp,fn,tp=confusion_matrix(t,pred,labels=[0,1]).ravel()
        record.update({f'{name}_mcc':matthews_corrcoef(t,pred),
            f'{name}_precision':precision_score(t,pred,zero_division=0),
            f'{name}_recall':recall_score(t,pred,zero_division=0),
            f'{name}_tn':int(tn),f'{name}_fp':int(fp),f'{name}_fn':int(fn),f'{name}_tp':int(tp)})
    return dict(auc=auc,threshold=float(1/(1+np.exp(-cut))),**record)

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--out',type=Path,default=Path('results'))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    source = (nullcontext(RepositoryFiles(args.archive)) if args.archive.is_dir()
              else zipfile.ZipFile(args.archive))
    with source as z:
        tr,x,y=load_split(z,'train')
        va,v,t=load_split(z,'valid')
        for field in ['id','commit_id','processed_func']:
            assert not ({r[field] for r in tr}&{r[field] for r in va}),field
        sd=torch.load(io.BytesIO(z.read(ROOT+BASE+'width4096_seed42/supervised.pt')),weights_only=True,map_location='cpu')
    def encode(x):
        return torch.relu(torch.nn.functional.linear(x,sd['sae.encoder.weight'],sd['sae.encoder.bias'])-sd['sae.threshold']).numpy()
    a,b=encode(x),encode(v)
    w=(sd['classifier.weight'][1]-sd['classifier.weight'][0]).numpy()
    bias=float(sd['classifier.bias'][1]-sd['classifier.bias'][0])
    width=len(w)
    records=[];selections=[]
    def run(method,k,seed,rep,ids):
        result=evaluate(a[:,ids]@w[ids]+bias,b[:,ids]@w[ids]+bias,y,t)
        records.append(dict(method=method,k=k,checkpoint_seed=42,resample_seed=seed,repeat=rep,**result))
        if method != 'random':
            selections.append(dict(method=method,k=k,resample_seed=seed,features=' '.join(map(str,ids))))
    run('full',width,42,0,np.arange(width))
    ranked=rank_features(a,y)
    assert len(ranked)>=max(KS)
    boot={s:bootstrap_ranks(a,y,s) for s in SEEDS}
    for k in KS:
        run('single',k,42,0,ranked[:k])
        for seed in SEEDS:
            run('frequency',k,seed,0,frequency_rank(boot[seed],k,width))
        rng=np.random.default_rng(42+k)
        for rep in range(50):
            run('random',k,42+k,rep,rng.choice(width,k,replace=False))
        print('Finished K=',k,flush=True)
    write_csv(args.out/'topk_runs.csv',records)
    write_csv(args.out/'selected_features.csv',selections)
    summary=[]
    for method,k in dict.fromkeys((r['method'],r['k']) for r in records):
        rows=[r for r in records if (r['method'],r['k'])==(method,k)]
        row=dict(method=method,k=k,n=len(rows),retained_pct=100*k/width)
        for key in ['auc','fixed_mcc','fixed_precision','fixed_recall','train_calibrated_mcc','train_calibrated_precision','train_calibrated_recall']:
            vals=[r[key] for r in rows]
            row[key+'_mean']=float(np.mean(vals))
            row[key+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else ''
        summary.append(row)
    write_csv(args.out/'topk_summary.csv',summary)
    overlaps=[]
    from itertools import combinations
    for k in KS:
        sets=[set(frequency_rank(boot[s],k,width)) for s in SEEDS]
        single=set(ranked[:k])
        vals=[len(a&b)/len(a|b) for a,b in combinations(sets,2)]
        overlaps.append(dict(k=k,frequency_pairwise_jaccard_mean=float(np.mean(vals)),frequency_vs_single_jaccard_mean=float(np.mean([len(a&single)/len(a|single) for a in sets]))))
    write_csv(args.out/'selection_stability.csv',overlaps)
    meta=dict(train_count=len(y),validation_count=len(t),train_class_counts=np.bincount(y).tolist(),validation_class_counts=np.bincount(t).tolist(),checkpoint_seed=42,eligible_feature_count=len(ranked),run_count=len(records),feature_width=width,layer=6,bootstrap_repeats=20,random_repeats=50,resample_seeds=SEEDS,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,independent_test_available=False,split_overlap_checks="id, commit_id and exact processed_func disjoint",threshold_calibration="in-sample training only, fixed 0.5 also reported",ranking="positive activation rate and mean greater than negative; rank by positive mean",notes="Operationalization of prior qualitative ranking; not exact paper protocol. Resampling seeds are not independently trained SAE seeds.")
    (args.out/'run_metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2))
if __name__=='__main__':
    main()
