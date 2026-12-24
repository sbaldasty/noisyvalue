"""One parish: its tree of areas, all PL94 measurements as 252-cell vectors, published cells as truth"""
import os, sys, numpy as np, pandas as pd, polars as pl
S=os.environ.get("PROTOTYPE_DATA","data/prototypes/"); CO=sys.argv[1]; R="data/2020-pl94-nmf-parquets/US_Person_PL_PROD/"
k=dict(sep="|",header=None,dtype=str,encoding="latin1")
g=pd.read_csv("data/redistricting/lageo2020.pl",usecols=[2,7,9,14,77,92,93],**k); g=g[g[2]=="750"]; g["vtd"]=g[14]+g[77]; vnames=np.unique(g.vtd)
g=g[g[9].str.startswith(CO)].set_index(7); place=g.set_index(9)[["vtd",92,93]]; g=g[9]
f1=pd.read_csv("data/redistricting/la000012020.pl",**k).set_index(4).loc[g.index].iloc[:,4:].astype(int).to_numpy()
f2=pd.read_csv(S+"la000022020.pl",**k).set_index(4).loc[g.index].iloc[:,4:].astype(int).to_numpy()
l1=[i for i in range(71) if i+1 not in (1,2,9,10,26,47,63,70)]; l2=[i for i in range(73) if i+1 not in (1,2,3,4,11,12,28,49,65,72)]
def split(p1,p2):
    assert (p1[:,0]==p2[:,0]).all() and (p1[:,l1].sum(1)==p1[:,0]).all() and (p2[:,l2].sum(1)==p2[:,2]).all()
    n=p2[:,l2]; h=p1[:,l1]-n; assert h.min()>=0; return np.stack([n,h],1)
allp=split(f1[:,:71],f1[:,71:144]); adult=split(f2[:,:71],f2[:,71:144]); assert (allp-adult).min()>=0
cells=np.stack([allp-adult,adult],1).reshape(len(g),252); truth=dict(zip(g,cells))          # age x hispanic x race
def read(level,kind):
    s=pl.scan_parquet(R+f"{level}.parquet/{kind}/**/*.parquet",hive_partitioning=True)
    if "State" in s.collect_schema(): s=s.filter(pl.col("State").cast(pl.Int64)==22)
    return s
b=read("Block","Constraint").filter((pl.col("query_name")=="hhgq_total_ub_con")&pl.col("geocode").str.slice(15,5).is_in([CO])).select("geocode","value").collect()
if len(b)==0: raise SystemExit("geocode layout: "+str(read("Block","Constraint").head(1).collect()["geocode"][0]))
codes=b["geocode"].to_list(); print("blocks with constraints",len(codes),"published blocks",len(g),codes[0])
pre={len(c) for l in ("County","Tract","Block_Group") for c in read(l,"DPQuery").select("geocode").unique().collect()["geocode"]}; print("prefix lengths",pre)
up=sorted({c[:n] for c in codes for n in pre})
Q={}; UB={}
for l in ("County","Tract","Block_Group","Block"):
    want=codes if l=="Block" else up
    d=read(l,"DPQuery").filter(pl.col("geocode").is_in(want)).select("geocode","query_name","query_shape","value","variance").collect()
    for geo,n,sh,v,s in d.rows(): Q.setdefault(geo,{})[n]=(tuple(sh),np.array(v,float),float(s))
    for geo,v in read(l,"Constraint").filter((pl.col("query_name")=="hhgq_total_ub_con")&pl.col("geocode").is_in(want)).select("geocode","value").collect().rows(): UB[geo]=np.array(v)>0
units=sorted(Q,key=lambda c:(len(c),c)); ix={c:i for i,c in enumerate(units)}; n=len(units)
def anc(c):
    for m in range(len(c)-1,0,-1):
        if c[:m] in ix: return ix[c[:m]]
    return -1
par=np.array([anc(c) for c in units]); print("units",n,"roots",(par<0).sum(),"children of blocks?",np.bincount([len(c) for c in units])[[*sorted({len(c) for c in units})]])
A=np.eye(2); names=sorted({q for c in Q.values() for q in c}); print(names)
def mat(sh):   # 252 -> query cells without hhgq
    a=[np.ones((1,m)) if s==1 else np.eye(m) for s,m in zip(sh[1:],(2,2,63))]; return np.kron(np.kron(a[0],a[1]),a[2])
P=np.zeros((n,len(names))); H=np.zeros((n,252)); M={}
for c,i in ix.items():
    ub=UB[c]; lev=np.flatnonzero(ub)
    for j,q in enumerate(names):
        sh,v,s=Q[c][q]; m=M.setdefault(q,mat(sh)); v=v.reshape(sh[0],-1)
        if sh[0]==1: y,nv=v[0],s
        elif sh[0]==8: y,nv=v[lev].sum(0),s*len(lev)
        else:   # household, institutional, other
            on=[0]+([1] if ub[1:5].any() else [])+([2] if ub[5:].any() else []); y,nv=v[on].sum(0),s*len(on)
        P[i,j]=1/nv; H[i]+=m.T@y/nv
isleaf=np.ones(n,bool); isleaf[par[par>=0]]=False
lf=np.array([ix[c] if c in ix else anc(c) for c in codes]); bgeo=np.array([c[15:26]+c[27:] for c in codes])
assert isleaf[lf].all(),(~isleaf[lf]).sum()
T=np.zeros((n,252)); np.add.at(T,lf,np.array([truth[x] for x in bgeo]))
miss=set(g)-set(bgeo); print("published people in blocks without rows",sum(truth[x].sum() for x in miss),"leaves",isleaf.sum(),"people",T.sum(),"GQ possible in",sum(UB[c][1:].any() for c in codes))
print("cells>0 per leaf",np.percentile((T[isleaf]>0).sum(1),[10,50,90]),"share of cells empty",(T[isleaf]==0).mean().round(4),"variances block",1/P[lf[0]])
np.savez(S+f"c{CO}.npz",par=par,P=P,H=H,truth=T,leaf=isleaf,names=names,block=bgeo,precinct=np.searchsorted(vnames,place.vtd[bgeo]),xy=place.loc[bgeo,[93,92]].to_numpy(float),unit=lf,M=np.array([M[q].T@M[q] for q in names]),MT=np.concatenate([M[q] for q in names]),rows=[len(M[q]) for q in names])
