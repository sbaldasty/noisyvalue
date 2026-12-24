import sys,time; from cell import *; import pandas as pd
S=os.environ.get("PROTOTYPE_DATA","data/prototypes/"); CO,seed=sys.argv[1],int(sys.argv[2]); which=sys.argv[3].split(",") if len(sys.argv)>3 else None
z=np.load(S+f"c{CO}.npz"); par,P,T,leaf=z["par"],z["P"],z["truth"],z["leaf"]; n=len(par); r=np.random.default_rng(abs(seed))
up,kind=np.unique(P.round(9),axis=0,return_inverse=True); kind=kind.ravel(); M=z["M"].astype(float); L=np.einsum("kq,qij->kij",np.array([P[np.flatnonzero(kind==k)[0]] for k in range(len(up))]),M)
if os.environ.get("SHUF"):
    for u in np.unique(par[leaf]):
        c=np.flatnonzero(leaf&(par==u)); T[c]=r.permuted(T[c],axis=0)
full=T.copy()
d=np.array([0]*n)
for i in range(n):
    p=par[i]
    while p>=0: d[i]+=1; p=par[p]
for k in range(d.max(),0,-1): j=np.flatnonzero(d==k); np.add.at(full,par[j],full[j])
MT=z["MT"]; rows=np.repeat(np.arange(len(z["rows"])),z["rows"])
if seed>=0: noise=r.standard_normal((n,len(MT)))/np.sqrt(P[:,rows]); H=((full@MT.T+noise)*P[:,rows])@MT
else: H=z["H"]
# precincts and pieces of plans
vi=z["precinct"]   # number of each block's precinct, in the sorted list of all in the state
if os.path.exists(S+"plans1.npy"): plans=np.load(S+"plans1.npy",mmap_mode="r")[::25][:500].astype(int)   # plans x precincts
else:   # straight cuts through the parish, along precinct lines
    g=pd.DataFrame(z["xy"]).groupby(vi).mean(); rc=np.random.default_rng(0); plans=np.zeros((500,vi.max()+1),int)
    for q in plans: a=rc.uniform(0,np.pi); s=g.to_numpy()@[np.cos(a),np.sin(a)]; q[g.index]=s>rc.choice(s)
pc=[]; pop=T.sum(1)
for q in plans:
    lab=q[vi]
    for x in np.unique(lab):
        w=np.zeros(n); w[z["unit"][lab==x]]=1; s=w@pop
        if .05<s/pop.sum()<.95: pc.append(w)
W=np.unique(np.array(pc),axis=0).T; prec=np.zeros((n,len(np.unique(vi)))); prec[z["unit"],np.unique(vi,return_inverse=True)[1]]=1
split=(prec.sum(1)>1).sum(); WW=np.hstack([W,prec]); nw=W.shape[1]
if __name__=="__main__": print("parish",CO,"seed",seed,"district pieces",nw,"median people",np.median(W.T@pop),"precincts",prec.shape[1],"units shared by precincts",split,flush=True)
one=np.ones(252); Rk=np.linalg.inv(L); tvk=Rk.sum((1,2)); hs=np.einsum("nij,nj->ni",Rk[kind],H).sum(1); lv=np.flatnonzero(leaf)
def report(name,m,v,tv,t,extra=""):
    x=m.sum(1); e=x-pop; pe=(x[lv]-pop[lv])@WW[lv]; sd=np.sqrt(np.maximum(t.fvar,0)); a,s=pe[:nw],sd[:nw]; q,qs=pe[nw:],sd[nw:]
    R=lambda y:np.sqrt(np.mean(np.square(y))); big=pop[lv]>=200; eb=e[lv]
    print(f"{name:26s} block err {R(eb):5.1f} said {np.sqrt(tv[lv].mean()):5.1f} bias(200+) {eb[big].mean():6.1f} | precinct err {R(q):5.1f} said {R(qs):5.1f} z {R(q/qs):.2f} | district piece err {R(a):5.1f} said {R(s):5.1f} z {R(a/s):.2f} p90 {np.percentile(abs(a),90):5.0f} {extra}",flush=True); return R(a)
XM=6000; edges=np.unique(np.r_[0:12,np.round(12*1.25**np.arange(0,29))].astype(int)); edges=edges[edges<XM]; edges=np.r_[edges,XM]; wid=np.diff(edges)
def expand(w): return np.log(np.repeat(w/wid,wid,axis=1)+1e-300)
le=np.r_[-np.inf,np.log([.001,.003,.01,.03,.06,.12,.25,.5,1,2,4,8,16,32,64,128]),np.inf]
def ep(t,mode,size=None,iters=16,damp=.6,oracle=None,verbose=False):
    C=t.C; tau=np.zeros((n,C)); nu=np.zeros((n,C)); m,v,tv=t.solve(tau,nu); K=len(le)-1; w=None; cls=np.zeros((len(lv),C),int)
    if oracle is not None: tau[lv]=np.where(oracle[lv],0,1e4)
    act=np.ones((len(lv),C),bool) if oracle is None else oracle[lv]
    for it in range(iters):
        if mode!="flat0":
            pr=par[lv]; tb=np.maximum(m[lv].sum(1) if size is None else size[lv],.5); st=np.zeros(n); np.add.at(st,pr,tb); share=tb/st[pr]
            nk=np.bincount(pr,minlength=n)
            if "size" in mode: lam=np.maximum(m[pr],1e-4)*share[:,None]
            elif mode=="learned group": lam=np.maximum(m[pr],1e-4)/nk[pr][:,None]
            if mode.startswith("learned") and it<8: cls=np.searchsorted(le,np.log(lam))-1
        if mode.startswith("learned") and w is None:
            mu=np.exp(np.r_[np.log(.0005),(le[1:-2]+le[2:-1])/2,np.log(200)]); mid=(edges[:-1]+edges[1:]-1)/2; g=np.exp(-mid/np.maximum(mu,.3)[:,None])*wid; g[:,0]=0; g/=g.sum(1,keepdims=True)
            p1=np.minimum(mu,.9)[:,None]; w=g*p1; w[:,0]=1-p1[:,0]
        logp=expand(w) if w is not None else np.zeros((K,XM))
        vc=1/np.maximum(1/v[lv]-tau[lv],1e-9); mc=vc*(m[lv]/v[lv]-nu[lv]); a=act
        mt,vt,mass=tilt(mc[a],vc[a],logp,cls[a],edges)
        if w is not None: w=mass+1e-2*w; w/=w.sum(1,keepdims=True)
        vt=np.maximum(vt,1e-4); tc=1/vc[a]; tn=np.maximum(1/vt-tc,1e-6); nn=mt*(tc+tn)-mc[a]*tc
        A=tau[lv];B=nu[lv]; A[a]+=damp*(tn-A[a]); B[a]+=damp*(nn-B[a]); tau[lv]=A; nu[lv]=B
        old=m[lv].sum(1); m,v,tv=t.solve(tau,nu,WW if it==iters-1 else None); ch=np.sqrt(np.mean((m[lv].sum(1)-old)**2))
        if verbose and it%5==4: print("   it",it,"change",ch.round(3),"err",np.sqrt(np.mean((m[lv].sum(1)-pop[lv])**2)).round(2),flush=True)
    return m,v,tv,f"change {ch:.3f}",w
if __name__=="__main__":
    t1=Tree(par,1/tvk[:,None,None],kind,(hs/tvk[kind])[:,None]); t=Tree(par,L,kind,H); z0=np.zeros((n,1))
    def scalar_nonneg():
        tau=np.zeros((n,1));nu=np.zeros((n,1)); m,v,tv=t1.solve(tau,nu)
        for it in range(25):
            vc=1/(1/v[lv]-tau[lv]); mc=vc*(m[lv]/v[lv]-nu[lv]); mt,vt,_=tilt(mc[:,0],vc[:,0],np.zeros((1,XM)),np.zeros(len(lv),int),edges); tc=1/vc[:,0]; tn=np.maximum(1/vt-tc,1e-9); nn=mt*(tc+tn)-mc[:,0]*tc
            tau[lv,0]+=.7*(tn-tau[lv,0]); nu[lv,0]+=.7*(nn-nu[lv,0]); m,v,tv=t1.solve(tau,nu,WW)
        return m,v,tv
    a=time.time(); m,v,tv=t1.solve(z0,z0,WW); report("totals, flat (now)",m,v,tv,t1)
    q=scalar_nonneg(); report("totals, at least 0",*q,t1)
    e=np.zeros((n,252)); m,v,tv=t.solve(e,e,WW); report("cells, flat",m,v,tv,t,f"{time.time()-a:.0f}s")
    grp=np.zeros((n,252),bool); grp[lv]=full[par[lv]]>0
    for name,mode,o in (("cells>=0, empties known","flat0",grp),("cells, at least 0","flat0",None),("cells, learned by group","learned group",None),("cells, learned by gr+size0","learned size0",None)):
        if which and name.split(",")[-1].strip().split()[-1] not in which: continue
        a=time.time(); m,v,tv,x,w=ep(t,mode,oracle=o,size=q[0][:,0] if 'size0' in mode else None); report(name,m,v,tv,t,x+f" {time.time()-a:.0f}s")
