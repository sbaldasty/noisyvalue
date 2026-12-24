import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np
from concurrent.futures import ThreadPoolExecutor
POOL=ThreadPoolExecutor(int(os.environ.get("NT","12")))
class Tree:
    """x_leaf vectors, x_parent = sum of children, Gaussian measurement (L precision, h) per unit; adds diagonal sites at leaves"""
    def __init__(s,par,L,kind,h):   # L: distinct precisions, kind: which one each unit has
        s.par,s.L,s.kind,s.h,s.C=par,L,kind,h,h.shape[1]; s.R=np.linalg.inv(L); s.n=len(par)
        s.kids=[np.flatnonzero(par==i) for i in range(s.n)]; s.leaf=np.array([len(k)==0 for k in s.kids]); s.leaves=np.flatnonzero(s.leaf)
        d=np.zeros(s.n,int)
        for i in range(s.n):
            p=par[i]
            while p>=0: d[i]+=1; p=par[p]
        s.inner=[np.flatnonzero((d==k)&~s.leaf) for k in range(d.max()+1)]
    def solve(s,tau,nu,W=None):
        n,C=s.n,s.C; m=np.zeros((n,C)); mS=np.zeros((n,C)); VS={}; F={}; V={}
        w=None if W is None else W.shape[1]; c={}; f=np.zeros((n,w or 1))
        def up(u):
            k=s.kids[u]; S=np.zeros((C,C)); cS=np.zeros((C,w or 1))
            lv=k[s.leaf[k]]
            if len(lv):
                A=s.L[s.kind[lv]].copy(); i=np.arange(C); A[:,i,i]+=tau[lv]; q=1/np.sqrt(A[:,i,i]); A*=q[:,:,None]*q[:,None,:]
                B=np.linalg.inv(A); B*=q[:,:,None]*q[:,None,:]; B=(B+B.transpose(0,2,1))/2
                m[lv]=np.einsum("bij,bj->bi",B,s.h[lv]+nu[lv]); V[u]=(lv,B); S+=B.sum(0)
                if w: r=B.sum(2); cS+=r.T@W[lv]; f[u]+=r.sum(1)@W[lv]**2
            for j in k[~s.leaf[k]]:
                S+=F[j]
                if w: cS+=c[j]; f[u]+=f[j]
            mS[u]=m[k].sum(0); R=s.R[s.kind[u]]; G=np.linalg.inv(S+R); G=(G+G.T)/2; K=S@G; y=R@s.h[u]
            VS[u]=G; F[u]=S-K@S; F[u]=(F[u]+F[u].T)/2; m[u]=mS[u]+K@(y-mS[u]); mS[u]=G@(y-mS[u])   # keeps innovation
            if w: c[u]=cS-K@cS; f[u]-=np.einsum("ij,ij->j",cS,G@cS)
            s.IK[u]=np.eye(C)-K
        s.IK={}
        for lev in s.inner[::-1]: list(POOL.map(up,lev))
        post=m.copy(); var=np.zeros((n,C)); tv=np.zeros(n); r={};N={}
        def down(u):
            if s.par[u]<0: ru,Nu=np.zeros(C),np.zeros((C,C))
            else:
                ru,Nu=r[s.par[u]],N[s.par[u]]
            post[u]=m[u]+F[u]@ru; Vu=F[u]-F[u]@Nu@F[u]; var[u]=np.diag(Vu); tv[u]=Vu.sum()
            I=s.IK[u]; r[u]=mS[u]+I.T@ru; N[u]=VS[u]+I.T@Nu@I
            if u in V:
                lv,B=V[u]; post[lv]=m[lv]+B@r[u]; BN=B@N[u]; var[lv]=np.einsum("bii->bi",B)-np.einsum("bij,bij->bi",BN,B)
                a=B.sum(2); tv[lv]=a.sum(1)-np.einsum("bi,ij,bj->b",a,N[u],a)
        for lev in s.inner: list(POOL.map(down,lev))
        root=np.flatnonzero(s.par<0); s.fvar=f[root].sum(0) if w else None
        return post,var,tv
def tilt(mc,vc,logp,cls,edges):
    """Moments of N(mc,vc)*p_cls over whole numbers >=0; also posterior mass per class and bin (for EM). p is given per value."""
    X=logp.shape[1]; hw=int(np.ceil(6*np.sqrt(vc.max())))+1; K,B=logp.shape[0],len(edges)-1; binof=np.searchsorted(edges,np.arange(X),"right")-1
    o=np.arange(-hw,hw+1); parts=np.array_split(np.arange(len(mc)),48)
    def one(p):
        base=np.maximum(np.round(mc[p]).astype(int),0); x=base[:,None]+o; bad=(x<0)|(x>=X); xx=np.clip(x,0,X-1)
        l=-.5*(x-mc[p,None])**2/vc[p,None]+logp[cls[p,None],xx]; l[bad]=-np.inf
        g=l.max(1,keepdims=True); e=np.exp(l-g); z=e.sum(1,keepdims=True); e/=z; mt=(e*x).sum(1); vt=(e*(x-mt[:,None])**2).sum(1)
        return mt,vt,np.bincount((cls[p,None]*B+binof[xx]).ravel(),e.ravel(),K*B)
    r=list(POOL.map(one,parts)); return np.concatenate([a[0] for a in r]),np.concatenate([a[1] for a in r]),sum(a[2] for a in r).reshape(K,B)
