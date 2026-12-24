"""Cells of a block share an unknown size: x_bc | s_b ~ p(. | rate of c in the group * s_b), size and p learned"""
import sys; MODE=sys.argv[3]; sys.argv=sys.argv[:3]
from cexp import *
class Tree2(Tree):
    def __init__(s,*a): super().__init__(*a); s.pos=np.full(s.n,-1); s.pos[s.leaves]=np.arange(len(s.leaves))
    def solve2(s,site,nu,W=None,cav=True):
        n,C=s.n,s.C; m=np.zeros((n,C)); mS=np.zeros((n,C)); G_={};F={};V={};IK={}; k_=W.shape[1] if W is not None else 1; c={};f=np.zeros((n,k_)); I=np.eye(C); s.fixed=0
        def up(u):
            k=s.kids[u]; S=np.zeros((C,C)); cS=np.zeros((C,k_)); lv=k[s.leaf[k]]
            if len(lv):
                A=s.L[s.kind[lv]]+site[s.pos[lv]]; i=np.arange(C)
                try: np.linalg.cholesky(A)
                except np.linalg.LinAlgError:
                    for a in range(len(lv)):
                        o=site[s.pos[lv[a]]]; d=np.diag(np.diag(o))
                        for sh in (1,.7,.4,.2,0):
                            A[a]=s.L[s.kind[lv[a]]]+np.maximum(d,0)+sh*(o-d) if sh<1 else A[a]
                            if np.linalg.eigvalsh(A[a])[0]>0: break
                        s.fixed+=sh<1
                q=1/np.sqrt(A[:,i,i]); B=np.linalg.inv(A*q[:,:,None]*q[:,None,:])*q[:,:,None]*q[:,None,:]; B=(B+B.transpose(0,2,1))/2
                m[lv]=np.einsum("bij,bj->bi",B,s.h[lv]+nu[lv]); V[u]=(lv,B); S+=B.sum(0)
                if W is not None: r=B.sum(2); cS+=r.T@W[lv]; f[u]+=r.sum(1)@W[lv]**2
            for j in k[~s.leaf[k]]:
                S+=F[j]
                if W is not None: cS+=c[j]; f[u]+=f[j]
            t=m[k].sum(0); R=s.R[s.kind[u]]; G=np.linalg.inv(S+R); G=(G+G.T)/2; K=S@G; y=R@s.h[u]
            G_[u]=G; F[u]=S-K@S; F[u]=(F[u]+F[u].T)/2; m[u]=t+K@(y-t); mS[u]=G@(y-t); IK[u]=I-K
            if W is not None: c[u]=cS-K@cS; f[u]-=np.einsum("ij,ij->j",cS,G@cS)
        for lev in s.inner[::-1]: list(POOL.map(up,lev))
        post=m.copy(); r={};N={}; tv=np.zeros(n); mc=np.zeros((n,C)); vc=np.ones((n,C))
        def down(u):
            p=s.par[u]; ru,Nu=(np.zeros(C),np.zeros((C,C))) if p<0 else (r[p],N[p])
            post[u]=m[u]+F[u]@ru; r[u]=mS[u]+IK[u].T@ru; N[u]=G_[u]+IK[u].T@Nu@IK[u]
            if u in V:
                lv,B=V[u]; post[lv]=m[lv]+B@r[u]; a=B.sum(2); tv[lv]=a.sum(1)-np.einsum("bi,ij,bj->b",a,N[u],a)
                if cav:   # what everything but the site says of a block
                    Pp=np.linalg.solve(I-N[u]@B,np.broadcast_to(N[u],B.shape)); Pp=(Pp+Pp.transpose(0,2,1))/2
                    Vc=np.linalg.inv(s.L[s.kind[lv]]+Pp); vc[lv]=np.einsum("bii->bi",Vc); h=s.h[lv]+r[u]+np.einsum("bij,bj->bi",Pp,post[lv]); mc[lv]=np.einsum("bij,bj->bi",Vc,h)
        for lev in s.inner: list(POOL.map(down,lev))
        s.fvar=f[np.flatnonzero(s.par<0)].sum(0); return post,mc,vc,tv
J=11; mid=J//2; K0=21   # sizes 2^-5..2^5 times the group's average; classes of rate 2^(k-11)
def joint(mc,vc,cls0,p,ps):
    """Tilted mean, own variance, and spread over sizes, of each block's cells; EM masses"""
    X=p.shape[1]; hw=int(np.ceil(6*np.sqrt(vc.max())))+1; o=np.arange(-hw,hw+1); nb,C=mc.shape; B=len(edges)-1; binof=np.searchsorted(edges,np.arange(X),"right")-1
    mt=np.zeros((nb,C)); D=np.zeros((nb,C)); U=np.zeros((nb,C,J)); wt=np.zeros((nb,J))
    def one(b):
        base=np.maximum(np.round(mc[b]).astype(int),0); x=base[...,None]+o; xx=np.clip(x,0,X-1); g=np.exp(-.5*(x-mc[b][...,None])**2/vc[b][...,None]); g[(x<0)|(x>=X)]=0; g+=0; g/=g.sum(-1,keepdims=True)
        Z=np.zeros((len(b),C,J)); M=Z.copy(); Q=Z.copy(); mass=np.zeros((K0,B)); lin=xx.astype(np.int64)
        for j in range(J):
            k=np.clip(cls0[b]+j-mid,0,K0-1)[...,None]; e=g*p[k,lin]; z=e.sum(-1); Z[...,j]=z; e/=z[...,None]; M[...,j]=(e*x).sum(-1); Q[...,j]=(e*(x-M[...,j][...,None])**2).sum(-1)
        lw=np.log(ps)+np.log(Z).sum(1); lw-=lw.max(1,keepdims=True); w=np.exp(lw); w/=w.sum(1,keepdims=True)
        for j in range(J):
            s=np.flatnonzero(w[:,j]>1e-3)
            if len(s):
                k=np.clip(cls0[b[s]]+j-mid,0,K0-1)[...,None]; e=g[s]*p[k,lin[s]]*(w[s,j][:,None]/Z[s,:,j])[...,None]; mass+=np.bincount((k*B+binof[lin[s]]).ravel(),e.ravel(),K0*B).reshape(K0,B)
        mt[b]=(M*w[:,None]).sum(-1); D[b]=(Q*w[:,None]).sum(-1); U[b]=(M-mt[b][...,None])*np.sqrt(w)[:,None]; wt[b]=w; return mass
    return mt,D,U,wt,sum(POOL.map(one,np.array_split(np.arange(nb),max(nb//16,1))))
def run(t,iters,damp=.6):
    C=t.C; nl=len(lv); site=np.zeros((nl,C,C)); nu=np.zeros((n,C)); pr=par[lv]; nk=np.bincount(pr,minlength=n)[pr]; m,mc,vc,tv=t.solve2(site,nu)
    lam=2.0**(np.arange(K0)-11); q=np.minimum(lam,.9)*np.minimum(1,.4+lam/9); md=(edges[:-1]+edges[1:]-1)/2; g=np.exp(-md/np.maximum(lam/q,.5)[:,None])*wid; g[:,0]=0; g/=g.sum(1,keepdims=True); w=g*q[:,None]; w[:,0]=1-q
    ps=np.exp(-.5*((np.arange(J)-mid)/1.5)**2); ps/=ps.sum(); i=np.arange(C)
    for it in range(iters):
        if it<iters//2: cls0=np.clip(np.round(np.log2(np.maximum(m[pr],2e-4)/nk[:,None])).astype(int)+11,-mid,K0+mid)
        mt,D,U,wt,mass=joint(mc[lv],vc[lv],cls0,np.repeat(w/wid,wid,axis=1)+1e-300,ps); D=np.maximum(D,1e-4)
        # partial pooling with neighbouring rates keeps rare classes sensible
        w=mass+.02*w; w/=w.sum(1,keepdims=True); ps=wt.mean(0)+1e-4; ps/=ps.sum()
        if os.environ.get("ORACLE"):   # priors counted from the true cells instead of learned
            x=T[lv].astype(int); bi=np.searchsorted(edges,x,"right")-1; w=np.full((K0,len(edges)-1),1e-6)
            for j in range(J): np.add.at(w,(np.clip(cls0+j-mid,0,K0-1).ravel(),bi.ravel()),np.repeat(wt[:,j],C))
            w/=w.sum(1,keepdims=True)
        if it%4==3: e=m[lv]-T[lv]; print("  parish total off by",e.sum().round(1),"| cells truly 0:",e[T[lv]==0].sum().round(1),"| others:",e[T[lv]>0].sum().round(1))
        if MODE=="diag": D=D+(U**2).sum(-1); U=U*0
        def upd(b):
            Di=1/D[b]; A=U[b]*Di[...,None]; H=np.linalg.inv(np.eye(J)+np.einsum("bij,bik->bjk",U[b],A)); new=-A@H@A.transpose(0,2,1); new[:,i,i]+=Di
            hn=np.einsum("bij,bj->bi",new,mt[b])-mc[lv[b]]/vc[lv[b]]; new[:,i,i]-=1/vc[lv[b]]
            site[b]+=damp*(new-site[b]); nu[lv[b]]+=damp*(hn-nu[lv[b]])
        list(POOL.map(upd,np.array_split(np.arange(nl),max(nl//16,1))))
        old=m[lv].sum(1); last=it==iters-1; m,mc,vc,tv=t.solve2(site,nu,WW if last else None,cav=not last); ch=np.sqrt(np.mean((m[lv].sum(1)-old)**2))
        if it%4==3: print("  it",it,"change",ch.round(2),"block err",np.sqrt(np.mean((m[lv].sum(1)-pop[lv])**2)).round(2),"not pd",t.fixed,"sizes",ps.round(2),flush=True)
    return m,np.zeros_like(m),tv
if __name__=="__main__":
    a=time.time(); t=Tree2(par,L,kind,H); m,v,tv=run(t,int(os.environ.get("IT","24"))); report("cells, unknown size "+MODE,m,v,tv,t,f"{time.time()-a:.0f}s")
    sd=np.sqrt(t.fvar); pe=(m[lv].sum(1)-pop[lv])@WW[lv]; ok=abs(pe)<1.96*sd; eb=abs(m[lv].sum(1)-pop[lv])<1.96*np.sqrt(tv[lv])+.5; big=pop[lv]>=200
    print(f"   95% intervals contain truth: blocks {eb.mean():.3f}, of 200+ {eb[big].mean():.3f}, precincts {ok[nw:].mean():.3f}, pieces {ok[:nw].mean():.3f}; parish error {(m[lv].sum(1)-pop[lv]).sum():.1f}")
