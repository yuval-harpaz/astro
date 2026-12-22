import numpy as np,sys
from scipy.ndimage import distance_transform_edt as edt, map_coordinates
from scipy.sparse import coo_matrix,diags,vstack
from scipy.sparse.linalg import splu
from concurrent.futures import ThreadPoolExecutor
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S='/media/yuval/PNY/Roman/work/'
z=np.load(S+'seam.npz'); A=z['abs8']; K=z['k8'].copy(); im=z['images']; n=len(im); NN=A.shape[0]
ok=(z['share']>.8)&np.isfinite(A)
sys.path.insert(0,'/home/yuval/astro'); import roman_plot as rp
T=[rp.tile_info('/media/yuval/PNY/Roman/antennae/r01089_p_v06043001001001_180m18%s_f062_coadd.asdf'%c) for c in('x44y35','x45y35','x44y36','x45y36')]
eq,rh=[],[]
for t,q in enumerate(T):
    for i,v in zip(q['images'],q['levels']): e=np.zeros(n+4); e[list(im).index(i)]=1; e[n+t]=1; eq.append(e); rh.append(v)
eq.append(np.r_[np.zeros(n),np.ones(4)]); rh.append(0)
LEV=np.linalg.lstsq(np.array(eq),np.array(rh),rcond=None)[0][:n]
def leveled(a,M):
    t=np.zeros(M.shape,np.float32); c=t.copy()
    for i in range(n): m=(M>>i&1)>0; t+=m*np.float32(LEV[i]); c+=m
    return a-t/np.maximum(c,1)
Kraw=K.copy(); A=leveled(A,Kraw)
# clean region map: small specks take the region around them
from scipy.ndimage import label
for k in np.unique(K):
    l,c=label(K==k); s=np.bincount(l.ravel()); ok&=~((l>0)&(s[l]<400))
idx=edt(~ok,return_distances=False,return_indices=True); K=K[tuple(idx)]
good=ok&(K>0); bits=lambda k:[i for i in range(n) if int(k)>>i&1]
# ---- jumps, piece by piece
W,P=10,32
rows=[]
YY,XX=np.mgrid[:NN,:NN]
near={}
for k in np.unique(K[K>0]):
    m=K==k; d,(iy,ix)=edt(m,return_indices=True); s=m&(d<=W+.5)&(d>1.6); near[k]=(s,d,K[iy,ix],iy,ix)
def measure(img):
    out=[]
    ks=sorted(near)
    for a in ks:
        sa,da,na,iya,ixa=near[a]
        for b in ks:
            if b<=a: continue
            sb,db,nb,iyb,ixb=near[b]
            pa=sa&(na==b)&good; pb=sb&(nb==a)&good
            if pa.sum()<40 or pb.sum()<40: continue
            ca=(iya[pa]//P)*1000+ixa[pa]//P; cb=(iyb[pb]//P)*1000+ixb[pb]//P
            for c in np.intersect1d(np.unique(ca),np.unique(cb)):
                qa,qb=ca==c,cb==c
                if qa.sum()<60 or qb.sum()<60: continue
                v=np.r_[img[pa][qa],img[pb][qb]]; side=np.r_[np.ones(qa.sum()),np.zeros(qb.sum())]
                dd=np.r_[da[pa][qa],-db[pb][qb]]; y=np.r_[YY[pa][qa],YY[pb][qb]]; x=np.r_[XX[pa][qa],XX[pb][qb]]
                al=(y-y.mean())*1.; # along-seam coordinate: position perpendicular to the distance gradient
                G=np.c_[np.ones(len(v)),side,dd,al]
                u=np.ones(len(v))
                for _ in range(12):
                    p=np.linalg.lstsq(G*u[:,None],v*u,rcond=None)[0]; r=v-G@p; sg=1.4826*np.median(abs(r-np.median(r)))+1e-6
                    u=np.where(r>2.5*sg,0,np.where(abs(r)<1.5*sg,1,np.sqrt(1.5*sg/np.maximum(abs(r),1e-9))))
                    if (u>0).sum()<40: break
                try: cov=np.linalg.inv((G*u[:,None]).T@(G*u[:,None]))[1,1]
                except np.linalg.LinAlgError: continue
                out.append((a,b,y.mean(),x.mean(),p[1],sg*np.sqrt(cov)))
    return np.array(out,dtype=[('a','i8'),('b','i8'),('y','f8'),('x','f8'),('j','f8'),('e','f8')])
J=measure(A); J=J[(J['e']<.003)]; print('pieces',len(J),'typical error',np.median(J['e']))

from astropy.wcs import WCS
import re
w=WCS(naxis=2); w.wcs.ctype=['RA---TAN','DEC--TAN']; w.wcs.crval=T[0]['ref']; w.wcs.cdelt=[-T[0]['scale'],T[0]['scale']]; w.wcs.crpix=[0,0]
X0,Y0=min(t['x0'] for t in T),min(t['y0'] for t in T); AFF={}
for t in T:
    tree,_=rp.read_tree(t['path']); e=tree.index('name: s_region'); st=tree.rfind('!table/column',0,e)
    PO=[np.array(p.split()[2:10],float).reshape(4,2) for p in re.findall(r"POLYGON[^,\]']*",tree[st:e].replace('\n',' '))]
    assert len(PO)==len(t["images"]),(len(PO),len(t['images']))
    for i,p in zip(t["images"],PO):
        x,y=w.wcs_world2pix(p[:,0],p[:,1],0); x=(x+1-.5-X0)/8; y=(y+1-.5-Y0)/8
        AFF[list(im).index(i)]=np.linalg.lstsq(np.c_[x,y,np.ones(4)],np.array([[-1,-1],[1,-1],[1,1],[-1,1]],float),rcond=None)[0]
det=[re.search(r'wfi(\d+)',k)[1] for k in im]; dets=sorted(set(det)); dn=[dets.index(d) for d in det]
def uv(i,y,x): return np.stack([x,y,np.ones_like(x)],-1)@AFF[i]
def basis(q,kind):
    u,v=np.clip(q[...,0],-1.02,1.02),np.clip(q[...,1],-1.02,1.02); d=int(kind[0])
    b=[u**i*v**j for i in range(d+1) for j in range(d+1-i) if i+j]
    if 'r' in kind:
        W=float(kind.split('r')[1])
        b+=[np.exp(-(1-g)/W) for g in(u,-u,v,-v)]
    return np.stack(b,-1)
def fit(J,kind,sk=.001,sp=.02):
    m=basis(np.zeros((1,2)),kind).shape[1]; E=np.zeros((len(J),n+m*len(dets)))
    for sg,f in((1,'a'),(-1,'b')):
        for i in range(n):
            h=(J[f]>>i&1)>0; c=np.array([bin(int(k)).count('1') for k in J[f]])[h]
            E[h,i]+=sg/c; o=n+m*dn[i]; E[h,o:o+m]+=sg*basis(uv(i,J['y'][h],J['x'][h]),kind)/c[:,None]
    pri=np.diag(np.r_[np.ones(n)/sk,np.ones(m*len(dets))/sp]); w=1/np.hypot(J['e'],.0004); u=np.ones(len(J))
    for _ in range(15):
        p=np.linalg.lstsq(np.vstack([E*(w*u)[:,None],pri]),np.r_[J['j']*w*u,np.zeros(len(pri))],rcond=None)[0]
        r=abs(J['j']-E@p)*w; u=np.sqrt(np.minimum(1,2.5/np.maximum(r,1e-9)))
    return p,E
def corr(M,b,p,kind):
    m=basis(np.zeros((1,2)),kind).shape[1]; g=(np.arange(M.shape[0])+.5)*b/8-.5; x,y=np.meshgrid(g,g); t=np.zeros(M.shape); c=t.copy()
    for i in range(n):
        h=(M>>i&1)>0; t[h]+=p[i]+basis(uv(i,y[h],x[h]),kind)@p[n+m*dn[i]:n+m*dn[i]+m]; c+=h
    return (t/np.maximum(c,1)).astype(np.float32)
def blocks(a,b=25):
    m=a.shape[0]//b; return np.nanpercentile(a.reshape(m,b,m,b).transpose(0,2,1,3).reshape(m,m,b*b),25,-1)
base=blocks(A); Sky=base<np.nanpercentile(base,70)
flat=lambda a:((np.percentile(blocks(a)[Sky],95)-np.percentile(blocks(a)[Sky],5))*1e3).round(1)
mad=lambda r:(np.median(abs(r))*1e3).round(2)
p90=lambda r:(np.percentile(abs(r),90)*1e3).round(2)
fold=np.random.default_rng(1).integers(0,4,len(J))
def cv(kind,sk):
    r=np.zeros(len(J)); _,E=fit(J,kind,sk)
    for f in range(4): t=fold==f; r[t]=J['j'][t]-E[t]@fit(J[~t],kind,sk)[0]
    return mad(r),p90(r)
if __name__=='__main__':
    print({im[i][20:31]:[AFF[i].T.round(5).tolist()] for i in (0,1)}); 
    for i in range(n): q=uv(i,YY[(Kraw>>i&1)>0]*1.,XX[(Kraw>>i&1)>0]*1.); print(im[i][20:31],'uv range',q.min(0).round(3),q.max(0).round(3))
    print('level only: jumps',mad(J['j']),p90(J['j']),'sky range',flat(A)); V=[]
    for kind in('1','2','3','4','2r0.1','2r0.2','3r0.1'):
        for sk in(.0005,.002):
            p,_=fit(J,kind,sk); a=A-corr(Kraw,8,p,kind); print(kind,sk,'held out',*cv(kind,sk),'sky range',flat(a)); V.append((kind,sk,blocks(a,5)))
    from PIL import Image
    c=Image.new('L',(2000,1000),255)
    for q,(kind,sk,a) in enumerate([v for v in V if v[1]==.0005 and v[0]!='4']+[(0,0,blocks(A,5))]):
        a=a-np.nanpercentile(a,30)+.21; c.paste(Image.fromarray((np.nan_to_num(np.clip((a[::-1]-.198)/.03,0,1))*255).astype(np.uint8)).resize((495,495)),(q%4*500,q//4*500))
    c.save(S+'pv.png')
