# four tiles of visit 001 -> one grid binned by 4 (display) and by 8 (measuring); levels of the pipeline put back
import sys,re,warnings; sys.path.insert(0,'/home/yuval/astro'); warnings.simplefilter('ignore')
import numpy as np, roman_plot as rp, pickle
from concurrent.futures import ThreadPoolExecutor
D='/media/yuval/PNY/Roman/antennae/'; S='/media/yuval/PNY/Roman/work/'
T=[rp.tile_info(D+f'r01089_p_v06043001001001_180m18{c}_f062_coadd.asdf') for c in('x44y35','x45y35','x44y36','x45y36')]
images=sorted({i for t in T for i in t['images']}); num={k:i for i,k in enumerate(images)}
x0,y0=min(t['x0'] for t in T),min(t['y0'] for t in T); N=9800
def rd(t):
    a=rp.read_block(t['path'],t['off'],(5000,5000)); k,b=rp.read_context(t)
    if t['flip']: a,k=a[:,::-1],k[:,::-1]
    lev=dict(zip(t['images'],t['levels'])); add=np.array([np.mean([lev[i] for i in q]) if q else 0 for q in b],np.float32)
    mask=np.array([sum(1<<num[i] for i in q) for q in b],np.int64)[k]
    raw=np.where(np.isfinite(a)&(a>0),a,np.nan).astype(np.float32); return raw,raw+add[k],mask
with ThreadPoolExecutor(2) as ex: R=list(ex.map(rd,T))
raw=np.full((N,N),np.nan,np.float32); abs_=raw.copy(); M=np.zeros((N,N),np.int64)
for t,(r,a,m) in zip(T,R):
    y,x=t['y0']-y0,t['x0']-x0; at=np.s_[y:y+5000,x:x+5000]
    o=np.isfinite(abs_[at])&np.isfinite(a)
    if o.any(): d=(abs_[at]-a)[o]; print('overlap diff, median, 95% abs',np.median(d),np.percentile(abs(d),95),'same images',(M[at][o]==m[o]).mean())
    f=~np.isfinite(raw[at]); raw[at]=np.where(f,r,raw[at]); abs_[at]=np.where(f,a,abs_[at]); M[at]=np.where(f,m,M[at])
def bn(a,b): n=N//b; return np.nanmean(a.reshape(n,b,n,b),(1,3))
m8=M.reshape(N//8,8,N//8,8).transpose(0,2,1,3).reshape(N//8,N//8,64); k8=m8[:,:,36]; share=(m8==k8[...,None]).mean(-1)
np.savez(S+'seam.npz',raw4=bn(raw,4),abs4=bn(abs_,4),m4=M[2::4,2::4],abs8=bn(abs_,8),k8=k8,share=share,images=images)
print(images)
