"""Ra 5, step 1 of 2: straightens the beams (spikes of a bright star nearby) and finds the star position that fits them best.
A record of what was done on 2026-12-31, does not run as is: its input files in /dev/shm/ra5 (from tests of the Helix method) are deleted.
Step 2: beams.py"""
import sys,glob,json,pickle;sys.path.insert(0,'/home/yuval/astro')
import numpy as np,roman_plot as rp
from roman_plot import WCS,fits
from PIL import Image,ImageDraw
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import map_coordinates,median_filter
from scipy.optimize import minimize
O='/dev/shm/ra5/';I=json.load(open(O+'full.json'));h=I['header'];X,Y=round(.5-h['CRPIX1']),round(.5-h['CRPIX2'])
nx,ny=(float(v) for v in WCS(fits.Header(h)).world_to_pixel_values(315.661,44.779));R=1100;x0,y0=int(nx)-R+X,int(ny)-R+Y;N=2*R
def job(f):
    a=np.full((N,N),np.nan,np.float32);w=np.zeros((N,N),np.float32);K=np.full((N,N),-1,np.int16);names=[]
    for p in sorted(glob.glob(f'/media/yuval/PNY/Roman/Ra5/*_{f}_coadd.asdf')):
        t=rp.tile_info(p);q0,q1,r0,r1=max(x0,t['x0']),min(x0+N,t['x0']+t['nx']),max(y0,t['y0']),min(y0+N,t['y0']+t['ny'])
        if q0>=q1 or r0>=r1 or t['visit'][-3:] not in('004','025'):continue
        A,W=(rp.read_block(p,t[k],(t['ny'],t['nx'])) for k in('off','woff'));idx,bits=rp.read_context(t)
        if t['flip']:A,W,idx=A[:,::-1],W[:,::-1],idx[:,::-1]
        q=np.s_[r0-t['y0']:r1-t['y0'],q0-t['x0']:q1-t['x0']];A,W,idx=A[q],W[q],idx[q];lev=dict(zip(t['images'],t['levels']))
        A=A+np.array([np.mean([lev[i] for i in k]) if k else 0 for k in bits],np.float32)[idx]
        m=[]
        for b in bits:
            c='+'.join(sorted(i.split('_')[1][-1]+i.split('_')[2][3:] for i in b))
            if c not in names:names.append(c)
            m.append(names.index(c))
        o=np.s_[r0-y0:r1-y0,q0-x0:q1-x0];u=(W>0)&(A>0)&np.isfinite(A)&~np.isfinite(a[o]);a[o][u]=A[u];w[o][u]=W[u];K[o]=np.where(K[o]<0,np.array(m)[idx],K[o])
    # star, in crop pixels
    z=pickle.load(open(O+f'maps_{f}.pkl','rb'));sy,sx=np.load(O+f'J_{f}.npz')['star'];sx,sy=(sx+int(z['x0']))*8+3.5-x0,(sy+int(z['y0']))*8+3.5-y0
    np.savez(O+f'crop_{f}.npz',a=a,w=w,K=K,names=names,star=(sx,sy))
    ang0=np.arctan2(R-sy,R-sx);r0=np.hypot(R-sx,R-sy)
    def pol(P,du=2.,n=700,L=1000,order=1,src=a):
        r=np.arange(-L,L+1,du)+r0;v=np.arange(-n/2,n/2)/r0
        rr,vv=np.meshgrid(r,v);th=ang0+vv
        return map_coordinates(np.nan_to_num(src),[P[1]+rr*np.sin(th),P[0]+rr*np.cos(th)],order=order)
    def cost(d):
        p=pol((sx+d[0],sy+d[1]),du=8.);h=p.shape[1]//4;c=np.array([np.median(p[:,i*h:(i+1)*h],1) for i in range(4)]);c=np.log(np.maximum(c-np.percentile(c,5,1)[:,None],0)+.02)
        return -np.var(c.mean(0))
    best=min(((cost((i,j)),i,j) for i in range(-60,61,15) for j in range(-60,61,15)));o=minimize(cost,best[1:],method='Nelder-Mead',options=dict(xatol=.3,initial_simplex=[best[1:],(best[1]+8,best[2]),(best[1],best[2]+8)]))
    P=(sx+o.x[0],sy+o.x[1]);u=np.unique(K[K>=0],return_counts=True)
    s=f'{f} star at {sx-R:.0f} {sy-R:.0f} from the nebula, distance {r0:.0f}; shift {o.x.round(1)}, sharpness {-cost((0,0)):.3f} -> {-o.fun:.3f}; areas '+', '.join(f'{names[k]} {c/N/N:.1%}' for k,c in zip(*u) if c>4000)
    return f,pol(P),pol(P,order=0,src=K+1.),s
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:L=list(ex.map(job,['f062','f106','f184','f213']))
    M=Image.new('RGB',(1001,4*704))
    for r,(f,p,k,s) in enumerate(L):
        print(s);lo,hi=np.percentile(p[p>0],[5,98.5]);b=np.clip(np.arcsinh(np.clip(p-lo,0,None)/.05)/np.arcsinh((hi-lo)/.05),0,1);b=np.repeat(b[...,None],3,2)
        e=np.zeros(k.shape,bool);e[:,1:]|=k[:,1:]!=k[:,:-1];e[1:]|=k[1:]!=k[:-1];n=median_filter(k,5);g=np.zeros_like(e);g[:,1:]|=n[:,1:]!=n[:,:-1];g[1:]|=n[1:]!=n[:-1];b[g]=[1,.2,.2]
        M.paste(Image.fromarray((b*255).astype('u1')),(0,r*704))
    M.save(sys.argv[1])
