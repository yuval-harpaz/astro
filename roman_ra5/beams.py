"""Ra 5, step 2 of 2: fits the beams in each area between seams, outside the nebula, and subtracts them; fills rejected pixels.
A record of what was done on 2026-12-31, does not run as is: the files of step 1 (straighten.py) in /dev/shm/ra5 are deleted.
SH: the star shifts found in step 1. Result: /media/yuval/PNY/Roman/Ra5/no_beams, pictures with roman_fullres_mosaic.color"""
import sys;sys.path.insert(0,'/home/yuval/astro')
import numpy as np
from roman_plot import cl
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import median_filter,zoom
O='/dev/shm/ra5/';R=1100
SH=dict(f062=(79.4,30.9),f106=(-59.,-8.8),f184=(-52.6,-14.8),f213=(-67.,-6.4))
V0,V1,SIDE=35,218,60  # beams between these distances across (pixels), backdrop from SIDE pixels beyond
def rob(G,d):
    """least squares on points that are already medians, outliers weighted down"""
    u=np.ones(len(d))
    for _ in range(15):
        p=np.linalg.lstsq(G*u[:,None],d*u,rcond=None)[0];e=np.abs(d-G@p);s=1.48*np.median(e)+1e-6;u=np.sqrt(np.minimum(1,1.3*s/np.maximum(e,1e-9)))*(e<5*s)
    return p
def points(r,v,a,dr,dv,q=45,least=12):
    """low medians of cells dr x dv: r, v, value"""
    i,j=np.floor(r/dr).astype(int),np.floor(v/dv+.5).astype(int);i-=i.min();o=np.lexsort((a,i,j));c=(j-j.min())[o]*(i.max()+1)+i[o];b=np.r_[0,np.flatnonzero(np.diff(c))+1];n=np.diff(np.r_[b,len(c)]);k=n>=least;b,n=b[k],n[k]
    return (i[o][b]+.5)*dr+np.floor(r/dr).min()*dr,j[o][b]*dv,a[o][b+(n*q//100)]
def fit(a,r,v,use,rc,deg=1):
    """beam(v, r) of one area: rows of constant v, smooth along the beam, less the light on both sides"""
    q=lambda r:(r-rc)/500
    H=lambda r:np.stack([q(r)**i for i in range(deg+1)],-1)
    b=use&(((v>V0-SIDE)&(v<V0))|((v>V1)&(v<V1+SIDE)))
    if b.sum()<3000:return None
    x,y,d=points(r[b],v[b],a[b],40,10,least=100);G=lambda r,v:np.c_[H(r),v/100,v/100*q(r)];P=rob(G(x,y),d)
    m=use&(v>=V0-1)&(v<=V1+1);x,y,d=points(r[m],v[m],a[m]-G(r[m],v[m])@P,20,.5,least=6);bn=np.round((y-V0)*2).astype(int)
    g=np.arange((V1-V0)*2+1);T=np.full((len(g),deg+1),np.nan)
    for i in g:
        k=np.abs(bn-i)<=1
        if k.sum()>=12:T[i]=rob(H(x[k]),d[k])
    ok=np.isfinite(T[:,0])
    if ok.sum()<50:return None
    T=np.stack([np.interp(g,g[ok],T[ok,i]) for i in range(deg+1)],-1)
    T*=np.clip(np.minimum(g,g[::-1])/24,0,1)[:,None]
    return lambda r,v:np.where((v>=V0)&(v<=V1),sum(np.interp(v,V0+g/2,T[:,i])*q(r)**i for i in range(deg+1)),0)
def second(b,r,v,use,win=100):
    """what is left along each row in steps of win pixels, joined by straight lines, also across the nebula"""
    m=use&(v>V0+2)&(v<V1-2);x,y,d=points(r[m],v[m],b[m],win,1.,least=25);i=np.round((x-x.min())/win).astype(int);j=np.round(y-V0).astype(int);D=np.full((int(V1-V0)+1,i.max()+1),np.nan);D[j,i]=d
    X=x.min()+np.arange(D.shape[1])*win
    base=np.nanmedian(D,0)*0
    for c in range(D.shape[1]):  # only thin lines: less the smooth change across
        q=np.isfinite(D[:,c])
        if q.sum()<60:D[:,c]=np.nan;continue
        z=np.interp(np.arange(len(D)),np.flatnonzero(q),D[q,c]);e=np.r_[z[3:12],z[-12:-3]];g=np.r_[3:12,len(z)-12:len(z)-3];D[:,c]=(z-np.polyval(np.polyfit(g,e,1),np.arange(len(z))))*np.clip(np.minimum(np.arange(len(z)),np.arange(len(z))[::-1])/10,0,1)
    k=np.isfinite(D[5]);D,X=D[:,k],X[k]
    D=median_filter(D,(3,1))
    from scipy.interpolate import RegularGridInterpolator as G
    F=G((np.arange(len(D))+V0,X),D,bounds_error=False,fill_value=0)
    return lambda r,v:F(np.stack([v,np.clip(r,X[0],X[-1])],-1))
def job(f):
    z=np.load(O+f'crop_{f}.npz');a,K=z['a'],z['K'];names=list(z['names']);sx,sy=z['star'];r0=np.hypot(R-sx,R-sy);ang=np.arctan2(R-sy,R-sx);X,Y=sx+SH[f][0],sy+SH[f][1]
    yy,xx=np.mgrid[:2*R,:2*R];r=np.hypot(xx-X,yy-Y);t=np.arctan2(yy-Y,xx-X)-ang;v=((t+np.pi)%(2*np.pi)-np.pi)*r0
    k4=median_filter(K[2::4,2::4],25);A=np.kron(k4,np.ones((4,4),np.int16))  # areas between seams, without the islands of rejected pixels
    n=np.bincount(A[A>=0]);bad=(A<0)|(np.r_[n,0][A]<40000);from scipy.ndimage import distance_transform_edt as edt;A=A[tuple(edt(bad,return_distances=False,return_indices=True))]
    part=K!=A;good=np.isfinite(a)&~part;neb=np.hypot(xx-R,yy-R)<165;c=np.zeros_like(a);test='';rn=np.hypot(R-X,R-Y)
    main=A[R-200:R+200,R-200:R+200];main=np.bincount(main[main>=0]).argmax()
    for k in np.unique(A[A>=0]):
        h=A==k
        if h.sum()<40000:continue
        F=fit(a,r,v,h&good&~neb,r[h].mean())
        if F is None:continue
        c[h]=F(r[h],v[h]);t2=second(a-c,r,v,h&good&~neb);w=h&(v>=V0)&(v<=V1);c[w]+=t2(r[w],v[w]).astype(np.float32)
    # check: the same fit without another stretch of beam as long as the nebula, on both sides of it in turn
    h=(A==main)&good&~neb;band=(v>V0)&(v<V1)
    for n,lo,hi in(('beam left out next to the nebula',165,400),('further',300,630)):
        w=h&(r-rn>lo)&(r-rn<hi);F=fit(a,r,v,h&~w,r[A==main].mean());w&=band
        if F is None or w.sum()<5000:test+=f' {n}: no room;';continue
        B=np.round(v[w]).astype(int);res=a[w]-F(r[w],v[w]);bl=lambda x:np.array([np.median(x[B==i]) if (B==i).sum()>30 else np.nan for i in range(V0+2,V1-2)]);p,q=bl(a[w]),bl(res);l=lambda x:np.nanpercentile(x,95)-np.nanpercentile(x,5);test+=f' {n}: height of the beams {l(p):.3f} -> {l(q):.3f};'
    from scipy.ndimage import gaussian_filter as gf
    b=a-c;band=(v>=V0)&(v<=V1);cut=band&(part|~np.isfinite(a))
    med=median_filter(np.nan_to_num(b),(9,9));e=b-med;e[~np.isfinite(e)]=0;sg=1.48*np.median(np.abs(e[band]));cut|=band&(e<-4.5*sg)&(c>.02)
    ok=np.isfinite(b)&~cut;fill=gf(np.where(ok,b,0),2.5)/np.maximum(gf(ok.astype(np.float32),2.5),1e-3);nb=np.hypot(xx-R,yy-R)<120
    b=np.where(cut,fill,b);test+=f' filled {cut[band].mean():.1%} of the beams, {(cut&nb).sum()/nb.sum():.1%} of the nebula';c=np.where(cut,np.nan_to_num(a)-b,c);np.save(O+f'nobeam_{f}.npy',b[R-820:R+820,R-820:R+820])
    C_=np.s_[R-820:R+820,R-820:R+820];np.save(O+f'beams_{f}.npy',a[C_])
    np.savez(O+f'beam_{f}.npz',a=a,c=c,A=A,main=main);return f,a,b,c,f'{f} area of the nebula {names[main]}, nebula to seam ok; test{test}'
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:L=list(ex.map(job,['f062','f106','f184','f213']))
    M=Image.new('L',(3*604,4*604));C=np.s_[R-600:R+600,R-600:R+600]
    for i,(f,a,b,c,s) in enumerate(L):
        print(s);lo,hi=np.nanpercentile(a[C],[3,98.5])
        for j,x in enumerate((a,c+lo,b)):
            x=np.clip(np.arcsinh(np.clip(np.nan_to_num(x[C])-lo,0,None)/.05)/np.arcsinh((hi-lo)/.05),0,1);M.paste(Image.fromarray((x[::-1]*255).astype('u1')).resize((600,600)),(j*604,i*604))
    M.save(sys.argv[1])
    import roman_fullres_mosaic
    def pic(kind,h,name):
        C=np.s_[820-h:820+h,820-h:820+h];out=[]
        for f in('f213','f106','f062'):
            x=cl.fill_gaps(np.load(O+f'{kind}_{f}.npy')[C].copy())[0];lo,hi=np.quantile(np.load(O+f'nobeam_{f}.npy')[C],[.03,.98]);out.append(np.nan_to_num(cl.level_adjust(x,factor=2,lims=[.03,.98])))
        im=Image.fromarray((np.stack(out,-1)[::-1]*255).round().astype('u1'));im.save(O+name,quality=95);return im
    q=[pic(k,h,f'Ra5_{n}_{w}.jpg') for h,w in((545,'1arcmin'),(290,'32arcsec')) for k,n in(('beams','before'),('nobeam','no_beams'))]
    m=Image.new('RGB',(1810,1810))
    for i,x in enumerate(q):m.paste(x.resize((900,900)),(i%2*910,i//2*910))
    m.save(sys.argv[1].replace('.png','_color.png'))
