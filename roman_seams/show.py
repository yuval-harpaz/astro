import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sf3 import *
D='/media/yuval/PNY/Roman/antennae/'; kind='2r0.1'; p,_=fit(J,kind,.0005)
raw=z['raw4']; new=leveled(z['abs4'],z['m4'])-corr(z['m4'],4,p,kind); new+=np.nanmedian(raw)-np.nanmedian(new); sub=raw-new
np.savez(S+'show.npz',new=new,sub=sub)
a=A-corr(Kraw,8,p,kind); j=measure(a); j=j[j['e']<.003]; print('after',mad(j['j']),p90(j['j']),'share>.003',(abs(j['j'])>.003).mean(),'sub range',np.nanpercentile(sub,[0.1,1,50,99,99.9]).round(4))
g=plt.get_cmap('gray').copy(); g.set_bad('#203050'); r=plt.get_cmap('RdBu_r').copy(); r.set_bad('#888888')
def fig(red,path,dpi):
    F,ax=plt.subplots(1,3,figsize=(39,14.6))
    for q,(x,t,c,l) in enumerate([(raw,'before (as in the files)',g,(.19,.24)),(sub,'subtracted',r,(-.012,.012)),(new,'after',g,(.19,.24))]):
        if red: x=np.nanmean(x.reshape(1225,2,1225,2),(1,3))
        h=ax[q].imshow(x,origin='lower',cmap=c,vmin=l[0],vmax=l[1],interpolation='none'); ax[q].axis('off'); ax[q].set_title(t,fontsize=26)
        b=F.colorbar(h,cax=F.add_axes([.04+q*.333,.04,.25,.012]),orientation='horizontal'); b.ax.tick_params(labelsize=18)
    F.subplots_adjust(.003,.07,.997,.955,.01); F.savefig(path,dpi=dpi,**({'pil_kwargs':{'quality':93}} if path.endswith('jpg') else {})); plt.close(F)
fig(False,D+'seams_detector_gradient.jpg',110); fig(True,S+'sg.png',42)
# the pattern of each detector in its own frame
m=basis(np.zeros((1,2)),kind).shape[1]; t=np.linspace(-1,1,200); u,v=np.meshgrid(t,t); B=basis(np.stack([u,v],-1),kind)
F,ax=plt.subplots(1,len(dets),figsize=(5*len(dets),5.8))
for k,d in enumerate(dets):
    y=np.zeros_like(u,bool)
    for i in range(n):
        if dn[i]==k: h=(Kraw>>i&1)>0; q=uv(i,YY[h]*1.,XX[h]*1.); H2=np.histogram2d(q[:,1],q[:,0],bins=200,range=[[-1,1]]*2)[0]; y|=H2>0
    f=np.where(y,B@p[n+m*k:n+m*k+m],np.nan); h=ax[k].imshow(f-np.nanmedian(f),origin='lower',cmap=r,vmin=-.012,vmax=.012); ax[k].axis('off'); ax[k].set_title(f'WFI{d} ({dn.count(k)} exp.)',fontsize=18); print('WFI'+d,'range x1000',np.nanpercentile(f-np.nanmedian(f),[1,99]).round(4)*1e3,'seen',y.mean().round(2))
F.subplots_adjust(.01,.12,.99,.92,.03); b=F.colorbar(h,cax=F.add_axes([.35,.07,.3,.025]),orientation='horizontal'); F.savefig(D+'detector_patterns.jpg',dpi=100,pil_kwargs={'quality':93}); F.savefig(S+'dp.png',dpi=55)
