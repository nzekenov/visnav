"""Locate simulated May 'drone views' on September maps. Usage: match.py sift|roma"""
import json,sys,os,time,math,numpy as np,cv2
from pathlib import Path
HERE=Path(__file__).resolve().parent
rng=np.random.default_rng(0); G=.25; SIDE=120; Q=int(SIDE/G)
kx=111320*math.cos(math.radians(51.13)); ky=111250
S={}
for r in json.load(open(HERE/'sites.json')):
    f=str(HERE.parents[1]/'data/astana/fmow')+'/'+r['key'].replace('/','_')
    if not os.path.exists(f): continue
    i=cv2.imread(f); w,h=round(r['pw']*kx*r['w']/G),round(r['ph']*ky*r['h']/G)
    S.setdefault(r['key'].rsplit('/',1)[0],{})[r['date']]=(cv2.resize(i,(w,h),interpolation=cv2.INTER_AREA),r)
P=[(k,v['2016-05-28'],v['2016-09-29']) for k,v in sorted(S.items()) if len(v)==2]
if sys.argv[1]=='sift':
    sf=cv2.SIFT_create(6000)
    def match(a,b):
        ka,da=sf.detectAndCompute(a,None); kb,db=sf.detectAndCompute(b,None)
        m=[x for x,y in cv2.BFMatcher().knnMatch(da,db,k=2) if x.distance<.8*y.distance]
        return np.float32([ka[x.queryIdx].pt for x in m]),np.float32([kb[x.trainIdx].pt for x in m])
else:
    import torch
    from romav2 import RoMaV2
    M=RoMaV2()
    def match(a,b):
        cv2.imwrite('/tmp/visnav_a.png',a); cv2.imwrite('/tmp/visnav_b.png',b)
        with torch.no_grad():
            p=M.match('/tmp/visnav_a.png','/tmp/visnav_b.png'); s=M.sample(p,3000); x,y=M.to_pixel_coordinates(s[0],a.shape[0],a.shape[1],b.shape[0],b.shape[1])
        c=s[1].cpu().numpy().ravel()>.3
        return x.cpu().numpy()[c].astype(np.float32),y.cpu().numpy()[c].astype(np.float32)
def locate(a,b):
    p,q=match(a,b)
    if len(p)<6: return None,0
    A,inl=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=8,maxIters=5000)
    if A is None: return None,0
    s=math.hypot(A[0,0],A[1,0]); n=int(inl.sum())
    if not .85<s<1.18: n=0  # height is known, so scale must agree
    return A@np.array([a.shape[1]/2,a.shape[0]/2,1]),n
def view(im):
    m=Q*.72; cx,cy=rng.uniform(m,im.shape[1]-m),rng.uniform(m,im.shape[0]-m); y=rng.uniform(0,360)
    R=cv2.getRotationMatrix2D((cx,cy),y,1); R[:,2]+=[Q/2-cx,Q/2-cy]; return cv2.warpAffine(im,R,(Q,Q)),cx,cy,y
T0=time.time(); good=[];bad=[];tm=[]
for i,(k,(a,ra),(b,rb)) in enumerate(P):
    for t in range(3):
        v,cx,cy,yw=view(a); gx=cx*G+(ra['x0']-rb['x0'])*kx; gy=cy*G+(rb['y1']-ra['y1'])*ky
        # compass gives heading, so the map is rotated to match within 10 degrees
        for tgt,lst in ((i,good),((i+1+t)%len(P),bad)):
            mb,mr=P[tgt][2]; e=rng.normal(0,5); R=cv2.getRotationMatrix2D((mb.shape[1]/2,mb.shape[0]/2),yw+e,1); D=int(math.hypot(*mb.shape[:2])); R[:,2]+=[(D-mb.shape[1])/2,(D-mb.shape[0])/2]
            t0=time.time(); c,n=locate(v,cv2.warpAffine(mb,R,(D,D))); tm.append(time.time()-t0)
            if c is None: lst.append((n,np.nan,np.nan,k)); continue
            x=cv2.invertAffineTransform(R)@np.array([*c,1]); lst.append((n,x[0]*G-gx,x[1]*G-gy,k))
    if time.time()-T0>70: print('stopped early'); break
g=np.array([(n,x,y) for n,x,y,_ in good]); b=np.array([n for n,*_ in bad]); er=np.hypot(g[:,1],g[:,2])
print(sys.argv[1],'views',len(g),'sites',i+1,'ms/pair',round(1000*np.median(tm)))
print('right-place inliers  p10/50/90',np.percentile(g[:,0],[10,50,90]).round(),'| wrong-place max/p95',b.max(),np.percentile(b,95).round())
th=b.max(); ok=g[:,0]>th
print('accepted with zero false accepts:',int(ok.sum()),'/',len(g),'| raw err median/p90/max m',np.round([np.median(er[ok]),np.percentile(er[ok],90),er[ok].max()],1) if ok.any() else '')
print('share within 5/10 m of ALL views',np.mean(er<5).round(2),np.mean(er<10).round(2),'| mean offset of accepted',g[ok,1:].mean(0).round(1) if ok.any() else '')
