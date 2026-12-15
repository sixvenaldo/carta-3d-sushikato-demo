import numpy as np, json, struct, sys
rng = np.random.default_rng(7)
TAU = 2*np.pi

def hexc(h): h=h.lstrip('#'); return np.array([int(h[i:i+2],16)/255 for i in (0,2,4)])
def lin(c): return np.where(c<=0.04045, c/12.92, ((c+0.055)/1.055)**2.4)

class Mesh:
    def __init__(s): s.V=[];s.C=[];s.F=[];s.n=0
    def add(s,V,C,F):
        s.V.append(V);s.C.append(C);s.F.append(F+s.n);s.n+=len(V)
    def arrays(s):
        return np.vstack(s.V),np.vstack(s.C),np.vstack(s.F)

def grid_faces(nu,nv,wrap=True):
    F=[]
    for i in range(nu-1):
        for j in range(nv if wrap else nv-1):
            a=i*nv+j; b=i*nv+(j+1)%nv; c=(i+1)*nv+(j+1)%nv; d=(i+1)*nv+j
            F.append([a,d,c]);F.append([a,c,b])
    return np.array(F)

def noise3(P,freq,seed=0):
    p=P*freq; r=np.random.default_rng(seed); v=np.zeros(len(P))
    for k in range(6):
        d=r.normal(size=3); d/=np.linalg.norm(d); ph=r.uniform(0,TAU)
        v+=np.sin(p@d*(1+k*0.7)+ph)/(1+k*0.5)
    return v/3

def revolve(mesh,profile,segs,colfn,disp=None,sx=1,sy=1,superN=None,center=(0,0,0),rot=0.0,ref=None):
    prof=np.array(profile); nu=len(prof)
    th=np.linspace(0,TAU,segs,endpoint=False)
    c,s=np.cos(th),np.sin(th)
    if superN:
        c=np.sign(c)*np.abs(c)**(2/superN); s=np.sign(s)*np.abs(s)**(2/superN)
    R=prof[:,0][:,None]; Z=prof[:,1][:,None]
    X=(R*c[None]*sx); Y=(R*s[None]*sy); ZZ=np.repeat(Z,segs,1)
    P=np.stack([X.ravel(),Y.ravel(),ZZ.ravel()],1)
    rr=np.repeat(prof[:,0],segs); tt=np.tile(th,nu)
    C=colfn(P,rr,tt)
    if disp is not None: P=disp(P,rr,tt)
    cr,sr=np.cos(rot),np.sin(rot)
    P=P@np.array([[cr,sr,0],[-sr,cr,0],[0,0,1]])+np.array(center)
    F=grid_faces(nu,segs)
    r0=np.array(center)+np.array(ref if ref is not None else (0,0,0.42))
    fn=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); cen=P[F].mean(1)
    if np.sum(np.einsum('ij,ij->i',fn,cen-r0))<0: F=F[:,::-1]
    mesh.add(P,C,F)

def ellipsoid(mesh,center,radii,colfn,rot=0.0,nu=18,nv=32,disp=None,tilt=0.0):
    u=np.linspace(0,np.pi,nu); v=np.linspace(0,TAU,nv,endpoint=False)
    U,Vv=np.meshgrid(u,v,indexing='ij')
    P=np.stack([np.sin(U)*np.cos(Vv),np.sin(U)*np.sin(Vv),np.cos(U)],-1).reshape(-1,3)
    C=colfn(P)
    if disp is not None: P=P*(1+disp(P))[:,None]
    P=P*np.array(radii)
    ct,st=np.cos(tilt),np.sin(tilt)
    P=P@np.array([[1,0,0],[0,ct,st],[0,-st,ct]])
    cr,sr=np.cos(rot),np.sin(rot)
    P=P@np.array([[cr,sr,0],[-sr,cr,0],[0,0,1]])+np.array(center)
    mesh.add(P,C,grid_faces(nu,nv))

def jitter(base,amt,P,seed=0):
    n=np.random.default_rng(seed).uniform(-1,1,(len(P),1))
    b=base if base.ndim==2 else base[None]
    return np.clip(b*(1+amt*n),0,1)

RICE=hexc('f4f1e8'); NORI=hexc('1f2a22'); SALMON=hexc('f2794b'); AVO=hexc('8fb24a')
CHEESE=hexc('fbf6ea'); MANGO=hexc('ffb21c'); SPICY=hexc('ef5a28'); PANKO=hexc('c98a3a')
TERI=hexc('3b1d0e'); PLATE=hexc('26272a'); WASABI=hexc('9cbf3b'); GINGER=hexc('f6b7b0')
CRAB=hexc('f05a4a'); SESAME=hexc('f0e2bf')

def piece(mesh,cx,cy,rot,kind,seed):
    Rr=1.0;H=0.85;b=0.12
    outer = PANKO if kind=='crispy' else RICE
    # filling pattern
    def fill(P,rr,tt):
        x=P[:,0]*np.cos(rot+0.3)-P[:,1]*np.sin(rot+0.3); y=P[:,0]*np.sin(rot+0.3)+P[:,1]*np.cos(rot+0.3)
        C=np.tile(CHEESE,(len(P),1))
        if kind=='kato': m1=x<-0.08; m2=x>0.18; C[m1]=SALMON; C[m2]=AVO
        if kind=='mango': m1=y<-0.05; m2=y>0.2; C[m1]=CRAB; C[m2]=AVO
        if kind=='crispy': m1=x<0.0; m2=(x>=0.0)&(y>0.12); C[m1]=SALMON; C[m2]=AVO
        return jitter(C,0.05,P,seed)
    # side + bevels (outer coat)
    zs=np.linspace(b,H-b,10)
    prof=[(0.0,0.0),(Rr-b,0.0)]
    for a in np.linspace(-np.pi/2,0,5)[1:]: prof.append((Rr-b+b*np.cos(a),b+b*np.sin(a)))
    prof+= [(Rr,z) for z in zs[1:-1]]
    for a in np.linspace(0,np.pi/2,5)[:-1]: prof.append((Rr-b+b*np.cos(a),H-b+b*np.sin(a)))
    prof+=[(Rr-b,H)]
    amp=0.07 if kind=='crispy' else 0.035
    def coatcol(P,rr,tt):
        C=jitter(outer,0.10 if kind=='crispy' else 0.04,P,seed)
        if kind=='kato':  # sesame on outside
            m=np.random.default_rng(seed+1).random(len(P))<0.06; C[m]=SESAME
        return C
    def coatdisp(P,rr,tt):
        n=noise3(P,9,seed)+0.5*np.random.default_rng(seed).uniform(-1,1,len(P))
        k=1+amp*n*(rr>0.05)
        P=P.copy();P[:,0]*=k;P[:,1]*=k;return P
    revolve(mesh,prof,96,coatcol,coatdisp,center=(cx,cy,0),rot=rot)
    # top: rice ring, nori ring, filling disk
    ring=[(Rr-b,H)]+[(r,H+0.015) for r in np.linspace(Rr-b-0.05,0.66,3)]
    if kind=='crispy': ring=[(Rr-b,H)]+[(r,H+0.01) for r in np.linspace(Rr-b-0.04,0.74,2)]
    topcol=(lambda P,rr,tt:jitter(RICE,0.05,P,seed+3))
    def topdisp(P,rr,tt):
        P=P.copy();P[:,2]+=0.03*np.random.default_rng(seed+4).uniform(-1,1,len(P))*(rr<Rr-b-0.01);return P
    revolve(mesh,ring,96,topcol,topdisp,center=(cx,cy,0),rot=rot)
    ri=ring[-1][0]
    revolve(mesh,[(ri,H+0.01),(ri-0.06,H+0.005)],96,lambda P,rr,tt:np.tile(NORI,(len(P),1)),center=(cx,cy,0),rot=rot)
    fr=ri-0.06
    revolve(mesh,[(r,H-0.01+0.02*(r<fr*0.9)) for r in np.linspace(fr,0,10)],96,fill,center=(cx,cy,0),rot=rot)
    top=H+0.02
    if kind=='kato':
        def sal(P):
            st=np.sin(P[:,0]*14+P[:,1]*6)
            C=np.tile(SALMON,(len(P),1)); C[st>0.75]=hexc('fbd2bd'); return C
        ellipsoid(mesh,(cx,cy,top+0.05),(0.95,0.62,0.09),sal,rot=rot+0.5,disp=lambda P:0.04*noise3(P,4,seed))
        ellipsoid(mesh,(cx+0.1,cy-0.05,top+0.15),(0.18,0.14,0.06),lambda P:np.tile(SPICY,(len(P),1)),nu=10,nv=16)
    if kind=='mango':
        ellipsoid(mesh,(cx,cy,top+0.05),(0.9,0.55,0.08),lambda P:jitter(MANGO,0.04,P,seed),rot=rot-0.4,disp=lambda P:0.05*noise3(P,3,seed))
        for k in range(3):
            a=rot+k*2.1
            ellipsoid(mesh,(cx+0.35*np.cos(a),cy+0.3*np.sin(a),top+0.13),(0.11,0.11,0.06),lambda P:np.tile(SPICY,(len(P),1)),nu=10,nv=16)
    if kind=='crispy':
        for k,(dx,dy,a) in enumerate([(-0.15,-0.3,0.5),(0.1,0.05,-0.4),(0.0,0.4,0.45)]):
            ellipsoid(mesh,(cx+dx,cy+dy,top+0.03),(0.78,0.06,0.035),lambda P:np.tile(TERI,(len(P),1)),rot=a,nu=8,nv=16)

def plate(mesh):
    prof=[(0,0),(1,0),(1.0,0.10),(0.985,0.16),(0.96,0.17),(0.93,0.14),(0,0.14)]
    def col(P,rr,tt):
        C=jitter(PLATE,0.06,P,11)
        return C
    revolve(mesh,prof,160,col,sx=6.6,sy=2.9,superN=6,center=(0,0,-0.14),ref=(0,0,-0.3))

def garnish(mesh,x,y):
    ellipsoid(mesh,(x+0.2,y+1.15,0.25),(0.45,0.4,0.3),lambda P:jitter(WASABI,0.06,P,5),disp=lambda P:0.12*noise3(P,3,9))
    for k in range(5):
        ellipsoid(mesh,(x-0.1+0.06*k,y-0.75+0.1*k,0.08+0.06*k),(0.6,0.42,0.035),lambda P:jitter(GINGER,0.05,P,6+k),rot=0.4*k,tilt=0.25,disp=lambda P:0.08*noise3(P,2,k))

def build(kind):
    m=Mesh(); plate(m)
    xs=[-4.1,-1.95,0.2]  # 2 rows x 3 + 2 (8 pieces) -> use 2 rows of 4 tighter
    k=0
    for row,yy in enumerate([-1.1,1.1]):
        for i in range(4):
            x=-4.6+i*2.18 + (0.1 if row else 0)
            piece(m,x,yy,rng.uniform(0,TAU),kind,100+k);k+=1
    garnish(m,4.6,0)
    V,C,F=m.arrays()
    # z-up -> y-up, scale to meters (piece radius 1.4cm)
    V=np.stack([V[:,0],V[:,2],-V[:,1]],1)*0.014
    V[:,1]-=V[:,1].min()
    return V,C,F

def normals(V,F):
    N=np.zeros_like(V); fn=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])
    for i in range(3): np.add.at(N,F[:,i],fn)
    l=np.linalg.norm(N,axis=1,keepdims=True); l[l==0]=1; return N/l

def write_glb(path,V,C,F,name):
    N=normals(V,F)
    V=V.astype('<f4');N=N.astype('<f4');C=lin(C).astype('<f4');I=F.astype('<u4').ravel()
    blobs=[V.tobytes(),N.tobytes(),C.tobytes(),I.tobytes()]
    views=[];off=0;buf=b''
    for i,bb in enumerate(blobs):
        pad=(-len(buf))%4; buf+=b'\0'*pad; off=len(buf)
        views.append({"buffer":0,"byteOffset":off,"byteLength":len(bb),"target":34963 if i==3 else 34962}); buf+=bb
    gl={"asset":{"version":"2.0","generator":"demo"},"scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"mesh":0,"name":name}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"COLOR_0":2},"indices":3,"material":0}]}],
        "materials":[{"pbrMetallicRoughness":{"baseColorFactor":[1,1,1,1],"metallicFactor":0,"roughnessFactor":0.62}}],
        "buffers":[{"byteLength":len(buf)}],"bufferViews":views,
        "accessors":[
         {"bufferView":0,"componentType":5126,"count":len(V),"type":"VEC3","min":V.min(0).tolist(),"max":V.max(0).tolist()},
         {"bufferView":1,"componentType":5126,"count":len(V),"type":"VEC3"},
         {"bufferView":2,"componentType":5126,"count":len(V),"type":"VEC3"},
         {"bufferView":3,"componentType":5125,"count":len(I),"type":"SCALAR"}]}
    js=json.dumps(gl).encode(); js+=b' '*((-len(js))%4); buf+=b'\0'*((-len(buf))%4)
    out=struct.pack('<III',0x46546C67,2,12+8+len(js)+8+len(buf))+struct.pack('<II',len(js),0x4E4F534A)+js+struct.pack('<II',len(buf),0x004E4942)+buf
    open(path,'wb').write(out)

for kind in ['kato','mango','crispy']:
    V,C,F=build(kind); write_glb(f"{sys.argv[1]}/{kind}.glb",V,C,F,kind)
    print(kind,len(V),len(F))
