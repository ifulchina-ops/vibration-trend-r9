# Vibration trend classifier: log-space active split, Huber shape fits for onset.
import json as bo,math as S
def A(cs):
 s=sorted(cs);n=len(s)
 return s[n//2]if n%2 else 0.5*(s[n//2-1]+s[n//2])
def X(t,v):
 y=[S.log(x)for x in v]
 n=len(y)
 s=sorted(y)
 b2=None;o=0.0
 for i in range(n-1):
  g=s[i+1]-s[i]
  b8=(i+1)/n
  if g>o and 0.03<=b8<=0.65:
   o=g;b2=0.5*(s[i]+s[i+1])
 if o>1.0:
  J=[(t[i],y[i])for i in range(n)if y[i]>b2]
 else:
  J=list(zip(t,y))
 b3=[]
 m=len(J)
 for i in range(m):
  if 0<i<m-1:
   a,b,c=J[i-1][1],J[i][1],J[i+1][1]
   if abs(b-a)>0.85 and abs(b-c)>0.85 and abs(a-c)<0.45:
    continue
  b3.append(J[i])
 return b3
def an(ts,ys):
 n=len(ts)
 if n<3:return 0.0
 E=[]
 step=1 if n<=40 else n//40
 ad=list(range(0,n,step))
 for a in range(len(ad)):
  for b in range(a+1,len(ad)):
   cc=ts[ad[b]]-ts[ad[a]]
   if cc>0:E.append((ys[ad[b]]-ys[ad[a]])/cc)
 return A(E)if E else 0.0
def cd(u):
 return(u**0.5,u,u**1.5,u*u,u**3,0.5*u if u<0.5 else 0.25+0.75*((u-0.5)/0.5),0.75*(u/0.5)if u<0.5 else 0.75+0.25*((u-0.5)/0.5))
class bp:
 def __init__(l,ts,ys,sig):
  l.ts=ts;l.ys=ys;l.n=len(ts);l.sig=sig
  n=l.n
  l.w=[1.0]*n
  for j in range(n):
   a=ts[j-1]if j>0 else ts[j]
   b=ts[j+1]if j<n-1 else ts[j]
   l.w[j]=max(0.2,(b-a)/2)
  import bisect
  l._bisect=bisect
  E=[]
  l.pre_med=[0.0]*(n+1)
  for i in range(n):
   bisect.insort(E,ys[i])
   m=len(E)
   l.pre_med[i+1]=E[m//2]if m%2 else 0.5*(E[m//2-1]+E[m//2])
  E=[]
  l.suf_med=[0.0]*(n+1)
  for i in range(n-1,-1,-1):
   bisect.insort(E,ys[i])
   m=len(E)
   l.suf_med[i]=E[m//2]if m%2 else 0.5*(E[m//2-1]+E[m//2])
 def ct(l,j,p):
  r=abs(l.ys[j]-p);d=2*l.sig
  return l.w[j]*(r*r if r<=d else 2*d*r-d*d)
 def cr(l,bi):
  ys=l.ys;w=l.w;d=2*l.sig;af=d*d
  c=0.0
  for j in range(l.n):
   r=ys[j]-bi(j)
   if r<0:r=-r
   c+=w[j]*(r*r if r<=d else 2*d*r-af)
  return c
 def rise(l):
  ts,ys,n=l.ts,l.ys,l.n
  o=None
  P=(0.5,1.0,1.5,2.0,3.0)
  bq=list(range(3,n-4,2))
  for i in bq:
   T=ts[-1]-ts[i]
   if T<8 or ts[i-1]-ts[0]<6:continue
   for s in range(7):
    ag=Z=ax=ao=ap=0.0
    br=[]
    for j in range(n):
     u=(ts[j]-ts[i])/T
     if u<0:u=0.0
     if s<5:g=u**P[s]
     elif s==5:g=0.5*u if u<0.5 else 0.25+0.75*((u-0.5)/0.5)
     else:g=0.75*(u/0.5)if u<0.5 else 0.75+0.25*((u-0.5)/0.5)
     br.append(g)
     aa=l.w[j]
     ag+=aa;Z+=aa*g;ax+=aa*ys[j];ao+=aa*g*g;ap+=aa*g*ys[j]
    aq=ag*ao-Z*Z
    if aq<=1e-12:continue
    R=(ag*ap-Z*ax)/aq;c=(ax-R*Z)/ag
    if R<0.1:continue
    z=0.0
    d=2*l.sig;af=d*d
    for j in range(n):
     r=ys[j]-c-R*br[j]
     if r<0:r=-r
     z+=l.w[j]*(r*r if r<=d else 2*d*r-af)
    if o is None or z<o[0]:o=(z,i)
  if o is not None:
   ce=o[1]
   for i in(ce-1,ce+1):
    if i<3 or i>=n-4 or i in bq:continue
    T=ts[-1]-ts[i]
    if T<8 or ts[i-1]-ts[0]<6:continue
    for s in range(7):
     ag=Z=ax=ao=ap=0.0
     br=[]
     for j in range(n):
      u=(ts[j]-ts[i])/T
      if u<0:u=0.0
      if s<5:g=u**P[s]
      elif s==5:g=0.5*u if u<0.5 else 0.25+0.75*((u-0.5)/0.5)
      else:g=0.75*(u/0.5)if u<0.5 else 0.75+0.25*((u-0.5)/0.5)
      br.append(g)
      aa=l.w[j]
      ag+=aa;Z+=aa*g;ax+=aa*ys[j];ao+=aa*g*g;ap+=aa*g*ys[j]
     aq=ag*ao-Z*Z
     if aq<=1e-12:continue
     R=(ag*ap-Z*ax)/aq;c=(ax-R*Z)/ag
     if R<0.1:continue
     z=0.0
     d=2*l.sig;af=d*d
     for j in range(n):
      r=ys[j]-c-R*br[j]
      if r<0:r=-r
      z+=l.w[j]*(r*r if r<=d else 2*d*r-af)
     if z<o[0]:o=(z,i)
  if o is None:return None,None
  i=o[1]
  return o[0],0.5*(ts[i-1]+ts[i])
 def step(l):
  ts,ys,n=l.ts,l.ys,l.n
  bisect=l._bisect
  o=None
  for i in range(3,n-4):
   if ts[i-1]-ts[0]<6 or ts[-1]-ts[i]<8:continue
   ay=l.pre_med[i]
   for cf in(0.0,3.0,7.0,14.0,25.0):
    az=ts[i]+cf
    r=bisect.bisect_left(ts,az)
    if n-r<4:continue
    cg=l.suf_med[r];e=cg-ay
    if e<0.08:continue
    z=0.0
    d=2*l.sig;af=d*d
    for j in range(n):
     if j<i:p=ay
     elif ts[j]>=az:p=cg
     else:p=ay+e*(ts[j]-ts[i])/max(1e-9,az-ts[i])
     r=ys[j]-p
     if r<0:r=-r
     z+=l.w[j]*(r*r if r<=d else 2*d*r-af)
    z+=cf*l.sig*l.sig*8
    if o is None or z<o[0]:o=(z,i)
  if o is None:return None,None
  i=o[1]
  return o[0],0.5*(ts[i-1]+ts[i])
 def spike(l):
  ts,ys,n=l.ts,l.ys,l.n
  bisect=l._bisect
  o=None
  for i in range(3,n-6):
   if ts[i-1]-ts[0]<6:continue
   ay=l.pre_med[i]
   by=set()
   for cu in(0.12,0.25,0.4,0.6):
    cv=i+max(3,int(cu*(n-i)))
    for j in(cv,i+3,i+8,i+20):
     if i+3<=j<n-2:by.add(j)
   if not by:continue
   E=[]
   a8={}
   for j in range(i+1,n-1):
    bisect.insort(E,ys[j-1])
    if j in by:
     m=len(E)
     a8[j]=E[m//2]if m%2 else 0.5*(E[m//2-1]+E[m//2])
   for j in by:
    a0=a8[j];cw=l.suf_med[j];ch=a0-ay
    if ch<0.2:continue
    z=0.0
    d=2*l.sig;af=d*d
    for k in range(n):
     if k<i:p=ay
     elif k<j:
      f=min(1.0,(k-i+1)/max(1.0,(j-i)/3));p=ay+ch*f
     else:
      f=min(1.0,(k-j+1)/max(1.0,(j-i)/3));p=a0+(cw-a0)*f
     r=ys[k]-p
     if r<0:r=-r
     z+=l.w[k]*(r*r if r<=d else 2*d*r-af)
    if o is None or z<o[0]:o=(z,i)
  if o is None:return None,None
  i=o[1]
  return o[0],0.5*(ts[i-1]+ts[i])
def a1(t,v):
 J=X(t,v)
 if len(J)<15:
  return 'insufficient_data',None
 C=[p[0]for p in J];I=[p[1]for p in J]
 ah=len(J)
 if C[-1]-C[0]<14:
  return 'insufficient_data',None
 if ah>300:
  B=300;ts=[];ys=[]
  for b in range(B):
   a=b*ah//B;c=(b+1)*ah//B
   if c>a:ts.append(A(C[a:c]));ys.append(A(I[a:c]))
 else:
  ts,ys=C,I
 n=len(ts)
 N=[A(ys[max(0,i-2):min(n,i+3)])for i in range(n)]
 b4=[abs(ys[i+1]-ys[i])for i in range(n-1)]
 sig=max(0.02,1.4826*A(b4)/S.sqrt(2))if b4 else 0.05
 bs=[abs(N[i+1]-N[i])for i in range(n-1)]
 Q=max(0.015,1.4826*A(bs)/S.sqrt(2))if bs else 0.04
 a9=bp(ts,ys,sig)
 o=None;ci=sum(ys);bt=0.0
 for k in range(1,n):
  bt+=ys[k-1]
  if k<6 or n-k<5:continue
  ai=abs((ci-bt)/(n-k)-bt/k)*S.sqrt(k*(n-k)/n)
  if o is None or ai>o[0]:o=(ai,k)
 ai,k=o
 pre_med=A(ys[:k]);a2=A(ys[k:])
 e=a2-pre_med
 cx=max(5,n//6)
 ae=A(ys[-cx:])
 b9=max(8,n//3)
 W=an(ts[-b9:],ys[-b9:])
 O=max(N);D=N.index(O)
 ba=Q*S.sqrt(1.0/max(1,k)+1.0/max(1,n-k))*1.5
 U=e>max(0.12,2.5*ba)and ai>2.8*Q
 if U:
  h=k+(n-k)//2
  bj=(A(ys[k:h])-pre_med>0.45*e and A(ys[h:])-pre_med>0.45*e and ae-pre_med>0.5*e)
  if not bj:U=False
 ar=I[:max(6,ah-8)]
 cj=A(ar)
 bu=A([y for y in ar if y>=cj])
 bz=bu+max(0.15,2.5*Q)
 F=[];i=ah-1
 while i>=0 and I[i]>bz:
  F.append(i);i-=1
 F=F[::-1]
 at=False
 if 2<=len(F)<=5 and i>=5 and C[-1]-0.5*(C[i]+C[F[0]])<7:
  ab=max(I[:i+1]);aj=A([I[j]for j in F])
  ck=C[F[0]]-C[i];a3=I[F[0]]>=I[F[-1]]+0.15
  if ab<aj-0.12 and not(ck>9 and a3):
   at=True
 if at:
  ak=F[0]
  G=False
  if ak>=15 and C[ak-1]-C[0]>=14:
   ca=sum(I[:ak]);a4=0.0;Y=None
   for au in range(1,ak):
    a4+=I[au-1]
    if au<6 or ak-au<5:continue
    g=abs((ca-a4)/(ak-au)-a4/au)*S.sqrt(au*(ak-au)/ak)
    if Y is None or g>Y[0]:Y=(g,au)
   cy,cl=Y
   cm=A(I[cl:ak])-A(I[:cl])
   G=cm>max(0.13,3.0*ba)and cy>3.2*Q
  if not G:
   return 'insufficient_data',None
 if D>=6 and D<n-3:
  bb=A(N[:max(6,n//4)])
  b0=bb+0.6*max(O-bb,0.01)
  bk=D
  while bk>0 and N[bk-1]>b0:bk-=1
  bv=ys[:bk]if bk>=6 else ys[:D]
  ac=A(bv)
  bc=[y for y in bv if y>=ac]
  q=A(bc)if bc else ac
  K=O-q
  bd=q+0.3*max(K,0.01)
  av=D
  while av>bk and N[av-1]>bd:av-=1
  a5=D
  while a5<n-1 and N[a5+1]>bd:a5+=1
  a6=ts[a5]-ts[av];bw=a5-av+1
  V=q+0.5*max(K,0.01)
  aw=any(N[j]<V and N[min(j+1,n-1)]<V and N[min(j+2,n-1)]<V for j in range(a5,n))
  a7=A(N[av:a5+1]);bl=a7-q
  bm=(ae-q)/max(bl,0.01)
  b1=q+0.45*max(K,0.01)
  be=D
  while be<n-1 and N[be+1]>b1:be+=1
  al=be<n-max(3,n//10)
  if K>0.25 and a6>=2.5 and bw>=3 and aw and bm<0.65 and al:
   M,L=a9.spike()
   bf,_=a9.step()
   if M is not None and(bf is None or M<bf):
    b5=q+max(0.15*K,1.2*sig)
    for j in range(max(1,av-12),av+3):
     if N[j]>b5 and A(N[j:min(n,j+5)])>b5:
      L=0.5*(ts[j-1]+ts[j]);break
    b6=min(range(ah),key=lambda j:abs(C[j]-L))
    if ah-b6>=7 and C[-1]-C[b6]>=7:
     return 'spike_recovery',L
 if U:
  am=W*max(1.0,ts[-1]-ts[-b9])
  M,L=a9.step()
  bg,bx=a9.rise()
  bn=(bg is not None and M is not None and bg<M-0.02*M and W>0.0012 and am>0.06)
  if bn:
   H=bx;bh='sustained_rise'
  else:
   H=L;bh='step_stable'
  if H is None:
   H=0.5*(ts[k-1]+ts[k])
  cn=min(range(ah),key=lambda j:abs(C[j]-H))
  if ah-cn<7 or C[-1]-C[cn]<7:
   return 'insufficient_data',None
  return bh,H
 return 'no_change',None
def b7(co,cb):
 d=bo.load(open(co))
 bh,H=a1(d['timestamps'],d['values'])
 bo.dump({'label':bh,'onset_time':H},open(cb,'w'))
if __name__=='__main__':
 import sys,os,glob
 if len(sys.argv)>2:
  b7(sys.argv[1],sys.argv[2])
 else:
  cz=os.environ.get('MAKEFUN_INPUT_DIR','/input')
  cp=os.environ.get('MAKEFUN_OUTPUT_DIR','/output')
  os.makedirs(cp,exist_ok=True)
  for cq in sorted(glob.glob(cz+'/*.in')):
   b7(cq,cp+'/'+os.path.basename(cq)[:-3]+'.out')
