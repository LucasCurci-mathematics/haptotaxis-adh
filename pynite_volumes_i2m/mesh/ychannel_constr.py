# -*- coding: utf-8 -*-
"""
Created on Mon May 20 09:37:14 2019

@author: fhubert
"""

import edgestruct as es
import numpy as np
import matplotlib.pyplot as plt
from pynite_volumes_i2m.stdvf import DDFV_mesh as ddfvm

plt.close('all')

castest = 7
filename = '../../mesh_files/pvm/'+'ychannel_'+str(castest)
figname = filename+'.png'
if castest == 0:
    Nb=3
    alpha=np.array([180,270,0])/180*np.pi
    L=np.array([8,6.5,8])
    delta=np.array([1.5,1,1.5])
    
if castest == 1:
    Nb=3
    alpha=np.array([270,30,130])/180*np.pi
    L=np.array([7,7.5,8])
    delta=np.array([1.2,1,1.5])
if castest == 2:
    Nb=3
    alpha=np.array([270,20,160])/180*np.pi
    L=np.array([7,7.5,8])
    delta=np.array([1.2,1.5,1.5])    
if castest==3:
    Nb=3
    alpha=np.array([180,300,40])/180*np.pi
    L=np.array([5,5,5])
    delta=np.array([1.2,1,1.5])
    
if castest==4:
    Nb=3
    alpha=np.array([180,300,60])/180*np.pi
    L=np.array([5,5,5])+1/2/np.sqrt(3)
    delta=np.array([1,1,1])
    
    
if castest==5:
    Nb=3
    alpha=np.array([180,300,45])/180*np.pi
    L=np.array([5,5,5])+0.2
    delta=np.array([1,2/(1+np.sqrt(3)),2/(1+np.sqrt(3))*np.sqrt(3)/np.sqrt(2)])
    
if castest==6:
    Nb=4
    alpha=np.array([180,-90,0,90])/180*np.pi
    L=np.array([5,5,5,5])
    delta=np.array([1,1,1,1])  
    
if castest==7:
    Nb=4
    alpha=np.array([180,-120,20,110])/180*np.pi
    L=np.array([5.5,5,5,5])
    delta=np.array([1,1.2,1,1.3])     
    
N=np.zeros(Nb,int)
for i in range(Nb) :
    
    N[i]=round(L[i]/delta[i]-1e-12)-1
  

Nvol=int(1+Nb+sum(N)) 
Nvert=int(Nb+2*sum(N+1))
print('N=',N)
print('nvol=',Nvol,' nvert=',Nvert)  

P=np.zeros((Nb,2))
Qm=np.zeros((Nb,2))
Qp=np.zeros((Nb,2))
Qint=np.zeros((Nb,2))
Nx=np.zeros((Nb,2))
col=['b','c','g','m']

for i in range(Nb):
    P[i,0]=L[i]*np.cos(alpha[i])
    P[i,1]=L[i]*np.sin(alpha[i])
    Qm[i,0]=P[i,0]+np.sin(alpha[i])*delta[i]/2
    Qm[i,1]=P[i,1]-np.cos(alpha[i])*delta[i]/2
    Qp[i,0]=P[i,0]-np.sin(alpha[i])*delta[i]/2
    Qp[i,1]=P[i,1]+np.cos(alpha[i])*delta[i]/2
    ii=(i+1)%Nb
    Qint[i,0]=(delta[i]*np.cos(alpha[ii])+delta[ii]*np.cos(alpha[i]))/(np.sin(alpha[ii]-alpha[i]))/2
    Qint[i,1]=(delta[i]*np.sin(alpha[ii])+delta[ii]*np.sin(alpha[i]))/(np.sin(alpha[ii]-alpha[i]))/2
    Nx[i,0]=-P[i,0]/L[i]
    Nx[i,1]=-P[i,1]/L[i]
    

centers=np.zeros((Nvol,2))
vert=np.zeros((Nvert,2))
nc=0

# creation of the centers    
for i in range(Nb):
    nc+=1
    ii=(i-1)%Nb
    centers[nc,0]=0.5*(P[i,0]+(N[i])*delta[i]*Nx[i,0]+0.5*Qint[i,0]+0.5*Qint[ii,0])
    centers[nc,1]=0.5*(P[i,1]+(N[i])*delta[i]*Nx[i,1]+0.5*Qint[i,1]+0.5*Qint[ii,1])
    for j in range(1,N[i]+1):
        nc+=1
        centers[nc,0]=P[i,0]+(N[i]-j+1/2)*delta[i]*Nx[i,0]
        centers[nc,1]=P[i,1]+(N[i]-j+1/2)*delta[i]*Nx[i,1]
# creation of the vertices        
nv=-1
for i in range(Nb):
    nv+=1
    print(nv)
    vert[nv,:]=Qint[i,:]
for i in range(Nb):
    for j in range(N[i]+1):
        nv+=1
     #   print('-',i,j,nv)
        vert[nv,0]=  Qm[i,0]+(N[i]-j) *delta[i]*Nx[i,0]
        vert[nv,1]=  Qm[i,1]+(N[i]-j) *delta[i]*Nx[i,1]
    for j in range(N[i]+1):
        nv+=1
      
        vert[nv,0]=  Qp[i,0]+(N[i]-j) *delta[i]*Nx[i,0]    
        vert[nv,1]=  Qp[i,1]+(N[i]-j) *delta[i]*Nx[i,1] 
# creation of inner edges
nin=sum(N+1)
inner=np.zeros((2,nin),int)
Kin=np.zeros((nin,),int)
Lin=np.zeros((nin,),int)
ia=-1
pos0=Nb-1
pos1=Nb-1
pos=1
for i in range(Nb):
    ia+=1
    inner[0,ia]=i
    inner[1,ia]=(i-1)%Nb
    Kin[ia]=0
    Lin[ia]=pos
    pos1+=N[i]+1
    for j in range(1,N[i]+1):
        ia+=1
        inner[0,ia]=j+pos0
        inner[1,ia]=j+pos1
        Kin[ia]=pos+j-1
        Lin[ia]=pos+j
    pos0=pos1+1+N[i]
    pos1=pos1+1+N[i]  
    pos=pos+N[i]+1
print('inner',inner)  
print('Kin',Kin)
print('Lin',Lin)  
print('nin',nin,ia)    
# creation of boundary edges
nbnd=Nb+2*sum(N+1)
bnd=np.zeros((2,nbnd),int)
Kbnd=np.zeros((nbnd,),int)

ib=-1
pos0=Nb-1
pos=1
for i in range(Nb):
    ib+=1
    bnd[0,ib]=(i-1)%Nb
    bnd[1,ib]=pos0+1
    Kbnd[ib]= pos
    for j in range(N[i]):
        ib+=1
        bnd[0,ib]=pos0+1+j
        bnd[1,ib]=pos0+2+j
        Kbnd[ib]= pos+j+1
    pos0+=N[i]+1
    ib+=1
    bnd[0,ib]=i
    bnd[1,ib]=pos0+1
    Kbnd[ib]= pos
    
    for j in range(N[i]):
        ib+=1
        bnd[0,ib]=pos0+j+1
        bnd[1,ib]=pos0+j+2
        Kbnd[ib]= pos+j+1    
    pos+=N[i]+1
    pos0+=N[i]+1
pos0=Nb-1
pos=0   
for i in range(Nb):
    ib+=1 
    bnd[0,ib]=pos0+1+N[i]
    bnd[1,ib]=pos0+2+2*N[i]
    Kbnd[ib]= pos+N[i]+1
    pos0+=2*N[i]+2
    pos+=N[i]+1
    
#for i in range(nbnd):    
#    print(i,'bnd',bnd[:,i],'Kbnd',Kbnd[i])
#  
#print('nbnd',nbnd,ib+1) 
m=  es.Mesh(centers, vert, inner, bnd, Kin, Lin, Kbnd)  
# draw for checking
plt.figure(1)   
for i in range(Nb):
    ii=(i+1)%Nb
    plt.plot([0,P[i,0]],[0,P[i,1]],':',color=col[i])
    plt.plot([Qint[i,0],Qp[i,0]],[Qint[i,1],Qp[i,1]],':',color=col[i])
    plt.plot([Qint[i,0],Qm[ii,0]],[Qint[i,1],Qm[ii,1]],':',color = col[ii])
    plt.plot(Qm[i:i+1,0],Qm[i:i+1,1],'o',color=col[i])
    plt.plot(Qp[i:i+1,0],Qp[i:i+1,1],'o',color=col[i])
    plt.plot([Qm[i,0],Qp[i,0]],[Qm[i,1],Qp[i,1]],color=col[i])


plt.plot(centers[:,0],centers[:,1],'.r')
plt.plot(vert[:,0],vert[:,1],'*m')
plt.axis('equal')

plt.figure(2,figsize=[10,10])
m.plotmesh()
ffilename=filename+'.'
m.savemesh(ffilename,True)
plt.savefig(figname)

m=ddfvm.DDFV(m)

plt.figure(3,figsize=[10,10])
m.plotmesh_primal_dual_diamond(primal_number=True)
figname=filename+'_primal.png'
plt.savefig(figname)
plt.figure(4,figsize=[10,10])
m.plotmesh_primal_dual_diamond(dual=True, dual_number=True,ind_vert_bnd=[7,12,17,22, 27,32])
figname=filename+'_dual.png'
plt.savefig(figname)
plt.figure(5,figsize=[10,10])
m.plotmesh_primal_dual_diamond(diamond_int=True, diamond_int_number=True, diamond_ext=True, diamond_ext_number=True)
figname=filename+'_diamand.png'
plt.savefig(figname)