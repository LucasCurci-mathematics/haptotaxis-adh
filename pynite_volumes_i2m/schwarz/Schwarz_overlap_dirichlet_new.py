#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar  2 08:48:18 2021

@author: florencehubert
"""

# Schwarz algorithms for ddfv-overlap-dirichlet transmission
from pynite_volumes_i2m.mesh import edgestruct as es
from pynite_volumes_i2m.stdvf import DDFV_basics as ddfv
from pynite_volumes_i2m.stdvf import DDFV_mesh as ddfvm

import scipy.sparse as spsp
import scipy.sparse.linalg as spla
import numpy as np
import matplotlib.pyplot as plt
import os

import pynite_volumes_i2m.exact.general as gen
import csv
from Schwarz_basics import *


plt.close('all')

DIR=os.getcwd()
#----------------------
castest=3
defpb=1
typeDDFV='classic'
choix_maillage =5
init='rand'
niter=1
#----------------------
xmin1=0;xmax1=1.5;ymin=0;ymax=1;xmin2=1;xmax2=2.5
#------------------------------------------------
xshift2=0
xshift2b=0
if choix_maillage==1:
    conforme=True
    nom_maillage1='rect2_dilaterect2_1'
    nom_maillage2='dilaterect2_rect2_0_new'#modifier
    nom_maillage_omega='rect2_dilate2_rect2_1'
    gamma1edge=np.array([8,9])
    gamma1s=[10]
    gamma21edge=[1,5]
    gamma21s=[5]
    gamma2edge=np.array([8,9])
    gamma2s=[10]
    gamma12edge=[1,5]
    gamma12s=[5]
    
    connect1C=np.arange(6)
    connect1V=np.arange(12)
    connect2C=np.array([7,6,9,8,4,5])
    connect2V=np.array([13,12,9,15,14,10,17,16,11,2,5,8])  
    connect1bnd_e=np.array([0,1,2,3,4,5,6,7])#numera des aretes dans bar omega
    connect1bnd=np.array([0,1,2,3,4,5,6,7])# numero des aretes du bord de Omega_1 incluse dans bord de bar Omega
    connect2bnd_e=np.array([10,11,8,3,12,13,9,7])#numera des aretes dans bar omega
    connect2bnd=np.array([0,1,2,3,4,5,6,7])# numero des aretes du bord de Omega_1 incluse dans bord de bar Omega
 
    gamma1b=[7,8]
    gamma2b=[1,5]
    
if choix_maillage==2:
    conforme=True
    nom_maillage1='rect2_dilaterect2_1_new'
    nom_maillage2='dilaterect2_rect2_1_new'
    nom_maillage_omega='rect2_dilaterect2_rect2_1'
    gamma1edge=np.array([1,4])
    gamma1s=[3]
    gamma21edge=[1,5]
    gamma21s=[5]
    gamma2edge=np.array([1,4])
    gamma2s=[3]
    gamma12edge=[1,5]
    gamma12s=[5] 
    
    connect1C=np.array([5,4,7,6,1,0,3,2])
    connect1V=np.array([10,9,2,12,11,5,14,13,8,1,0,4,3,7,6])
    connect2C=np.array([4,5,6,7,8,9,10,11])
    connect2V=np.array([2,9,10,5,11,12,8,13,14,15,16,17,18,19,20])  
    
    connect1bnd_e=np.array([8,3,2,10,7,6,0,1,4,5])#numera des aretes dans bar omega
    connect1bnd=np.array([0,2,3,5,6,7,8,9,10,11])# numero des aretes du bord de Omega_1 incluse dans bord de bar Omega
    connect2bnd_e=np.array([3,8,9,7,10,11,12,13,14,15])#numera des aretes dans bar omega
    connect2bnd=np.array([0,2,3,5,6,7,8,9,10,11])# numero des aretes du bord de Omega_1 incluse dans bord de bar Omega
 
    gamma1b=[8,11]
    gamma2b=[1,5]
    
if choix_maillage==3:
    conforme=False
    nom_maillage1='rect2_dilaterect2_1'
    nom_maillage2='dilaterect2_rect2_1_new'
    nom_maillage_omega1='rect2_dilate2_rect2_1'
    nom_maillage_omega2='rect2_dilaterect2_rect2_1'
    gamma1edge=np.array([8,9])
    gamma1s=[10]
    gamma21edge=[1,5]
    gamma21s=[5]
    gamma2edge=np.array([1,4])
    gamma2s=[3]
    gamma12edge=[1,5]
    gamma12s=[5]
    
    connect1C=np.array([0,1,2,3,4,5])
    connect1V=np.array([0,1,2,3,4,5,6,7,8,9,10,11])
    connect2C=np.array([4,5,6,7,8,9,10,11])
    connect2V=np.array([2,9,10,5,11,12,8,13,14,15,16,17,18,19,20])  
    
    connect1bnd_e=np.array([0,1,2,3,4,5,6,7])#numera des aretes dans bar omega
    connect1bnd=np.array([0,1,2,3,4,5,6,7])# numero des aretes du bord de Omega_1 incluse dans bord de bar Omega
    connect2bnd_e=np.array([3,8,9,7,10,11,12,13,14,15])#numera des aretes dans bar omega
    connect2bnd=np.array([0,2,3,5,6,7,8,9,10,11])# numero des aretes du bord de Omega_2 incluse dans bord de bar Omega
 
    gamma1b=[7,8]
    gamma2b=[1,5]
    
if choix_maillage==4:
    conforme=True
    nom_maillage1='bench1_dilaterect2_0'
    nom_maillage2='dilaterect2_rect2_1_new'
    nom_maillage_omega='bench1_dilaterect2_rect2_1'
    gamma1edge=np.array([9,10])
    gamma1s=[15]
    
    gamma21edge=[8,3]
    gamma21s=[6]
    gamma2edge=np.array([1,4])
    gamma2s=[3]
    gamma12edge=[1,5]
    gamma12s=[5]
    
    connect1C=np.arange(18)
    connect1V=np.arange(18)
    connect2C=np.array([14,15,16,17,18,19,20,21])
    connect2V=np.array([5,12,13,6,14,15,2,16,17,18,19,20,21,22,23])  
    
    connect1bnd=np.array([0,1,2,3,4,5,6,7,8,11])# numero des aretes du bord de Omega_1 incluse dans bord de bar Omega
    connect1bnd_e=np.array([0,1,2,3,4,5,6,7,8,10])#numera des aretes dans bar omega
    connect2bnd_e=np.array([7,8,9,3,10,11,12,13,14,15])#numera des aretes dans bar omega
    connect2bnd=np.array([0,2,3,5,6,7,8,9,10,11])# numero des aretes du bord de Omega_2 incluse dans bord de bar Omega
 
    gamma1b=[21,24]
    gamma2b=[8,3]
    
if choix_maillage==5:
    conforme=False
    nom_maillage1='bench1_dilatebench1_0'
    nom_maillage2='dilaterect2_rect2_1_new'
    nom_maillage_omega1='bench1_dilatebench1_rect2_1' 
    nom_maillage_omega2='bench1_dilaterect2_rect2_1'    
    gamma1edge=np.array([11,9])
    gamma1s=[16]
    gamma21edge=[9,3]
    gamma21s=[6]
    gamma2edge=np.array([1,4])
    gamma2s=[3]
    gamma12edge=[1,5]
    gamma12s=[5]
    
    connect1C=np.arange(28)
    connect1V=np.arange(21)
    connect2C=np.array([14,15,16,17,18,19,20,21])
    connect2V=np.array([5,12,13,6,14,15,2,16,17,18,19,20,21,22,23])  
    
    connect1bnd_e=np.array([0,1,2,3,4,5,6,7,8,10])#numera des aretes dans bar omega
    connect1bnd=np.array([0,1,2,3,4,5,6,7,8,11])# numero des aretes du bord de Omega_1 incluse dans bord de bar Omega
    connect2bnd_e=np.array([7,8,9,3,10,11,12,13,14,15])#numera des aretes dans bar omega
    connect2bnd=np.array([0,2,3,5,6,7,8,9,10,11])# numero des aretes du bord de Omega_1 incluse dans bord de bar Omega
 
    gamma1b=[25,29]
    gamma2b=[8,3]
    
if choix_maillage==6:
    conforme=False
    nom_maillage1='mesh1_1'
    nom_maillage2='rect4_1'
    nom_maillage_omega1='bench1_maillage_recouvrement_rect2_1' 
    nom_maillage_omega2='maillage_recouvrement_bench1_rect4_1'    
    gamma1edge=np.array([15,7,6,8])
    gamma1s=[32,13,14]
    gamma21edge=[52,12,8,15]
    gamma21s=[24,2,3]
    
    gamma2edge=np.array([1,6,8,10])
    gamma2s=[5,10,15]
    gamma12edge=[1,7,14,21]
    gamma12s=[7,12,17]
    
    connect1C=np.arange(56)
    connect1V=np.arange(37)
    
    connect2C=np.arange(28,44)
    connect2V=np.array([5,21,22,23,24,6,25,26,27,28,2,29,30,31,32,15,33,34,35,36,14,37,38,39,40])  
    
    connect1bnd_e=np.array([0,1,2,3,4,5,6,8,9,10,11,12])#numera des aretes dans bar omega
    connect1bnd=np.array([0,1,2,3,4,5,9,10,11,12,13,14])# numero des aretes du bord de Omega_1 incluse dans bord de bar Omega
    connect2bnd_e=np.array([5,10,11,12,13,14,15,16,9,17,18,19])#numera des aretes dans bar omega
    connect2bnd=np.array([0,2,3,4,5,7,9,11,12,13,14,15])# numero des aretes du bord de Omega_1 incluse dans bord de bar Omega
 
    gamma1b=[73,39,37,42]
    gamma2b=[16,8,10,31]
    xshift2=1.5
    xshift2b=1.
        

X = gen.linear([0.0, 1.0]).asCinf(2)
Y = gen.linear([0.0, 0.0, 1.0]).asCinf(2)

def testdom(m,ind,dom):
    if dom==1:
        return np.where(m.centres[ind,0]>xmax1)[0]
    if dom==2:
        return np.where(m.centres[ind,0]<xmin2)[0]
    
    

# Tests
if defpb==1: 
        eta=0.0+0.0*X 
        # Anisotropie
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0*X],[0.*X,1.+0.0*X]]) )
        nomtest='Laplace eta=0'
if defpb==2: 
        eta=0.0+0.0*X 
        # Anisotropie
        Adiff=gen.CinfArray(np.array([[1.5+0.0*X,0.5+0*X],[0.5+0*X,1.5+0.0*X]]) )
        nomtest='Mild anisotropy eta=0'
if castest==1:
    ue=0.0*X
   
if castest==2:
    ue=X*(2.5-X)*Y*(1-Y)
   
if castest==3:
    ue=X
       
if castest==4:
    ue=Y*(X-1.5)
    
if castest==5:
    ue= (gen.sin@(np.pi*X))*(gen.sin@(np.pi*Y))
  
if castest==6:
    ue=10*Y*(1-Y)    
    
if castest==7:
    ue=X*(2.5-X)   
    
if castest==8:
    ue= (gen.sin@(np.pi*(X-1.25)))*(gen.sin@(np.pi*Y)) *(gen.sin@(np.pi*(X+Y-1.25)))   

if castest==9:
    ue=(X)*(2.5-X)-Y*(1-Y)    
    
source= -gen.div(Adiff.dot(gen.gradient(ue)))+eta*ue  


# reconstruction des uL sur la frontiere de domb
def reconstruct_uL_mat(dom,m,gamma,phiV,phiC,domb,mb,gammab,phiVb,phiCb,phiCb_bnd):
     S0=phiV[m.inner[0][gamma]]
     S1=phiV[m.inner[1][gamma]]
    
#     K1=m.Kin[gamma]
     K2=m.Lin[gamma]
     ind=testdom(m,K2,domb)
#     K=phiC[K1]
#     K[ind2]=phiC[K2[ind]]
     
     D=m.m0Ks_i[gamma]+m.m1Ks_i[gamma]
     D2=m.m0Ls_i[gamma]+m.m1Ls_i[gamma]
     D[ind]=D2[ind]
    
     
     Kb=phiCb[mb.Kbnd[gammab]]
     Db=mb.mesD_b[gammab]
     
     
     Dtot=D+Db
     
     return phiCb_bnd[gammab],Kb,-D/Dtot
 
def reconstruct_uL_iter(dom,u,m,gamma,phiV,phiC,domb,mb,gammab,phiVb,phiCb):
     S0=phiV[m.inner[0][gamma]]
     S1=phiV[m.inner[1][gamma]]
    
     K1=m.Kin[gamma]
     K2=m.Lin[gamma]
     ind=testdom(m,K2,domb)
     K=phiC[K1]
     
     K[ind]=phiC[K2[ind]]
     
     D=m.m0Ks_i[gamma]+m.m1Ks_i[gamma]
     D2=m.m0Ls_i[gamma]+m.m1Ls_i[gamma]
     D[ind]=D2[ind]
     
     N01=m.N01K_i[gamma]
     N01[ind]=m.N01L_i[gamma][ind] #normale cote m
     
     Kb=phiCb[mb.Kbnd[gammab]]
     Db=mb.mesD_b[gammab]
     
     N01b=mb.N01_b[gammab] # normale cote mb
    # print(N01)
    # print(N01b)
    
     # il faut vérifier que la normale pointe dans le bon sens
     iind=np.where(geo.multscalar(N01b,N01)<0)
    # print(iind)
     N01[iind]*=-1
    
     
     
     Dtot=D+Db
     
     deltaN=[Db[i]*N01[i]-D[i]*N01b[i] for i in range(len(gamma))]
    
     alD=geo.multscalar(geo.multmatvect(Adiff(m.xs_i[gamma]),m.NKL_i[gamma]), m.NKL_i[gamma])*Dtot
     beD=geo.multscalar(geo.multmatvect(Adiff(m.xs_i[gamma]),m.NKL_i[gamma]), deltaN)
     lambdaD=beD/alD
     
#     print('lD',lambdaD)
#     print('Dtot',Dtot)
#     print('alD',alD)
#     print('beD',beD)
#     print('deltaN',deltaN)
#     print('K',K)
#     print('Kb',Kb)
#     print('N01',N01)
#     print('N01b',N01b)
##     print('uK1',u[K1])
##     print('uK2',u[K2])
#     print('D',D/Dtot)
#     print('Db',Db/Dtot)
     
     return Db*u[K]/Dtot-lambdaD*(u[S1]-u[S0])
# reconstruction des uL
def reconstruct_uL(m,u,gamma,phiV,phiC):
     S0=phiV[m.inner[0][gamma]]
     S1=phiV[m.inner[1][gamma]]
     K1=phiC[m.Kin[gamma]]
     K2=phiC[m.Lin[gamma]]
     D1=m.m0Ks_i[gamma]+m.m1Ks_i[gamma]
     D2=m.m0Ls_i[gamma]+m.m1Ls_i[gamma]
     D=m.mesD_i[gamma]
     deltaN=[D2[i]*m.N01K_i[gamma[i]]-D1[i]*m.N01L_i[gamma[i]] for i in range(len(gamma))]
     alD=geo.multscalar(geo.multmatvect(Adiff(m.xs_i[gamma]),m.NKL_i[gamma]), m.NKL_i[gamma])*D
     beD=geo.multscalar(geo.multmatvect(Adiff(m.xs_i[gamma]),m.NKL_i[gamma]), deltaN)
     lambdaD=beD/alD    
#     print('lD',lambdaD)
#     print('K1',K1)
#     print('K2',K2)
#     print('uK1',u[K1])
#     print('uK2',u[K2])
#     print('D1D',D1/D)
#     print('D2D',D2/D)
     
     return (D2*u[K1]+D1*u[K2])/D-lambdaD*(u[S1]-u[S0])
     
  
# mesh for Omega_1
m1=es.load('../../mesh_files/pvm/'+nom_maillage1+'.Mesh.pvm')
m1=ddfvm.DDFV(m1,typeDDFV)
plt.figure()
m1.plotmesh_primal_dual_diamond()

# mesh for Omega_2
m2=es.load('../../mesh_files/pvm/'+nom_maillage2+'.Mesh.pvm')

m2.centres[:,0]=m2.centres[:,0]+xshift2
m2.vert[:,0]=m2.vert[:,0]+xshift2
#name='../../mesh_files/pvm/dilaterect2_rect2_0_new.Mesh.pvm'
#m2.savemesh(name,replace=True)
m2=ddfvm.DDFV(m2,typeDDFV)
plt.figure()
m2.plotmesh_primal_dual_diamond()
# Numbering the unknowns - OMega1
phiC1=np.arange(m1.nvol)
cnum1=m1.nvol
phiV1=np.arange(cnum1,cnum1+m1.nvert)
cnum1+=m1.nvert
# phiV_bnd =-1 sommet interieur, phiV_bnd = 1 sommet exterieur
phiV1_bnd=np.ones(m1.nvert)
ind1=np.where((m1.vert[:,0]-xmin1>0)*(xmax1-m1.vert[:,0]>0)*(m1.vert[:,1]-ymin>0)*(ymax-m1.vert[:,1]>0)) #liste des sommets interieur   
phiV1_bnd[ind1]=-1
phiC1_bnd=np.arange(cnum1,cnum1+m1.nbnd)
cnum1+=m1.nbnd
D1_bnd=phiC1,phiV1,phiC1_bnd,phiV1_bnd 
Nunk1=m1.nvol+m1.nvert+m1.nbnd
# Numbering the unknowns - OMega2
phiC2=np.arange(m2.nvol)
cnum2=m2.nvol
phiV2=np.arange(cnum2,cnum2+m2.nvert)
cnum2+=m2.nvert
# phiV_bnd =-1 sommet interieur, phiV_bnd = 1 sommet exterieur
phiV2_bnd=np.ones(m2.nvert)
ind2=np.where((m2.vert[:,0]-xmin2>0)*(xmax2-m2.vert[:,0]>0)*(m2.vert[:,1]-ymin>0)*(ymax-m2.vert[:,1]>0)) #liste des sommets interieur   
phiV2_bnd[ind2]=-1
phiC2_bnd=np.arange(cnum2,cnum2+m2.nbnd)
cnum2+=m2.nbnd
D2_bnd=phiC2,phiV2,phiC2_bnd,phiV2_bnd 
Nunk2=m2.nvol+m2.nvert+m2.nbnd

if conforme :
    #mesh for bar Omega
    m=es.load('../../mesh_files/pvm/'+nom_maillage_omega+'.Mesh.pvm')
    m=ddfvm.DDFV(m,typeDDFV)
    plt.figure()
    m.plotmesh_primal_dual_diamond()
else:
    # mesh for bar Omega_1
    m1b=es.load('../../mesh_files/pvm/'+nom_maillage_omega1+'.Mesh.pvm')
    m1b=ddfvm.DDFV(m1b,typeDDFV)
    plt.figure()
    m1b.plotmesh_primal_dual_diamond()
    #mesh for bar Omega_2
    m2b=es.load('../../mesh_files/pvm/'+nom_maillage_omega2+'.Mesh.pvm')
    m2b.centres[:,0]=m2b.centres[:,0]+xshift2b
    m2b.vert[:,0]=m2b.vert[:,0]+xshift2b
    m2b=ddfvm.DDFV(m2b,typeDDFV)
    plt.figure()
    m2b.plotmesh_primal_dual_diamond()

# détermination des solutions sur Omega

# castest=1 les solutions sur bar omega_i sont nulles  

if conforme :
    # Assemblage des matrices pb Omegab
    phiC12=np.arange(m.nvol)
    cnum12=m.nvol
    phiV12=np.arange(cnum12,cnum12+m.nvert)
    cnum12+=m.nvert
    # phiV_bnd =-1 sommet interieur, phiV_bnd = 1 sommet exterieur
    phiV12_bnd=np.ones(m.nvert)
    ind12=np.where((m.vert[:,0]-xmin1>0)*(xmax2-m.vert[:,0]>0)*(m.vert[:,1]-ymin>0)*(ymax-m.vert[:,1]>0)) #liste des sommets interieur   
    phiV12_bnd[ind12]=-1
    phiC12_bnd=np.arange(cnum12,cnum12+m.nbnd)
    cnum12+=m.nbnd
    D12_bnd=phiC12,phiV12,phiC12_bnd,phiV12_bnd 
    Nunk12=m.nvol+m.nvert+m.nbnd
    m12_bnd={'dirstr_full': ((np.arange(m.nbnd),ue(m.xs_b)),(np.arange(m.nvert),ue(m.vert)))}   

    # Assemblage des matrices
    row12,col12,val12=ddfv.DDFVanisotropic_full_unknowns_mat(m, m12_bnd,D12_bnd,Adiff)
    row12b, col12b, val12b=ddfv.DDFVvolume(m,D12_bnd,eta)
    row12=np.concatenate((row12,row12b))
    col12=np.concatenate((col12,col12b))
    val12=np.concatenate((val12,val12b))
    A12= spsp.csr_matrix((val12, (row12, col12)),shape=(Nunk12,Nunk12))
    # contribution de la source
    rrhs12,drhs12=ddfv.DDFVsource_full_unknowns(m,source,D12_bnd)
    # contrinution dirichlet
    row_rhs12,val_rhs12=ddfv.DDFVanisotropic_full_unknowns_rhs(m, m12_bnd,D12_bnd,Adiff)
    row_rhs12=np.concatenate((rrhs12,row_rhs12))
    val_rhs12=np.concatenate((drhs12,val_rhs12))
    
    b12 = spsp.csc_matrix((val_rhs12, (row_rhs12, np.zeros(row_rhs12.shape, dtype='int'))),
                        shape=(Nunk12, 1))
   
     # resolution des systemes
    u12 = spla.spsolve(A12, b12)
    
    ue1=np.zeros(Nunk1)
    ue1[:m1.nvol]=u12[connect1C]
    ue1[m1.nvol:m1.nvert+m1.nvol]=u12[connect1V+m.nvol] 
    ue1[m1.nvert+m1.nvol+connect1bnd]=u12[connect1bnd_e+m.nvol+m.nvert] 
    ue1[m1.nvert+m1.nvol+gamma1edge]=reconstruct_uL(m,u12,gamma1b,phiV12,phiC12)
  
    ue2=np.zeros(Nunk2)
    ue2[:m2.nvol]=u12[connect2C]
    ue2[m2.nvol:m2.nvert+m2.nvol]=u12[connect2V+m.nvol]
    ue2[m2.nvert+m2.nvol+connect2bnd]=u12[connect2bnd_e+m.nvol+m.nvert] 
    ue2[m2.nvert+m2.nvol+gamma2edge]=reconstruct_uL(m,u12,gamma2b,phiV12,phiC12)
  
    plt.figure(21)
    plt.clf()
    ddfvm.plotdiscrete(m,u12,'primal',title=' bar Omega')
    plt.pause(1)
else:    
    # Assemblage des matrices pb Omega1b
    phiC1b=np.arange(m1b.nvol)
    cnum1b=m1b.nvol
    phiV1b=np.arange(cnum1b,cnum1b+m1b.nvert)
    cnum1b+=m1b.nvert
    # phiV_bnd =-1 sommet interieur, phiV_bnd = 1 sommet exterieur
    phiV1b_bnd=np.ones(m1b.nvert)
    ind1b=np.where((m1b.vert[:,0]-xmin1>0)*(xmax2-m1b.vert[:,0]>0)*(m1b.vert[:,1]-ymin>0)*(ymax-m1b.vert[:,1]>0)) #liste des sommets interieur   
    phiV1b_bnd[ind1b]=-1
    phiC1b_bnd=np.arange(cnum1b,cnum1b+m1b.nbnd)
    cnum1b+=m1b.nbnd
    D1b_bnd=phiC1b,phiV1b,phiC1b_bnd,phiV1b_bnd 
    Nunk1b=m1b.nvol+m1b.nvert+m1b.nbnd
    m1b_bnd={'dirstr_full': ((np.arange(m1b.nbnd),ue(m1b.xs_b)),(np.arange(m1b.nvert),ue(m1b.vert)))}   

    # Numbering the unknowns - OMega2
    phiC2b=np.arange(m2b.nvol)
    cnum2b=m2b.nvol
    phiV2b=np.arange(cnum2b,cnum2b+m2b.nvert)
    cnum2b+=m2b.nvert
    # phiV_bnd =-1 sommet interieur, phiV_bnd = 1 sommet exterieur
    phiV2b_bnd=np.ones(m2b.nvert)
    ind2b=np.where((m2b.vert[:,0]-xmin1>0)*(xmax2-m2b.vert[:,0]>0)*(m2b.vert[:,1]-ymin>0)*(ymax-m2b.vert[:,1]>0)) #liste des sommets interieur   
    phiV2b_bnd[ind2b]=-1
    phiC2b_bnd=np.arange(cnum2b,cnum2b+m2b.nbnd)
    cnum2b+=m2b.nbnd
    D2b_bnd=phiC2b,phiV2b,phiC2b_bnd,phiV2b_bnd 
    Nunk2b=m2b.nvol+m2b.nvert+m2b.nbnd
    m2b_bnd={'dirstr_full': ((np.arange(m2b.nbnd),ue(m2b.xs_b)),(np.arange(m2b.nvert),ue(m2b.vert)))}       

    # Assemblage des matrices
    row1,col1,val1=ddfv.DDFVanisotropic_full_unknowns_mat(m1b, m1b_bnd,D1b_bnd,Adiff)
    row1b, col1b, val1b=ddfv.DDFVvolume(m1b,D1b_bnd,eta)
    row1=np.concatenate((row1,row1b))
    col1=np.concatenate((col1,col1b))
    val1=np.concatenate((val1,val1b))
    
    A1b= spsp.csr_matrix((val1, (row1, col1)),shape=(Nunk1b,Nunk1b))
    
    row2,col2,val2=ddfv.DDFVanisotropic_full_unknowns_mat(m2b, m2b_bnd,D2b_bnd,Adiff)
    row2b, col2b, val2b=ddfv.DDFVvolume(m2b,D2b_bnd,eta)
    row2=np.concatenate((row2,row2b))
    col2=np.concatenate((col2,col2b))
    val2=np.concatenate((val2,val2b))
    A2b= spsp.csr_matrix((val2, (row2, col2)),shape=(Nunk2b,Nunk2b))
    
    # contribution de la source
    rrhs1,drhs1=ddfv.DDFVsource_full_unknowns(m1b,source,D1b_bnd)
    rrhs2,drhs2=ddfv.DDFVsource_full_unknowns(m2b,source,D2b_bnd)
    # contrinution dirichlet
    row_rhs1,val_rhs1=ddfv.DDFVanisotropic_full_unknowns_rhs(m1b, m1b_bnd,D1b_bnd,Adiff)
    row_rhs1=np.concatenate((rrhs1,row_rhs1))
    val_rhs1=np.concatenate((drhs1,val_rhs1))
    b1b = spsp.csc_matrix((val_rhs1, (row_rhs1, np.zeros(row_rhs1.shape, dtype='int'))),
                        shape=(Nunk1b, 1))
    row_rhs2,val_rhs2=ddfv.DDFVanisotropic_full_unknowns_rhs(m2b, m2b_bnd,D2b_bnd,Adiff)
    row_rhs2=np.concatenate((rrhs2,row_rhs2))
    val_rhs2=np.concatenate((drhs2,val_rhs2))
    b2b = spsp.csc_matrix((val_rhs2, (row_rhs2, np.zeros(row_rhs2.shape, dtype='int'))),
                        shape=(Nunk2b, 1))
    # resolution des systemes
    u1b = spla.spsolve(A1b, b1b)
    u2b = spla.spsolve(A2b, b2b)
    
    # projection des solutions sur les maillages OMega1 et Omega 2
   
    ue1=np.zeros(Nunk1)
    ue1[:m1.nvol]=u1b[connect1C]
    ue1[m1.nvol:m1.nvert+m1.nvol]=u1b[connect1V+m1b.nvol] 
    ue1[m1.nvert+m1.nvol+connect1bnd]=u1b[connect1bnd_e+m1b.nvol+m1b.nvert] 
    ue1[m1.nvert+m1.nvol+gamma1edge]=reconstruct_uL(m1b,u1b,gamma1b,phiV1b,phiC1b)
  
    ue2=np.zeros(Nunk2)
    ue2[:m2.nvol]=u2b[connect2C]
    ue2[m2.nvol:m2.nvert+m2.nvol]=u2b[connect2V+m2b.nvol]
    ue2[m2.nvert+m2.nvol+connect2bnd]=u2b[connect2bnd_e+m2b.nvol+m2b.nvert] 
    ue2[m2.nvert+m2.nvol+gamma2edge]=reconstruct_uL(m2b,u2b,gamma2b,phiV2b,phiC2b)
  
    
    plt.figure(11)
    plt.clf()
    ddfvm.plotdiscrete(m1b,u1b,'utau_full',title=' bar Omega 1')
    plt.pause(1)
    plt.figure(12)
    plt.clf()
    ddfvm.plotdiscrete(m2b,u2b,'utau_full',title='bar Omega 2')
    plt.pause(1)   
    
     
# initialisation de l'algorithme de Schwarz
u1bnd_cen=ue(m1.xs_b)
u2bnd_cen=ue(m2.xs_b)
u1bnd_vert=ue(m1.vert)
u2bnd_vert=ue(m2.vert)
if init=='rand':
 # domaine omega_1
     u1bnd_cen[gamma1edge]=np.random.random(len(gamma1edge))
     u1bnd_vert[gamma1s]=np.random.random(len(gamma1s))
 # domaine omega_2
     u2bnd_cen[gamma2edge]=np.random.random(len(gamma2edge))
     u2bnd_vert[gamma2s]=np.random.random(len(gamma2s))
        
        
if init=='zeros':
# domaine omega_1
   u1bnd_cen[gamma1edge]=np.zeros(len(gamma1edge))
   u1bnd_vert[gamma1s]=np.zeros(len(gamma1s))
# domaine omega_2  
   u2bnd_cen[gamma2edge]=np.zeros(len(gamma2edge))
   u2bnd_vert[gamma2s]=np.zeros(len(gamma2s))  
   
if init=='ones':
# domaine omega_1
   u1bnd_cen[gamma1edge]=np.ones(len(gamma1edge))
   u1bnd_vert[gamma1s]=np.ones(len(gamma1s))
# domaine omega_2  
   u2bnd_cen[gamma2edge]=np.ones(len(gamma2edge))
   u2bnd_vert[gamma2s]=np.ones(len(gamma2s))  

if init=='exact':
# domaine omega_1
   u1bnd_cen[gamma1edge]=reconstruct_uL_iter(2,ue2,m2,gamma12edge,phiV2,phiC2,1,m1,gamma1edge,phiV1,phiC1)
   u1bnd_vert[gamma1s]=ue2[np.array(gamma12s)+m2.nvol]
# domaine omega_2  
   u2bnd_cen[gamma2edge]=reconstruct_uL_iter(1,ue1,m1,gamma21edge,phiV1,phiC1,2,m2,gamma2edge,phiV2,phiC2)
   u2bnd_vert[gamma2s]=ue1[np.array(gamma21s)+m1.nvol] 
   
 
      
m1_bnd={'dirstr_full': ((np.arange(m1.nbnd),u1bnd_cen),(np.arange(m1.nvert),u1bnd_vert))}   
m2_bnd={'dirstr_full': ((np.arange(m2.nbnd),u2bnd_cen),(np.arange(m2.nvert),u2bnd_vert))}       

# Algorithme de Schwarz

# Assemblage des matrices
row1,col1,val1=ddfv.DDFVanisotropic_full_unknowns_mat(m1, m1_bnd,D1_bnd,Adiff)
row1b, col1b, val1b=ddfv.DDFVvolume(m1,D1_bnd,eta)
row1=np.concatenate((row1,row1b))
col1=np.concatenate((col1,col1b))
val1=np.concatenate((val1,val1b))
row1bb,col1bb,val1bb=reconstruct_uL_mat(2,m2,gamma12edge,phiV2,phiC2,1,m1,gamma1edge,phiV1,phiC1,phiC1_bnd)
row1=np.concatenate((row1,row1bb))
col1=np.concatenate((col1,col1bb))
val1=np.concatenate((val1,val1bb))
A1= spsp.csr_matrix((val1, (row1, col1)),shape=(Nunk1,Nunk1))

row2,col2,val2=ddfv.DDFVanisotropic_full_unknowns_mat(m2, m2_bnd,D2_bnd,Adiff)
row2b, col2b, val2b=ddfv.DDFVvolume(m2,D2_bnd,eta)
row2=np.concatenate((row2,row2b))
col2=np.concatenate((col2,col2b))
val2=np.concatenate((val2,val2b))
row2bb,col2bb,val2bb=reconstruct_uL_mat(1,m1,gamma21edge,phiV1,phiC1,2,m2,gamma2edge,phiV2,phiC2,phiC2_bnd)
row2=np.concatenate((row2,row2bb))
col2=np.concatenate((col2,col2bb))
val2=np.concatenate((val2,val2bb))
A2= spsp.csr_matrix((val2, (row2, col2)),shape=(Nunk2,Nunk2))

# contribution de la source
rrhs1,drhs1=ddfv.DDFVsource_full_unknowns(m1,source,D1_bnd)
rrhs2,drhs2=ddfv.DDFVsource_full_unknowns(m2,source,D2_bnd)
#iteration de l'algo
for n in range(1,niter+1):
    # construction des second membres
    row_rhs1,val_rhs1=ddfv.DDFVanisotropic_full_unknowns_rhs(m1, m1_bnd,D1_bnd,Adiff)
    row_rhs1=np.concatenate((rrhs1,row_rhs1))
    val_rhs1=np.concatenate((drhs1,val_rhs1))
    b1 = spsp.csc_matrix((val_rhs1, (row_rhs1, np.zeros(row_rhs1.shape, dtype='int'))),
                        shape=(Nunk1, 1))
    
    row_rhs2,val_rhs2=ddfv.DDFVanisotropic_full_unknowns_rhs(m2, m2_bnd,D2_bnd,Adiff)
    row_rhs2=np.concatenate((rrhs2,row_rhs2))
    val_rhs2=np.concatenate((drhs2,val_rhs2))
    b2 = spsp.csc_matrix((val_rhs2, (row_rhs2, np.zeros(row_rhs2.shape, dtype='int'))),
                        shape=(Nunk2, 1))
    # resolution des systemes
    u1 = spla.spsolve(A1, b1)
    u2 = spla.spsolve(A2, b2)
    # construction des nouvelles données de transmissions   
    # domaine omega_1
    print('dom1')
    u1bnd_cen[gamma1edge]=reconstruct_uL_iter(2,u2,m2,gamma12edge,phiV2,phiC2,1,m1,gamma1edge,phiV1,phiC1)
    u1bnd_vert[gamma1s]=u2[np.array(gamma12s)+m2.nvol]
   
    # domaine omega_2  
    print('dom2')
    u2bnd_cen[gamma2edge]=reconstruct_uL_iter(1,u1,m1,gamma21edge,phiV1,phiC1,2,m2,gamma2edge,phiV2,phiC2)
    u2bnd_vert[gamma2s]=u1[np.array(gamma21s)+m1.nvol]  
   
       
    m1_bnd={'dirstr_full': ((np.arange(m1.nbnd),u1bnd_cen),(np.arange(m1.nvert),u1bnd_vert))}   
    m2_bnd={'dirstr_full': ((np.arange(m2.nbnd),u2bnd_cen),(np.arange(m2.nvert),u2bnd_vert))}       
  
    # visualisation des solutions

  
    x=np.arange(0,1,0.1)
    
     
 
    plt.figure(5)
    plt.clf()
    ddfvm.plotdiscrete(m1,abs(u1-ue1),'primal',title='Omega 1, Primal iter='+str(n))[1]
 
     
    plt.pause(1)
    plt.figure(6)
    plt.clf()
    ddfvm.plotdiscrete(m1,abs(ue1-u1),'dual',title='Omega 1, Dual iter='+str(n))[1]
   

    
    plt.pause(1)
    plt.figure(7)
    plt.clf()
    ddfvm.plotdiscrete(m2,abs(u2-ue2),'primal',title='Omega 2, Primal iter='+str(n))
    plt.pause(1)
    plt.figure(8)
    plt.clf()
    ddfvm.plotdiscrete(m2,abs(u2-ue2),'dual',title='Omega 2, Dual iter='+str(n))
    plt.pause(1)
    plt.figure(9)
    plt.clf()
    ddfvm.plotdiscrete(m1,abs(u1-ue1),'utau_full',title='Omega 1, utau iter='+str(n))
    plt.pause(1)
    plt.figure(10)
    plt.clf()
    ddfvm.plotdiscrete(m2,abs(u2-ue2),'utau_full',title='Omega 2, utau iter='+str(n))
    plt.pause(1)
    