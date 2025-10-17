#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 14:46:06 2020

@author: fhubert
"""


from pynite_volumes_i2m.mesh import edgestruct as es
from pynite_volumes_i2m.stdvf import DDFV_basics as ddfv
from pynite_volumes_i2m.stdvf import DDFV_mesh as ddfvm
import scipy.sparse as spsp
import scipy.sparse.linalg as spla
import numpy as np
import matplotlib.pyplot as plt
import os


from ipywidgets import interact, interactive, fixed
from IPython.display import display
from matplotlib import animation

#from Examples_template import *
#import pynite_volumes_i2m.exact.lowd as ld
import pynite_volumes_i2m.exact.general as gen
import csv

plt.close('all')

DIR=os.getcwd()

typeDDFV='classic_bnd_barycenter'#'classic'

X = gen.linear([0.0, 1.0]).asCinf(2)
Y = gen.linear([0.0, 0.0, 1.0]).asCinf(2)
ue=0*X
Adiff=gen.CinfArray(np.array([[1.5+0.0*X,0.5+0*X],[0.5+0*X,1.5+0.0*X]]) )
#Adiff=gen.CinfArray(np.array([[1.0+0.0*X,0.*X],[0.*X,1.+0.0*X]]) )
def savemesh_to_bch(M,vol,filename):
    L=[['Vertices']]
    L.append([M.nvert])
    for i in range(M.nvert):
        L.append([M.vert[i,0],M.vert[i,1]])
    L.append(['cells'])
    for i in range(M.nvol):
        L.append([vol[i][:]])
    
    nomfile='../../mesh_files/Bch/'+filename+'.bch'
    np.savetxt(nomfile, L, delimiter=",", fmt='%s')
def savemesh_to_vf(M,vol,ntri,nquad):        
        L0=[['Maillage pour DD']]
        L0.append([])
        L0.append([])
        L0.append(['version'])
        L0.append([4])
        L0.append(['Nom du maillage'])
        L0.append([filename])
        L0.append(['Infos sur le maillage'])
        L0.append(['Nombre de triangle'])
        L0.append([ntri])
        L0.append(['Nombre de quadrangles'])
        L0.append([nquad])
        L0.append(['Nombre d aretes'])
        L0.append([len(M.Kin)+len(M.Kbnd)])
        L0.append(['Nombre d aretes du bord'])
        L0.append([len(M.Kbnd)])
        L0.append(['Nombre de sommets'])
        L0.append([M.nvert])
        L0.append(['Choix des centres'])
        L0.append(['F'])
        L0.append(['Sommets'])
        for i in range(nvert):
            L0.append([M.vert[i,0],M.vert[i,1]])
        L0.append(['Aretes'])
        for i in range(len(M.Kin)):
            L0.append([M.inner[0,i]+1,M.inner[1,i]+1,M.Kin[i]+1,M.Lin[i]+1,1,1,1,1,1,1,1,1])
        for i in range(len(Kbnd)):
            L0.append([M.bnd[0,i]+1,M.bnd[1,i]+1,M.Kbnd[i]+1,-1,1,1,1,1,1,1,1,1])    
        L0.append(['Triangles'])
        for i in range(M.nvol):
            if vol[i][0]==3:
                L0.append([vol[i][1]+1,vol[i][2]+1,vol[i][3]+1])
        L0.append(['Quadrangles'])
        for i in range(M.nvol) :
            if vol[i][0]==4:
                L0.append([vol[i][1]+1,vol[i][2]+1,vol[i][3]+1,vol[i][4]+1])
        L0.append(['Aretes du bord'])
        for i in range(len(M.Kbnd)):
            L0.append([M.bnd[0,i]+1,M.bnd[1,i]+1,-1,i+len(M.Kin)])
        nomfile='../../mesh_files/vf/'+filename+'vf'
        np.savetxt(nomfile, L0, delimiter=",", fmt='%s')
        
def cree_maillage(x,y,save,test,choix_conforme,typeDDFV):
    
    if test==3:
        vertref=np.array([[x,1.5,1.5,1.5,1,1,0,0,0,1],[y,0,0.5,1,1,0,0,0.3,1,0.5]]).T
        inner=np.array([[5,4,0,0,0,0,0,4,5],[7,7,5,4,1,2,3,9,9]])
        Kin=np.array([0,7,2,6,2,3,4,7,7]).T
        Lin=np.array([7,1,6,5,3,4,5,6,6]).T
        bnd=np.array([[5,6,7,8,4,1,1,2],[6,7,8,4,3,5,2,3]])
        Kbnd=np.array([0,0,1,1,5,2,3,4])
        
        vol=[[3,5,6,7],
             [3,4,8,7],
             [3,0,1,5],
             [3,0,1,2],
             [3,0,2,3],
             [3,0,3,4],
             [4,0,4,9,5],
             [4,5,9,4,7]]
        filename_left='test4mesh_left_x='+str(x)+'_y='+str(y)+'.'
        if choix_conforme=='nonconf':
            filename_right='test4mesh_rightsym_x='+str(x)+'_y='+str(y)+'.'
        elif choix_conforme=='conf':   
            filename_right='test4mesh_rightconf_x='+str(x)+'_y='+str(y)+'.'
        nvol=8
        nvert=10
        sommets_bord=[2]
        aretes_bord=[6,7]
        sommets_int=[9]
        aretes_int=[8,7]
       
        ntri=6
        nquad=2
    
        
    # Left mesh
    vert=np.copy(vertref)
    vert[:,0]=-1+vert[:,0]    
    centres=np.zeros((nvol,2))
    for i in range(nvol):
        for j in range(vol[i][0]):
            centres[i,:]+=vert[vol[i][j+1],:]
        centres[i,:]/= vol[i][0]  
    M=es.Mesh(centres,vert,inner,bnd,Kin,Lin,Kbnd) 
    plt.figure()
    M.plotmesh()
    if save:
        M.savemesh('../../mesh_files/pvm/'+filename_left,True)
        savemesh_to_bch(M,vol,filename_left)
        savemesh_to_vf(M,vol,ntri,nquad,filename_left)
    Mleft=ddfvm.DDFV(M,typeDDFV)    
     # Right mesh 
    vert=np.copy(vertref)
   # print(vert)
    if choix_conforme=='nonconf':
        vert[:,0]=1.5-vert[:,0]
    elif   choix_conforme=='conf' : 
        vert[1:,0]=1.5-vert[1:,0]
        vert[0,0]=-1+vert[0,0]
     #   print(vert)
      
    centres=np.zeros((nvol,2))
    for i in range(nvol):
        for j in range(vol[i][0]):
            centres[i,:]+=vert[vol[i][j+1],:]
        centres[i,:]/= vol[i][0]  
    M=es.Mesh(centres,vert,inner,bnd,Kin,Lin,Kbnd)    
    plt.figure(2)
    M.plotmesh()
    if save:
        M.savemesh('../../mesh_files/pvm/'+filename_right,True)
        savemesh_to_bch(M,vol,filename_right)
        savemesh_to_vf(M,vol,ntri,nquad,filename_right)
    Mright=ddfv.DDFV(M,typeDDFV) 
    return Mleft,Mright,aretes_bord,sommets_bord,aretes_int,sommets_int

def test_ddfv_monotony_bord(M,Adiff,aretes_bord,sommets_bord,vala,valv,aretes_int,sommets_int,typeDDFV):

    
    
    xmin=min(M.vert[:,0])
    xmax=max(M.vert[:,0])
    ymin=min(M.vert[:,1])
    ymax=max(M.vert[:,1])
   
    # Construction des conditions aux limites
    #---------Strong Dirichlet everywhere
    Ga=np.zeros(M.nbnd)
    Ga[aretes_bord]=vala
    Gv=np.zeros(M.nvert)
    Gv[sommets_bord]=valv
    
    M_bnd={'dirstr_full': ((np.arange(M.nbnd),Ga),(np.arange(M.nvert),Gv))} 
    
    
    # Numbering the unknowns
    phiC=np.arange(M.nvol)
    cnum=M.nvol
    phiV=np.arange(cnum,cnum+M.nvert)
    cnum+=M.nvert
    # phiV_bnd =-1 sommet interieur, phiV_bnd = 1 sommet exterieur
    phiV_bnd=np.ones(M.nvert)
    ind=np.where((M.vert[:,0]-xmin>0)*(xmax-M.vert[:,0]>0)*(M.vert[:,1]-ymin>0)*(ymax-M.vert[:,1]>0)) #liste des sommets interieur
   
    phiV_bnd[ind]=-1
    phiC_bnd=np.arange(cnum,cnum+M.nbnd)
    cnum+=M.nbnd
    
    
    D_bnd=phiC,phiV,phiC_bnd,phiV_bnd 
    
    
    Nunk=M.nvol+M.nvert+M.nbnd
    
    #Assemblage de la matrice
    U=ddfv.DDFVanisotropic_full_unknowns(M, M_bnd,D_bnd,Adiff)
    row,col,val=U[0]
    row_rhs,val_rhs=U[1]
    
#    print('row',row)
#    print('col',col)
#    print('val',val)
#    
    A= spsp.csr_matrix((val, (row, col)),shape=(Nunk,Nunk))
    
    Ainv=spla.inv(A)
    npinv=(Ainv<-1e-13).nnz
    monotony=npinv<=0
    
    b = spsp.csc_matrix((val_rhs, (row_rhs, np.zeros(row_rhs.shape, dtype='int'))),
                            shape=(Nunk, 1))
    # nombre de coef <0 qui allume le bord et qui contribue a la creation de la solution a l'interface
    indint=np.array(phiC[M.Kin[aretes_int]].tolist()+phiC[M.Lin[aretes_int]].tolist()+phiV[sommets_int].tolist())
    indext=np.array(phiC_bnd[aretes_bord].tolist()+phiV[sommets_bord].tolist())
    print(indint)
    print(indext)
    AAinv=Ainv[indint,:]
    AAAinv=AAinv[:,indext].todense()
    C=np.zeros((len(indext),len(indint)))
    for jj in range(len(aretes_int)):
        C[jj,jj]+=(M.m0Ks_i[aretes_int[jj]]+M.m1Ks_i[aretes_int[jj]])/M.mesD_i[aretes_int[jj]]
        C[jj,jj+len(aretes_int)]+=(M.m0Ls_i[aretes_int[jj]]+M.m1Ls_i[aretes_int[jj]])/M.mesD_i[aretes_int[jj]]
    for jj in range(len(aretes_int),len(aretes_int)+len(sommets_int)) :
        C[jj,jj+len(aretes_int)]+=1
    Aiter=C.dot(AAAinv)    
    npinvbord=len(np.where(Aiter<-1e-13))
    
    
    #Resolution du systeme
    u = spla.spsolve(A, b)
    uf=np.zeros(M.nvol+M.nvert)
    uf[:M.nvol]=u[phiC]
        
    uf[M.nvol:]=u[phiV]
    
    valaout=(u[phiC[M.Kin[aretes_int]]]*(M.m0Ks_i[aretes_int]+M.m1Ks_i[aretes_int])
            +u[phiC[M.Lin[aretes_int]]]*(M.m0Ls_i[aretes_int]+M.m1Ls_i[aretes_int]))/M.mesD_i[aretes_int]
      
    valvout=u[phiV[sommets_int]]
    
    Gaout=np.zeros(M.nbnd)
    Gaout[aretes_bord]=valaout
    Gvout=np.zeros(M.nvert)
    Gvout[sommets_bord]=valvout
    
    return Nunk,monotony,npinv,npinvbord,A,Ainv,C,Aiter,uf,b,valaout,valvout
#------------------------------------
x=1.1
y=0.4
vala=[0,0]
valv=[1] 
Mleft,Mright,aretes_bord,sommets_bord,aretes_int,sommets_int=cree_maillage(x,y,False,3,'nonconf',typeDDFV) 
for j in range(10):
    Nunk,monotony,npinv,npinvbord,A,Ainv,C,Aiterleft,uf,b,valaout,valvout=test_ddfv_monotony_bord(Mleft,Adiff,aretes_bord,sommets_bord,vala,valv,aretes_int,sommets_int,typeDDFV) 
    vala=valaout
    print('aretes',valaout)
    valv=valvout
    print('sommets',valvout)
    Nunk,monotony,npinv,npinvbord,A,Ainv,C,Aiter,uf,b,valaout,valvout=test_ddfv_monotony_bord(Mright,Adiff,aretes_bord,sommets_bord,vala,valv,aretes_int,sommets_int,typeDDFV) 
    vala=valaout
    print('aretes',valaout)
    valv=valvout
    print('sommets',valvout)
print('left',np.linalg.norm(Aiterleft,np.inf))     
print('right',np.linalg.norm(Aiter,np.inf))    
"""
Nunk,monotony,npinv,npinvbord,A,Ainv,AAAinv,uf,b,M,row,col,val=test_ddfv_monotony_bord(meshname,Adiff,aretes_bord,sommets_bord,0.,1.,interface,typeDDFV)  
print('monotony :',monotony)
print('nombre de coef negatifs dans Ainv :',npinv)
print('nombre de coef negatifs dans Ainv dans les colonnes associees a des inconnues du bord'+interface+' :',npinvbord) 
print('uf',uf)
plt.figure(1)
M.plotmesh_primal_dual_diamond()  
plt.figure(2)
ddfv.plotdiscrete(M,uf,'primal',title='primal')
plt.figure(3)
ddfv.plotdiscrete(M,uf,'dual',title='dual')
plt.figure(4)
ddfv.plotdiscrete(M,uf,'utau',title='utau')
"""
