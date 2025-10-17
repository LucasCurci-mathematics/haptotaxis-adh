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

typeDDFV='classic'

X = gen.linear([0.0, 1.0]).asCinf(2)
Y = gen.linear([0.0, 0.0, 1.0]).asCinf(2)
ue=0*X
Adiff=gen.CinfArray(np.array([[1.5+0.0*X,0.5*X],[0.5*X,1.5+0.0*X]]) )

# construction du maillage
x=1.3
y=0.2
test=9
save=True

def cree_maillage(x,y,save,test):
    if test==1:
        vert=np.array([[x,0,1,0,0,1,1.5,1.5],[y,0,0,0.3,1,1,0,1]]).T
        inner=np.array([[2,3,2,5,6,7,2],[3,5,0,0,0,0,5]])
        Kin=np.array([0,1,3,3,4,5,1]).T
        Lin=np.array([1,2,4,6,5,6,3]).T
        bnd=np.array([[1,1,3,4,6,7,6],[2,3,4,5,7,5,2]])
        Kbnd=np.array([0,0,2,2,5,6,4])
        vol=[[3,1,2,3],
             [3,2,3,5],
             [3,3,4,5],
             [3,2,5,0],
             [3,2,6,0],
             [3,6,7,0],
             [3,5,0,7]]
       
        xmin=min(vert[:,0])
        xmax=max(vert[:,0])
        ymin=min(vert[:,1])
        ymax=max(vert[:,1])
        filename='testmesh_tri_x='+str(x)+'_y='+str(y)+'.'
        nvol=7
        nvert=8
        sommets_bord=[]
        aretes_bord=[4]
        interface='x=1.5'
    if test==2:
        vert=np.array([[x,0,1,0,0,1,1.5,1.5],[y,0,0,0.3,1,1,0,1]]).T
        vert[:,0]=1.5-vert[:,0]
        inner=np.array([[2,3,2,5,6,7,2],[3,5,0,0,0,0,5]])
        Kin=np.array([0,1,3,3,4,5,1]).T
        Lin=np.array([1,2,4,6,5,6,3]).T
        bnd=np.array([[1,1,3,4,6,7,6],[2,3,4,5,7,5,2]])
        Kbnd=np.array([0,0,2,2,5,6,4])
        #vol=np.array([[1,2,3,2,2,6,5],[2,3,4,5,6,7,0],[3,5,5,0,0,0,7]])
        vol=[[3,1,2,3],
             [3,2,3,5],
             [3,3,4,5],
             [3,2,5,0],
             [3,2,6,0],
             [3,6,7,0],
             [3,5,0,7]]
        xmin=min(vert[:,0])
        xmax=max(vert[:,0])
        ymin=min(vert[:,1])
        ymax=max(vert[:,1])
        filename='testmesh_trisym_x='+str(x)+'_y='+str(y)+'.'
        nvol=7  
        nvert=8
        sommets_bord=[]
        aretes_bord=[4]
        interface='x=0'
    if test==3:
        vert=np.array([[x,0,1,0,0,1,1.5,1.5],[y,0,0,0.3,1,1,0,1]]).T
        vert[1:,0]=1.5-vert[1:,0]
        vert[0,0]=x-1
        inner=np.array([[2,3,2,5,6,7,2],[3,5,0,0,0,0,5]])
        Kin=np.array([0,1,3,3,4,5,1]).T
        Lin=np.array([1,2,4,6,5,6,3]).T
        bnd=np.array([[1,1,3,4,6,7,6],[2,3,4,5,7,5,2]])
        Kbnd=np.array([0,0,2,2,5,6,4])
        vol=[[3,1,2,3],
             [3,2,3,5],
             [3,3,4,5],
             [3,2,5,0],
             [3,2,6,0],
             [3,6,7,0],
             [3,5,0,7]]
        xmin=min(vert[:,0])
        xmax=max(vert[:,0])
        ymin=min(vert[:,1])
        ymax=max(vert[:,1])
        filename='testmesh_triconf_x='+str(x)+'_y='+str(y)+'.'
        nvol=7 
        nvert=8
        sommets_bord=[]
        aretes_bord=[4]
        interface='x=0'
    
    if test==4:
        vert=np.array([[x,0,0.5,0,0,0.5,1.5,1.5],[y,0,0,0.3,1,1,0,1]]).T
        inner=np.array([[2,3,2,5,6,7,2],[3,5,0,0,0,0,5]])
        Kin=np.array([0,1,3,3,4,5,1]).T
        Lin=np.array([1,2,4,6,5,6,3]).T
        bnd=np.array([[1,1,3,4,6,7,6],[2,3,4,5,7,5,2]])
        Kbnd=np.array([0,0,2,2,5,6,4])
        vol=[[3,1,2,3],
             [3,2,3,5],
             [3,3,4,5],
             [3,2,5,0],
             [3,2,6,0],
             [3,6,7,0],
             [3,5,0,7]]
        xmin=min(vert[:,0])
        xmax=max(vert[:,0])
        ymin=min(vert[:,1])
        ymax=max(vert[:,1])
        filename='tes2mesh_tri_left_x='+str(x)+'_y='+str(y)+'.'
        nvol=7 
        nvert=8 
        sommets_bord=[3]
        aretes_bord=[1,2]
        interface='x=0'
    if test==5:
        vert=np.array([[x,0,0.5,0,0,0.5,1.5,1.5],[y,0,0,0.3,1,1,0,1]]).T
        vert[:,0]=0.5-vert[:,0]
        inner=np.array([[2,3,2,5,6,7,2],[3,5,0,0,0,0,5]])
        Kin=np.array([0,1,3,3,4,5,1]).T
        Lin=np.array([1,2,4,6,5,6,3]).T
        bnd=np.array([[1,1,3,4,6,7,6],[2,3,4,5,7,5,2]])
        Kbnd=np.array([0,0,2,2,5,6,4])
        vol=[[3,1,2,3],
             [3,2,3,5],
             [3,3,4,5],
             [3,2,5,0],
             [3,2,6,0],
             [3,6,7,0],
             [3,5,0,7]]
        xmin=min(vert[:,0])
        xmax=max(vert[:,0])
        ymin=min(vert[:,1])
        ymax=max(vert[:,1])
        filename='test2mesh_trisym_right_x='+str(x)+'_y='+str(y)+'.'
        nvol=7 
        nvert=8 
        sommets_bord=[3]
        aretes_bord=[1,2]
        interface='x=0.5' 
    if test==6:
        vert=np.array([[x,1.5,1.5,1.5,1,1,0,0,0,1],[y,0,0.5,1,1,0,0,0.3,1,0.5]]).T
        vert[:,0]=-1+vert[:,0]
        inner=np.array([[5,4,0,0,0,0,0,4,5],[7,7,5,4,1,2,3,9,9]])
        Kin=np.array([0,1,3,7,3,4,5,1,1]).T
        Lin=np.array([1,2,7,6,4,5,6,7,7]).T
        bnd=np.array([[5,6,7,8,4,1,1,2],[6,7,8,4,3,5,2,3]])
        Kbnd=np.array([0,0,2,2,6,3,4,5])
        
        vol=[[3,5,6,7],
             [4,5,9,4,7],
             [3,4,8,7],
             [3,0,1,5],
             [3,0,1,2],
             [3,0,2,3],
             [3,0,3,4],
             [4,0,4,9,5]]
        print(np.shape(vol),np.shape(vert),np.shape(inner),np.shape(Kin),np.shape(Lin),np.shape(bnd),np.shape(Kbnd))
        xmin=min(vert[:,0])
        xmax=max(vert[:,0])
        ymin=min(vert[:,1])
        ymax=max(vert[:,1])
        filename='test3mesh_left_x='+str(x)+'_y='+str(y)+'.'
        nvol=8
        nvert=10
        sommets_bord=[2]
        aretes_bord=[6,7]
        interface='x=0.5'
        ntri=6
        nquad=2
        
    if test==7:
        vert=np.array([[x,1.5,1.5,1.5,1,1,0,0,0,1],[y,0,0.5,1,1,0,0,0.3,1,0.5]]).T
        vert[:,0]=1.5-vert[:,0]
        inner=np.array([[5,4,0,0,0,0,0,4,5],[7,7,5,4,1,2,3,9,9]])
        Kin=np.array([0,1,3,7,3,4,5,1,1]).T
        Lin=np.array([1,2,7,6,4,5,6,7,7]).T
        bnd=np.array([[5,6,7,8,4,1,1,2],[6,7,8,4,3,5,2,3]])
        Kbnd=np.array([0,0,2,2,6,3,4,5])
        vol=[[3,5,6,7],
             [4,5,9,4,7],
             [3,4,8,7],
             [3,0,1,5],
             [3,0,1,2],
             [3,0,2,3],
             [3,0,3,4],
             [4,0,4,9,5]]
        print(np.shape(vol),np.shape(vert),np.shape(inner),np.shape(Kin),np.shape(Lin),np.shape(bnd),np.shape(Kbnd))
        xmin=min(vert[:,0])
        xmax=max(vert[:,0])
        ymin=min(vert[:,1])
        ymax=max(vert[:,1])
        filename='test3mesh_rightsym_x='+str(x)+'_y='+str(y)+'.'
        nvol=8
        nvert=10
        sommets_bord=[2]
        aretes_bord=[6,7]
        interface='x=0.5' 
        ntri=6
        nquad=2
        
    if test==8:
        vert=np.array([[x,1.5,1.5,1.5,1,1,0,0,0,1],[y,0,0.5,1,1,0,0,0.3,1,0.5]]).T
        vert[1:,0]=1.5-vert[1:,0]
        vert[0,0]=-1+vert[0,0]
        inner=np.array([[5,4,0,0,0,0,0,4,5],[7,7,5,4,1,2,3,9,9]])
        Kin=np.array([0,1,3,7,3,4,5,1,1]).T
        Lin=np.array([1,2,7,6,4,5,6,7,7]).T
        bnd=np.array([[5,6,7,8,4,1,1,2],[6,7,8,4,3,5,2,3]])
        Kbnd=np.array([0,0,2,2,6,3,4,5])
        vol=[[3,5,6,7],
             [4,5,9,4,7],
             [3,4,8,7],
             [3,0,1,5],
             [3,0,1,2],
             [3,0,2,3],
             [3,0,3,4],
             [4,0,4,9,5]]
        print(np.shape(vol),np.shape(vert),np.shape(inner),np.shape(Kin),np.shape(Lin),np.shape(bnd),np.shape(Kbnd))
        xmin=min(vert[:,0])
        xmax=max(vert[:,0])
        ymin=min(vert[:,1])
        ymax=max(vert[:,1])
        filename='test3mesh_rightconf_x='+str(x)+'_y='+str(y)+'.'
        nvol=8
        nvert=10
        sommets_bord=[2]
        aretes_bord=[6,7]
        interface='x=0.5'
        ntri=6
        nquad=2
    if test==9:
        vert=np.array([[x,1.5,1.5,1.5,1,1,0,0,0,1],[y,0,0.5,1,1,0,0,0.3,1,0.5]]).T
        vert[:,0]=-1+vert[:,0]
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
        print(np.shape(vol),np.shape(vert),np.shape(inner),np.shape(Kin),np.shape(Lin),np.shape(bnd),np.shape(Kbnd))
        xmin=min(vert[:,0])
        xmax=max(vert[:,0])
        ymin=min(vert[:,1])
        ymax=max(vert[:,1])
        filename='test4mesh_left_x='+str(x)+'_y='+str(y)+'.'
        nvol=8
        nvert=10
        sommets_bord=[2]
        aretes_bord=[6,7]
        interface='x=0.5'
        ntri=6
        nquad=2
    if test==10:
        vert=np.array([[x,1.5,1.5,1.5,1,1,0,0,0,1],[y,0,0.5,1,1,0,0,0.3,1,0.5]]).T
        vert[:,0]=1.5-vert[:,0]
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
        print(np.shape(vol),np.shape(vert),np.shape(inner),np.shape(Kin),np.shape(Lin),np.shape(bnd),np.shape(Kbnd))
        xmin=min(vert[:,0])
        xmax=max(vert[:,0])
        ymin=min(vert[:,1])
        ymax=max(vert[:,1])
        filename='test4mesh_rightsym_x='+str(x)+'_y='+str(y)+'.'
        nvol=8
        nvert=10
        sommets_bord=[2]
        aretes_bord=[6,7]
        interface='x=0.5' 
        ntri=6
        nquad=2
        
    if test==11:
        vert=np.array([[x,1.5,1.5,1.5,1,1,0,0,0,1],[y,0,0.5,1,1,0,0,0.3,1,0.5]]).T
        vert[1:,0]=1.5-vert[1:,0]
        vert[0,0]=-1+vert[0,0]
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
        print(np.shape(vol),np.shape(vert),np.shape(inner),np.shape(Kin),np.shape(Lin),np.shape(bnd),np.shape(Kbnd))
        xmin=min(vert[:,0])
        xmax=max(vert[:,0])
        ymin=min(vert[:,1])
        ymax=max(vert[:,1])
        filename='test4mesh_rightconf_x='+str(x)+'_y='+str(y)+'.'
        nvol=8
        nvert=10
        sommets_bord=[2]
        aretes_bord=[6,7]
        interface='x=0.5'
        ntri=6
        nquad=2
        
    centres=np.zeros((nvol,2))
    for i in range(nvol):
        for j in range(vol[i][0]):
            centres[i,:]+=vert[vol[i][j+1],:]
        centres[i,:]/= vol[i][0]  
    M=es.Mesh(centres,vert,inner,bnd,Kin,Lin,Kbnd)    
    if save:
        M.savemesh('../../mesh_files/pvm/'+filename,True)
    M=ddfvm.DDFV(M,typeDDFV)
    if save:
        L=[['Vertices']]
        L.append([nvert])
        for i in range(nvert):
            L.append([vert[i,0],vert[i,1]])
        L.append(['cells'])
        for i in range(nvol):
            L.append([vol[i][:]])
        
        nomfile='../../mesh_files/Bch/'+filename+'.bch'
        np.savetxt(nomfile, L, delimiter=",", fmt='%s')
        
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
        L0.append([len(Kin)+len(Kbnd)])
        L0.append(['Nombre d aretes du bord'])
        L0.append([len(Kbnd)])
        L0.append(['Nombre de sommets'])
        L0.append([nvert])
        L0.append(['Choix des centres'])
        L0.append(['F'])
        L0.append(['Sommets'])
        for i in range(nvert):
            L0.append([vert[i,0],vert[i,1]])
        L0.append(['Aretes'])
        for i in range(len(Kin)):
            L0.append([inner[0,i]+1,inner[1,i]+1,Kin[i]+1,Lin[i]+1,1,1,1,1,1,1,1,1])
        for i in range(len(Kbnd)):
            L0.append([bnd[0,i]+1,bnd[1,i]+1,Kbnd[i]+1,-1,1,1,1,1,1,1,1,1])    
        L0.append(['Triangles'])
        for i in range(nvol):
            if vol[i][0]==3:
                L0.append([vol[i][1]+1,vol[i][2]+1,vol[i][3]+1])
        L0.append(['Quadrangles'])
        for i in range(nvol) :
            if vol[i][0]==4:
                L0.append([vol[i][1]+1,vol[i][2]+1,vol[i][3]+1,vol[i][4]+1])
        L0.append(['Aretes du bord'])
        for i in range(len(Kbnd)):
            L0.append([bnd[0,i]+1,bnd[1,i]+1,-1,i+len(Kin)])
        nomfile='../../mesh_files/vf/'+filename+'vf'
        np.savetxt(nomfile, L0, delimiter=",", fmt='%s')
        
               

    return M,xmin,xmax,ymin,ymax,filename,aretes_bord,sommets_bord,interface


def test_ddfv_monotony_bord_rand(M,Adiff,xmin,xmax,ymin,ymax,aretes_bord,sommets_bord,interface):

    
    
   
    # Construction des conditions aux limites
    #---------Strong Dirichlet everywhere
    
    M_bnd={'dirstr_full': ((np.arange(M.nbnd),np.random.random(M.nbnd)),(np.arange(M.nvert),np.random.random(M.nvert)))} 
    
    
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
    
    A= spsp.csr_matrix((val, (row, col)),shape=(Nunk,Nunk))
    
    Ainv=spla.inv(A)
    npinv=(Ainv<-1e-13).nnz
    monotony=npinv<=0
    
    b = spsp.csc_matrix((val_rhs, (row_rhs, np.zeros(row_rhs.shape, dtype='int'))),
                            shape=(Nunk, 1))
    # nombre de coef <0 qui allume le bord
    indint=np.array(phiC.tolist()+phiV[ind].tolist())
    indext=np.array(phiC_bnd[aretes_bord].tolist()+phiV[sommets_bord].tolist())
    print(indext)
    AAinv=Ainv[indint,:]
    AAAinv=AAinv[:,indext]
    npinvbord=(AAAinv<-1e-13).nnz
    
    
    #Resolution du systeme
    u = spla.spsolve(A, b)
    uf=np.zeros(M.nvol+M.nvert)
    uf[:M.nvol]=u[phiC]
        
    uf[M.nvol:]=u[phiV]
    
    
    return Nunk,monotony,npinv,npinvbord,A,Ainv,uf,b
#------------------------------------
    
#-------------------------------------
def test_monotony(x,y,test=1):
    M,xmin,xmax,ymin,ymax,filename,aretes_bord,sommets_bord,interface=cree_maillage(x,y,True,test)
    Nunk,monotony,npinv,npinvbord,A,Ainv,uf,b=test_ddfv_monotony_bord_rand(M,Adiff,xmin,xmax,ymin,ymax,aretes_bord,sommets_bord,interface)  
    print('monotony :',monotony)
    print('nombre de coef negatifs dans Ainv :',npinv)
    print('nombre de coef negatifs dans Ainv dans les colonnes associees a des inconnues du bord'+interface+' :',npinvbord) 
    M.plotmesh_primal_dual_diamond()
    nomfig=DIR+'/../../../../Dropbox/Martin/PaperConfFVCA2020/'+filename+'png'
   
    plt.savefig(nomfig)
    return Ainv,M 
  
Ainv,M=test_monotony(x,y,test)    

#w=interactive(test_monotony,
#              x=(1.01,1.49,0.01),
#              y=(0.01,0.99,0.01),
#              test=[1])
#display(w)