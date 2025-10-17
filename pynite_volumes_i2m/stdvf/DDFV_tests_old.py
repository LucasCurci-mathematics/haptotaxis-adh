#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 14:46:06 2020

@author: fhubert
"""

from pynite_volumes_i2m.mesh import edgestruct as es
from DDFV_basics import *
import scipy.sparse as spsp
import scipy.sparse.linalg as spla
import numpy as np
import matplotlib.pyplot as plt
from Examples_template import *

plt.close('all')
ue_choice=4
source_choice=-1
q_choice=0
nu_choice=0

bndcd_choice=2

   
        
#M = es.load('../../mesh_files/pvm/rect2dom.Mesh.pvm')
#M = es.load('../../mesh_files/pvm/rect3_1.Mesh.pvm')
#M = es.load('../../mesh_files/pvm/dmesh1_1.Mesh.pvm')
M = es.load('../../mesh_files/pvm/mesh3_1.Mesh.pvm')
#transformationen DDFVMesh
#changement eventuel des centres

M=DDFV(M,'barycenter')

# visualisation du maillage

if M.nvol+M.nvert<500:
    plt.figure(1)
    plt.clf()
    M.plotmesh_primal_dual_diamond()
else:
    M.plotmesh_light()
# Construction des conditions aux limites
M_bnd=bndcd(M,bndcd_choice,ue_choice)    
# Numbering the unknowns
D_bnd=DDFVnumbering(M,M_bnd)  

indvert=np.where(D_bnd[1]>-1) 
Nunk=M.nvol+len(indvert[0]) 

#Assemblage de la matrice
U=DDFVlaplace(M, M_bnd,D_bnd,1.0)
row,col,val=U[0]
row_rhs,val_rhs=U[1]

row1, col1, val1=DDFVvolume_old(M,D_bnd,q,q_choice)

row=np.concatenate((row,row1))
col=np.concatenate((col,col1))
val=np.concatenate((val,val1))



A= spsp.csr_matrix((val, (row, col)),shape=(Nunk,Nunk))
                   

#Assemblage du second membre                  
b=np.zeros(Nunk)
b=DDFVsource_old(M,source,D_bnd,source_choice,nu_choice,q_choice,ue_choice)

for i in range(len(row_rhs)):
    b[int(row_rhs[i])]+=val_rhs[i]

#Resolution du systeme
u = spla.spsolve(A, b)
# extension de la solution a tous les vertex
uf=reconstructsol(M,u,M_bnd,D_bnd)
#Solution exacte
uexa=np.zeros(M.nvol+M.nvert)
uexa[:M.nvol]=ue(M.centres,ue_choice)
uexa[M.nvol:]=ue(M.vert,ue_choice)
#Visualisation

e=np.abs(uf-uexa)
print('Number of unknowns',M.nvol+M.nvert)
print('Error',np.linalg.norm(uf-uexa,np.inf))

plt.figure(2)
plt.clf()
plotdiscrete(M,e,'primal',title='primal')
plt.figure(3)
plt.clf()
plotdiscrete(M,e,'dual',title='dual')
plt.figure(4)
plt.clf()
plotdiscrete(M,e,'utau',title='utau')
