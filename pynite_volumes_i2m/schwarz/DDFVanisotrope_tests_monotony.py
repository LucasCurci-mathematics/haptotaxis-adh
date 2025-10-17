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
#from Examples_template import *
#import pynite_volumes_i2m.exact.lowd as ld
import pynite_volumes_i2m.exact.general as gen
import csv

plt.close('all')

DIR=os.getcwd()

ccastest=range(1,9)
#ccastest=[17]
savetest=True
typeDDFV='classic'
choix_source=False


X = gen.linear([0.0, 1.0]).asCinf(2)
Y = gen.linear([0.0, 0.0, 1.0]).asCinf(2)
choix_bndcnd=2
nomfichier='rand'

#domain [0,1]*[0,1]
liste_maillage1=['mesh1','mesh3','mesh4_1','mesh4_2','maillageCarreunite_TrianglesNeuNew','maillageCarreunite_quadNeuNew']
indmin_maillage1=[1,1,1,1,1,1]
indmax_maillage1=[4,4,2,2,1,1]
n1=len(liste_maillage1)
if nomfichier=='bis':
    ue1=4*X*(1.0-X)+4*Y*(1.0-Y)
    nomue1= 'ue=4x(1-x)+4y(1-y)'
if nomfichier=='rand':
    ue1=0*X
    nomue1= 'ue=random'
#domain [0,2]*[0,1]
liste_maillage2=['dmesh1']
indmin_maillage2=[1]
indmax_maillage2=[3]
n2=len(liste_maillage2)
if nomfichier=='bis':
    ue2=X*(2-X)+4*Y*(1-Y)
    nomue2= 'ue=x(2-x)+4*y(1-y)'
if nomfichier=='rand':
    ue2=0*X
    nomue2= 'ue=random'    

#domain [0,0.5]*[0,1]
liste_maillage3=['maillagerecouvrement_triNeuNew_1','maillagerecouvrement_quadNeuNew_1','maillagerecouvrement_bench1_quadNeuNew','maillagerecouvrement_bench1_triNeuNew']
indmin_maillage3=[0,0,2,2]
indmax_maillage3=[0,0,3,3]
n3=len(liste_maillage3)
if nomfichier=='bis':
    ue3=16*(X)*(0.5-X)+4*Y*(1.0-Y)
    nomue3= 'ue=16*x(0.5-x)+4*y(1-y)'
if nomfichier=='rand':
    ue3=0*X
    nomue3= 'ue=random'    

#domain [0,1.5]*[0,1]l
liste_maillage4=['mesh4_1_recouv_quad_1','bench1_recouv_quad','bench1_recouv_tri','quad_recouv_bench1','tri_recouv_bench1']
indmin_maillage4=[0,2,2,2,2]
indmax_maillage4=[0,3,3,3,3]
n4=len(liste_maillage4)
if nomfichier=='bis':
    ue4=16/9*(X)*(1.5-X)+4*Y*(1.0-Y)
    nomue4= 'ue=16/9*x(1.5-x)+4y(1-y)'
if nomfichier=='rand':
    ue4=0*X
    nomue4= 'ue=random'
    
lliste_maillage=[liste_maillage1,liste_maillage2,liste_maillage3,liste_maillage4]
iindmin_maillage=[indmin_maillage1,indmin_maillage2,indmin_maillage3,indmin_maillage4]
iindmax_maillage=[indmax_maillage1,indmax_maillage2,indmax_maillage3,indmax_maillage4]
uue=[ue1,ue2,ue3,ue4]
nnomue=[nomue1,nomue2,nomue3,nomue4]

plt.figure(1)


def bndcnd_from_exact(E, ue, bndtype, where_vert=None,where_edge=None,ninterface=None,list_interface=None,dir_interface=None,):
    if where_edge is None:
        where_edge = np.arange(E.nbnd)
    if where_vert is None:
        where_vert = E.bndvert
    if bndtype in {'dirwk'}:
        return ((where_edge, ue(E.xs_b)),)
    if bndtype in {'dirstr'}:
        return ((where_edge,ue(E.xs_b)),(where_vert,ue(E.vert)))
    if bndtype in {'neu'}:
        return ((where_edge,  geo.multscalar(geo.multmatvect(Adiff(E.xs_b),gen.gradient(ue)(E.xs_b)),E.NKs_b)),)
    if bndtype in {'robin'}:
        Ge=geo.multscalar(E.NKs_b,geo.multmatvect(Adiff(E.xs_b),gen.gradient(ue)(E.xs_b)))+p_v*E.mes_b*ue(E.xs_b)
        return ((where_edge,Ge),(where_vert,ue(E.vert),gen.gradient(ue)(E.vert)),(p_v,))
    if bndtype in {'Ventcell'}:
        laptan_ue=ue.Du(np.array(dir_interface[0], dtype='int'))
        Ge=geo.multscalar(E.NKs_b,geo.multmatvect(Adiff(E.xs_b),gen.gradient(ue)(E.xs_b)))+p_v*E.mes_b*ue(E.xs_b)-q_v*E.mes_b*laptan_ue(E.xs_b)
        Gs=0.0*ue(E.vert)
        for i in range(E.nbnd):
            Gs[E.bnd[0,i]]+=0.5*geo.multscalar(E.NKs_b[i],geo.multmatvect(Adiff(E.xs_b[i]),gen.gradient(ue)(E.vert[E.bnd[0,i]])))+0.5*p_v*E.mes_b[i]*ue(E.vert[E.bnd[0,i]])-0.5*q_v*E.mes_b[i]*laptan_ue(E.vert[E.bnd[0,i]])
            Gs[E.bnd[1,i]]+=0.5*geo.multscalar(E.NKs_b[i],geo.multmatvect(Adiff(E.xs_b[i]),gen.gradient(ue)(E.vert[E.bnd[1,i]])))+0.5*p_v*E.mes_b[i]*ue(E.vert[E.bnd[1,i]])-0.5*q_v*E.mes_b[i]*laptan_ue(E.vert[E.bnd[1,i]])
        if ninterface is None:
            return ((where_edge,Ge),(where_vert,Gs),(p_v,q_v,0))
        if ninterface>0:
            return ((where_edge,Ge),(where_vert,Gs),(p_v,q_v,ninterface),list_interface)
            
    else:
        return NotImplementedError('No code predifined for boundary condition'
                                   + bndtype)

def test_monotony_DDFV(nom_maillage,castest,ue):    
    
    ic=1
    if castest==ic: 
        eta=0.0+0.0*X 
        # Anisotropie
        Adiff=gen.CinfArray(np.array([[1.5+0.0*X,0.5*X],[0.5*X,1.5+0.0*X]]) )
        nomtest='Mild anisotropie eta=0'
    ic+=1                   
    if castest==ic:
        eta=0.0+0.0*X 
        # Anisotropie
        delta=1e0
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0.*X],[0.*X,delta+0.0*X]]) )
        nomtest='Strong diagonal anisotropie eta=1 Ayy='+str(delta)    
    ic+=1               
    if castest==ic:
        eta=0.0+0.0*X 
        # Anisotropie
        delta=1e1
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0.*X],[0.*X,delta+0.0*X]]) )
        nomtest='Strong diagonal anisotropie eta=0 Ayy='+str(delta)    
    ic+=1            
    if castest==ic:
        eta=0.0+0.0*X 
        ue=16*X*(1.0-X)*Y*(1.0-Y)
        # Anisotropie
        delta=1e2
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0.*X],[0.*X,delta+0.0*X]]) )
        nomtest='Strong diagonal anisotropie eta=1 Ayy='+str(delta)  
    ic+=1
    if castest==ic: 
        eta=1.0+0.0*X 
        # Anisotropie
        Adiff=gen.CinfArray(np.array([[1.5+0.0*X,0.5*X],[0.5*X,1.5+0.0*X]]) )
        nomtest='Mild anisotropie eta=0'
    ic+=1                   
    if castest==ic:
        eta=1.0+0.0*X 
        # Anisotropie
        delta=1e0
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0.*X],[0.*X,delta+0.0*X]]) )
        nomtest='Strong diagonal anisotropie eta=1 Ayy='+str(delta)    
    ic+=1              
    if castest==ic:
        eta=1.0+0.0*X 
        # Anisotropie
        delta=1e1
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0.*X],[0.*X,delta+0.0*X]]) )
        nomtest='Strong diagonal anisotropie eta=0 Ayy='+str(delta)    
    ic+=1            
    if castest==ic:
        eta=1.0+0.0*X 
        # Anisotropie
        delta=1e2
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0.*X],[0.*X,delta+0.0*X]]) )
        nomtest='Strong diagonal anisotropie eta=1 Ayy='+str(delta)         
    
    M = es.load('../../mesh_files/pvm/'+nom_maillage+'.Mesh.pvm')
   

    M=ddfvm.DDFV(M,typeDDFV)
    # Construction des conditions aux limites

    #---------Strong Dirichlet everywhere
    if choix_bndcnd==2:
        M_bnd={'dirstr': bndcnd_from_exact(M, ue, 'dirstr')} 
        if nomfichier=='rand':
            nc=len(M_bnd['dirstr'][0][1])
            for mm in range(nc):
                M_bnd['dirstr'][0][1][mm]+=np.random.random(nc)[mm]
              
            ns=len(M_bnd['dirstr'][1][1])
            for mm in range(ns): 
                M_bnd['dirstr'][1][1][mm]+=np.random.random(ns)[mm]
     # Numbering the unknowns
    D_bnd=ddfvm.DDFVnumbering(M,M_bnd)
    # visualisation du maillage
    if M.nvol<1000:
        plt.clf()
        M.plotmesh_light()
        plt.savefig(DIR+'/../../../../Dropbox/Martin/PaperConfFVCA2020/'+nom_maillage+'.png')
    

    indvert=np.where(D_bnd[1]>-1) 
    indcen_bnd=np.where(D_bnd[2]>-1)
    indvert_bnd=np.where(D_bnd[3]>-1)
    Nunk=M.nvol+len(indvert[0])+ len(indcen_bnd[0])+ len(indvert_bnd[0])
    
    #Assemblage de la matrice
    U=ddfv.DDFVanisotropic(M, M_bnd,D_bnd,Adiff)
    row,col,val=U[0]
    row_rhs,val_rhs=U[1]
    
    #row1, col1, val1=DDFVvolume(M,D_bnd,q,q_choice)
    row1, col1, val1=ddfv.DDFVvolume(M,D_bnd,eta)
    
    row=np.concatenate((row,row1))
    col=np.concatenate((col,col1))
    val=np.concatenate((val,val1))
    
    
    
    A= spsp.csr_matrix((val, (row, col)),shape=(Nunk,Nunk))
                       
    Ainv= spla.inv(A)
    npinv=(Ainv<0).nnz
    Tinv=npinv<=0
   
    return M.nvol,Tinv,npinv,Nunk,nomtest
   
def test_uminumax_DDFV(nom_maillage,castest,ue,choix_source):  
    
    ic=1
    if castest==ic: 
        eta=0.0+0.0*X 
        # Anisotropie
        Adiff=gen.CinfArray(np.array([[1.5+0.0*X,0.5*X],[0.5*X,1.5+0.0*X]]) )
        nomtest='Mild anisotropie eta=0'
    ic+=1                   
    if castest==ic:
        eta=0.0+0.0*X 
        # Anisotropie
        delta=1e0
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0.*X],[0.*X,delta+0.0*X]]) )
        nomtest='Strong diagonal anisotropie eta=1 Ayy='+str(delta)    
    ic+=1               
    if castest==ic:
        eta=0.0+0.0*X 
        # Anisotropie
        delta=1e1
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0.*X],[0.*X,delta+0.0*X]]) )
        nomtest='Strong diagonal anisotropie eta=0 Ayy='+str(delta)    
    ic+=1            
    if castest==ic:
        eta=0.0+0.0*X 
        # Anisotropie
        delta=1e2
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0.*X],[0.*X,delta+0.0*X]]) )
        nomtest='Strong diagonal anisotropie eta=1 Ayy='+str(delta)  
    ic+=1
    if castest==ic: 
        eta=1.0+0.0*X 
        # Anisotropie
        Adiff=gen.CinfArray(np.array([[1.5+0.0*X,0.5*X],[0.5*X,1.5+0.0*X]]) )
        nomtest='Mild anisotropie eta=0'
    ic+=1                   
    if castest==ic:
        eta=1.0+0.0*X 
        # Anisotropie
        delta=1e0
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0.*X],[0.*X,delta+0.0*X]]) )
        nomtest='Strong diagonal anisotropie eta=1 Ayy='+str(delta)    
    ic+=1              
    if castest==ic:
        eta=1.0+0.0*X 
        # Anisotropie
        delta=1e1
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0.*X],[0.*X,delta+0.0*X]]) )
        nomtest='Strong diagonal anisotropie eta=0 Ayy='+str(delta)    
    ic+=1            
    if castest==ic:
        eta=1.0+0.0*X 
        # Anisotropie
        delta=1e2
        Adiff=gen.CinfArray(np.array([[1+0.0*X,0.*X],[0.*X,delta+0.0*X]]) )
        nomtest='Strong diagonal anisotropie eta=1 Ayy='+str(delta)         
    
       
        
        
    if choix_source:
        source= -gen.div(Adiff.dot(gen.gradient(ue)))+eta*ue
    else :
        source=0*ue
        
    M = es.load('../../mesh_files/pvm/'+nom_maillage+'.Mesh.pvm')
    print('test :',castest,', maillage :',nom_maillage )
    #   transformationen DDFVMesh
    #changement eventuel des centres

    M=ddfvm.DDFV(M,typeDDFV)
    # Construction des conditions aux limites
    #---------Strong Dirichlet everywhere
    if choix_bndcnd==2:
        M_bnd={'dirstr': bndcnd_from_exact(M, ue, 'dirstr')} 
        if nomfichier=='rand':
            nc=len(M_bnd['dirstr'][0][1])
            for mm in range(nc):
                M_bnd['dirstr'][0][1][mm]+=np.random.random(nc)[mm]
              
            ns=len(M_bnd['dirstr'][1][1])
            for mm in range(ns): 
                M_bnd['dirstr'][1][1][mm]+=np.random.random(ns)[mm]
    # Numbering the unknowns
    D_bnd=ddfvm.DDFVnumbering(M,M_bnd)  

    indvert=np.where(D_bnd[1]>-1) 
    indcen_bnd=np.where(D_bnd[2]>-1)
    indvert_bnd=np.where(D_bnd[3]>-1)
    Nunk=M.nvol+len(indvert[0])+ len(indcen_bnd[0])+ len(indvert_bnd[0])
    
    #Assemblage de la matrice
    U=ddfv.DDFVanisotropic(M, M_bnd,D_bnd,Adiff)
    row,col,val=U[0]
    row_rhs,val_rhs=U[1]
    
    #row1, col1, val1=DDFVvolume(M,D_bnd,q,q_choice)
    row1, col1, val1=ddfv.DDFVvolume(M,D_bnd,eta)
    
    row=np.concatenate((row,row1))
    col=np.concatenate((col,col1))
    val=np.concatenate((val,val1))
    
    
    
    A= spsp.csr_matrix((val, (row, col)),shape=(Nunk,Nunk))
                       
    
    #Assemblage du second membre                  
    rrhs,drhs=ddfv.DDFVsource(M,source,D_bnd)
    rrhs=np.concatenate((rrhs,row_rhs))
    drhs=np.concatenate((drhs,val_rhs))
    
    b = spsp.csc_matrix((drhs, (rrhs, np.zeros(rrhs.shape, dtype='int'))),
                        shape=(Nunk, 1))
    #Resolution du systeme
    u = spla.spsolve(A, b)
    # extension de la solution a tous les vertex
    uf=ddfvm.reconstructsol(M,u,M_bnd,D_bnd)
    #Solution exacte
    uexa=np.zeros(M.nvol+M.nvert+M.nbnd)
    #uexa[:M.nvol]=ue(M.centres,ue_choice)
    #uexa[M.nvol:]=ue(M.vert,ue_choice)
    uexa[:M.nvol]=ue(M.centres)
    uexa[M.nvol:M.nvol+M.nvert]=ue(M.vert)
    uexa[M.nvol+M.nvert:]=ue(M.xs_b)
    #Visualisation
    
    e=np.abs(uf-uexa)
    print('Number of unknowns',Nunk)
    print('Error',np.linalg.norm(e,np.inf))
    plt.clf()

    ddfvm.plotdiscrete(M,uf,'utau',title='utau')

    plt.pause(1)
    
    return min(u[:M.nvol]),max(u[:M.nvol]),min(u[M.nvol:]),max(u[M.nvol:]),np.linalg.norm(e,np.inf),nomtest,min(M_bnd['dirstr'][0][1]),max(M_bnd['dirstr'][0][1]),min(M_bnd['dirstr'][1][1]),max(M_bnd['dirstr'][1][1])


L=[['Test','maillage','taille matrice','Ainv positivity','Ainv#negatif','%<0','source','nomue','ubmin primal','umin primal','ubmax primal','umax primal','ubmin dual','umin dual','ubmax dual','umax dual','erreur']]

for j in range(4):
    liste_maillage=lliste_maillage[j]
    indmin_maillage= iindmin_maillage[j]
    indmax_maillage= iindmax_maillage[j]
    ue=uue[j]
    nomue=nnomue[j]
    for castest in ccastest:
        i=0
        for mail in liste_maillage:
            
            if indmin_maillage[i]==0:
                nom_maillage=mail
                nvol,Tinv,ninv,Nunk,nomtest=test_monotony_DDFV(nom_maillage,castest,ue)
                L0=[nomtest,nom_maillage,Nunk,Tinv,ninv,ninv/Nunk**2,choix_source] 
                umin_p,umax_p,umin_d,umax_d,e,nomtest,uemin_p,uemax_p,uemin_d,uemax_d=test_uminumax_DDFV(nom_maillage,castest,ue,choix_source)
                if not choix_source:
                    e='ue non connue'
                L0.append([nomue,uemin_p,umin_p,uemax_p,umax_p,uemin_d,umin_d,uemax_d,umax_d,e])
                L.append(L0)    
                i+=1
            else:    
                for j in range(indmin_maillage[i],indmax_maillage[i]+1):
                    nom_maillage=mail+'_'+str(j)
                    nvol,Tinv,ninv,Nunk,nomtest=test_monotony_DDFV(nom_maillage,castest,ue)
                L0=[nomtest,nom_maillage,nvol,Tinv,ninv,ninv/Nunk**2,choix_source]
               
                umin_p,umax_p,umin_d,umax_d,e,nomtest,uemin_p,uemax_p,uemin_d,uemax_d=test_uminumax_DDFV(nom_maillage,castest,ue,choix_source)
                if not choix_source:
                    e='ue non connue'
                L0.append([nomue,uemin_p,umin_p,uemax_p,umax_p,uemin_d,umin_d,uemax_d,umax_d,e])
                L.append(L0)
                i+=1
          
print('coucou')
nomfile=DIR+'/../../../../Dropbox/Martin/PaperConfFVCA2020/DDFV_monotonie'+nomfichier+'_'+typeDDFV+'.csv'

if savetest:
    np.savetxt(nomfile, L, delimiter=",", fmt='%s')

     