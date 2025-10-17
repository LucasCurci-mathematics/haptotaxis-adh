#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 14:46:06 2020

@author: fhubert
"""

from pynite_volumes_i2m.mesh import edgestruct as es
import DDFV_basics as ddfv
import DDFV_mesh as ddfvm
import DDFV_Stokes_basics as stk
import DDFV_Stokes_mesh as stkm
import scipy.sparse as spsp
import scipy.sparse.linalg as spla
import numpy as np
import matplotlib.pyplot as plt
from pynite_volumes_i2m.exact import general as gen
from scipy import stats

plt.close('all')

# Résolution par methode DDFV du probleme de Stokes
# -div(nu  grad u+ p Id)=0, div u=0

test = 1 #0 debbug test#1 Green Taylor, 2 polynomial, 3 cavite entrainee
mu = 1e-3
lamb = 0
imin=0
imax=2
method='both' #'rect' # 'square' or 'both'

#M = es.load('../../mesh_files/pvm/rect3_1.Mesh.pvm')
#M = es.load('../../mesh_files/pvm/mesh1_1.Mesh.pvm')
M = es.load('../../mesh_files/pvm/mesh3_2.Mesh.pvm')

def Stokes_resolution(M,test,mu,lamb,method):
    # transformation en StokesDDFVMesh
    M = stkm.StokesDDFV(M,'barycenter')
    # parametres de penalisation
    param = [mu * M.size,2*lamb*M.size**2]    
    # Definition des cas tests    
    X = gen.linear([0.0, 1.0]).asCinf(2)
    Y = gen.linear([0.0, 0.0, 1.0]).asCinf(2)
    if test == 0:
    # Debug test 
        nomtest='Debbug test'
        ue = gen.CinfArray([Y,-X])
        pe = X-0.5
        source = -gen.div(gen.gradient(ue))+gen.gradient(pe)
        sourcediv = gen.div(ue)+param[0]*pe-param[1]*gen.div(gen.gradient(pe))
        meanpe = 0
    if test == 1:
    #Tourbillon de Green-Taylor
        nomtest='Green-Taylor test'
        ue = gen.CinfArray([(gen.sin@(2*np.pi*X))*(gen.cos@(2*np.pi*Y))*0.5,
                         -(gen.cos@(2*np.pi*X))*(gen.sin@(2*np.pi*Y))*0.5])
        pe = (gen.cos@(4*np.pi*X))*(gen.sin@(4*np.pi*Y))*0.25
        source = -gen.div(gen.gradient(ue))+gen.gradient(pe)
        sourcediv = gen.div(ue)+param[0]*pe-param[1]*gen.div(gen.gradient(pe))
        meanpe = 0
    # Solutions polynomiales
    if test == 2: 
        nomtest='Polynomial test'
        ue = gen.CinfArray([1000*X*X*(1-X)*(1-X)*2*Y*(1-Y)*(1-2*Y),
                         -1000*Y*Y*(1-Y)*(1-Y)*2*X*(1-X)*(1-2*X)])
        pe = X*X+Y*Y-2/3
        source = -gen.div(gen.gradient(ue))+gen.gradient(pe)
        sourcediv = gen.div(ue)+param[0]*pe-param[1]*gen.div(gen.gradient(pe))
        meanpe=0
    # Cavite entrainee. pas de solution exacte, solution donnee sur le bord
    if test == 3:    
        ue = gen.CinfArray([1.0*(abs(Y-1)<1e-8),0*X])
        pe = 0*X
        source = gen.CinfArray([0*X,0*X])
        sourcediv = 0*X
        meanpe = 0
    
    
    # Construction des conditions aux limites
    #---------Strong Dirichlet everywhere
    M_bnd = {'dirstr' : ((np.arange(M.nbnd),ue(M.xs_b)),(M.bndvert,ue(M.vert)))}
    # Numbering the unknowns
    D_bnd = stkm.StokesDDFVnumbering(M,M_bnd)
    Nunk = max([max(D_bnd[i]) for i in range(6)])+1
    #Assemblage de la matrice
    U = stk.DDFVStokes_mat_rhs(M, M_bnd,D_bnd,param)
    row,col,val = U[0]
    row_rhs,val_rhs = U[1]
    if method == 'rect' or method == 'both':
        A = spsp.csr_matrix((val, (row, col)),shape=(Nunk+1,Nunk))
        #Assemblage du second membre                  
        rrhs,drhs = stk.DDFVStokes_source(M,source,sourcediv,meanpe,D_bnd)
        rrhs = np.concatenate((rrhs,row_rhs))
        drhs = np.concatenate((drhs,val_rhs))
        #
        b = spsp.csc_matrix((drhs, (rrhs, np.zeros(rrhs.shape, dtype='int'))),shape=(Nunk+1, 1))
        bb = np.array(b.todense())
        #Resolution du systeme
        out = spla.lsqr(A, bb,iter_lim=400000,atol=1e-14,btol=1e-14)
        U = out[0]
        print('Resolution du système lineaire via lsqr : istop=', out[1], ', niter=', out[2] )
        ## extension de la solution a tous les vertex
        uf=stkm.Stokes_reconstruct_velocity(M,U,M_bnd,D_bnd)
        pf=stkm.Stokes_reconstruct_pressure(M,U,M_bnd,D_bnd)
    if method == 'square' or method == 'both':
        ind=np.where(row!=Nunk-1)
        rowbis=row[ind]
        colbis=col[ind]
        valbis=val[ind]
        ind=np.where(rowbis==Nunk)
        rowbis[ind]=Nunk-1
        Abis = spsp.csr_matrix((valbis, (rowbis, colbis)),shape=(Nunk,Nunk))
        #Assemblage du second membre                  
        rrhs,drhs = stk.DDFVStokes_source(M,source,sourcediv,meanpe,D_bnd)
        rrhs = np.concatenate((rrhs,row_rhs))
        drhs = np.concatenate((drhs,val_rhs))
        ind=np.where(rrhs!=Nunk-1)
        rrhsbis=rrhs[ind]
        drhsbis=drhs[ind]
        ind=np.where(rrhsbis==Nunk)
        rrhsbis[ind]=Nunk-1
        #
        bbis = spsp.csc_matrix((drhsbis, (rrhsbis, np.zeros(rrhsbis.shape, dtype='int'))),shape=(Nunk, 1))
        bbbis = np.array(bbis.todense())
        #Resolution du systeme
        Ubis = spla.spsolve(Abis, bbis)
        
        print('Resolution du système lineaire via spsolve' )   
        ## extension de la solution a tous les vertex
        ufbis=stkm.Stokes_reconstruct_velocity(M,Ubis,M_bnd,D_bnd)
        pfbis=stkm.Stokes_reconstruct_pressure(M,Ubis,M_bnd,D_bnd)
    #Solution exacte
    uexa = M.discretize(ue,'mesh')
    pexa = M.discretize(pe,'diam')
    # Ue pour verification de la matrice
    Ue = stkm.Stokes_projection(M,uexa,pexa,D_bnd)
    if method == 'rect':
        return M,nomtest,Nunk,Ue,uexa,pexa,A,b,bb,U,uf,pf
    if method == 'square':
        return M,nomtest,Nunk,Ue,uexa,pexa,Abis,bbis,bbbis,Ubis,ufbis,pfbis
    if method == 'both':
        return M,nomtest,Nunk,Ue,uexa,pexa,A,b,bb,U,Ue,uf,pf,Abis,bbis,bbbis,Ubis,ufbis,pfbis
    

def affiche_sol(M,test,mu,lamb,method):
     out=Stokes_resolution(M,test,mu,lamb,method)
     if method == 'rect':
         M,nomtest,Nunk,Ue,uexa,pexa,A,b,bb,U,uf,pf=out
     if method == 'square':
        M,nomtest,Nunk,Ue,uexa,pexa,Abis,bbis,bbbis,U,uf,pf=out
     if method == 'both':
        M,nomtest,Nunk,Ue,uexa,pexa,A,b,bb,U,Ue,uf,pf,Abis,bbis,bbbis,Ubis,ufbis,pfbis=out    
    # les erreurs
     print('nombre inconnues', Nunk)
     print('taille du maillage', M.size)
     print('erreur brute Linf', max(np.abs(U-Ue)))
     print('erreur L2 vitesse', M.norm(uf-uexa,'mesh'))
     print('erreur L2 pression', M.norm(pf-pexa,'diam'))
     print('erreur H1 vitesse', M.h1norm(uf-uexa,'semi'))
    # visualisation du maillage
     if M.nvol+M.nvert<500:
        plt.figure(1)
        plt.clf()
        M.plotmesh_primal_dual_diamond()
     else:
        M.plotmesh_light()
    ##Visualisation
    
     plt.figure(2)
     plt.clf()
     #contourdiscrete(M,abs(pexa-pf),'diam',title='Pressure')
     plt.figure(3)
     plt.clf()
     ddfvm.plotdiscrete(M,abs(uf[:,0]-uexa[:,0]),'utau',title='Velocity u')
     plt.figure(4)
     plt.clf()
     ddfvm.plotdiscrete(M,abs(uf[:,1]-uexa[:,1]),'utau',title='Velocity v')

def error_estimate(nom,imin,imax,test,mu,lamb,method):
    errL2_v=[]
    errH1_v=[]
    errL2_p=[]
    if method == 'both' :
        errL2_vb=[]
        errH1_vb=[]
        errL2_pb=[]
    Nun=[]
    size=[]
    for i in range(imin,imax+1):
         nomi=nom+'_'+str(i)+'.Mesh.pvm'
         M=es.load(nomi)
         out=Stokes_resolution(M,test,mu,lamb,method)
         if method == 'rect':
             M,nomtest,Nunk,Ue,uexa,pexa,A,b,bb,U,uf,pf=out
         if method == 'square':
            M,nomtest,Nunk,Ue,uexa,pexa,Abis,bbis,bbbis,U,uf,pf=out
         if method == 'both':
            M,nomtest,Nunk,Ue,uexa,pexa,A,b,bb,U,Ue,uf,pf,Abis,bbis,bbbis,Ubis,ufbis,pfbis=out   
            
         errL2_v.append(M.norm(uf-uexa,'mesh'))
         errH1_v.append(np.linalg.norm(M.h1norm(uf-uexa,'semi')))
         errL2_p.append(M.norm(pf-pexa,'diam'))
         if method == 'both':
             errL2_vb.append(M.norm(ufbis-uexa,'mesh'))
             errH1_vb.append(np.linalg.norm(M.h1norm(ufbis-uexa,'semi')))
             errL2_pb.append(M.norm(pfbis-pexa,'diam'))
         Nun.append(Nunk)
         size.append(M.size)
    pl2_v_size=stats.linregress(np.log(size), np.log(errL2_v))[0]   
    pl2_p_size=stats.linregress(np.log(size), np.log(errL2_p))[0] 
    ph1_v_size=stats.linregress(np.log(size), np.log(errH1_v))[0] 
    pl2_v_nun=-2*stats.linregress(np.log(Nun), np.log(errL2_v))[0]   
    pl2_p_nun=-2*stats.linregress(np.log(Nun), np.log(errL2_p))[0] 
    ph1_v_nun=-2*stats.linregress(np.log(Nun), np.log(errH1_v))[0] 
    if method == 'both':
        pl2_vb_size=stats.linregress(np.log(size), np.log(errL2_vb))[0]   
        pl2_pb_size=stats.linregress(np.log(size), np.log(errL2_pb))[0] 
        ph1_vb_size=stats.linregress(np.log(size), np.log(errH1_vb))[0] 
        pl2_vb_nun=-2*stats.linregress(np.log(Nun), np.log(errL2_vb))[0]   
        pl2_pb_nun=-2*stats.linregress(np.log(Nun), np.log(errL2_pb))[0] 
        ph1_vb_nun=-2*stats.linregress(np.log(Nun), np.log(errH1_vb))[0] 
    plt.figure(1)
    plt.clf()
    leg='L2 velocity, order=%1.2f'%pl2_v_size
    plt.loglog(size,errL2_v,'-*',label=leg) 
    leg='H1 velocity, order=%1.2f'%ph1_v_size
    plt.loglog(size,errH1_v,'-*',label=leg) 
    leg='L2 pressure, order=%1.2f'%pl2_p_size
    plt.loglog(size,errL2_p,'-*',label=leg)
    if method == 'both':
        leg='L2 velocity-sq, order=%1.2f'%pl2_vb_size
        plt.loglog(size,errL2_vb,label=leg) 
        leg='H1 velocity-sq, order=%1.2f'%ph1_vb_size
        plt.loglog(size,errH1_vb,label=leg) 
        leg='L2 pressure-sq, order=%1.2f'%pl2_pb_size
        plt.loglog(size,errL2_pb,label=leg)
    plt.xlabel('Mesh size')
    plt.ylabel('Error')
    plt.title(nomtest+' mu=%1e'%mu+' lambda=%1e'%lamb)
    plt.legend()
    plt.figure(2)
    plt.clf()
    leg='L2 velocity, order=%1.2f'%pl2_v_nun
    plt.loglog(Nun,errL2_v,'-*',label=leg) 
    leg='H1 velocity, order=%1.2f'%ph1_v_nun
    plt.loglog(Nun,errH1_v,'-*',label=leg) 
    leg='L2 pressure, order=%1.2f'%pl2_p_nun
    plt.loglog(Nun,errL2_p,'-*',label=leg)
    if method == 'both':
        leg='L2 velocity-sq, order=%1.2f'%pl2_vb_nun
        plt.loglog(Nun,errL2_vb,label=leg) 
        leg='H1 velocity-sq, order=%1.2f'%ph1_vb_nun
        plt.loglog(Nun,errH1_vb,label=leg) 
        leg='L2 pressure-sq, order=%1.2f'%pl2_pb_nun
        plt.loglog(Nun,errL2_pb,label=leg)
    plt.xlabel('Number of unknowns')
    plt.ylabel('Error')
    plt.title(nomtest+' mu=%1e'%mu+' lambda=%1e'%lamb)
    plt.legend()    
     
#affiche_sol(M,test,mu,lamb,method)

nom='../../mesh_files/pvm/mesh3'
#error_estimate(nom,imin,imax,test,mu,lamb,method)

error_estimate(nom,0,2,test,mu,lamb,'rect')
