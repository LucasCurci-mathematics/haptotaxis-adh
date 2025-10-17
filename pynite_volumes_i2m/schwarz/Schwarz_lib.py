#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 19 07:49:36 2021

@author: florencehubert
"""
import pynite_volumes_i2m.exact.general as gen
from pynite_volumes_i2m.mesh import edgestruct as es
from pynite_volumes_i2m.stdvf import DDFV_basics as ddfv

import scipy.sparse as spsp
from pynite_volumes_i2m.stdvf import geometry as geo
import numpy as np

conc = np.concatenate
gms = geo.multscalar
gmmv = geo.multmatvect

def connect_meshes(m1,m2,data_domain):
    X = gen.linear([0.0, 1.0]).asCinf(2)
    Y = gen.linear([0.0, 0.0, 1.0]).asCinf(2)
    xmin1,xmax1,xmin2,xmax2,ymin,ymax = data_domain

    # on detecte les aretes et sommets de l'interface pour Omega_1
    edge1=es.locate(m1,X-xmax1)
    edge1D=es.locate(m1,(X-xmin1)*(Y-ymin)*(Y-ymax))
    vert1=es.connexcomp(m1,edge1,'boundary')[0][0][0]
    vert1D=es.connexcomp(m1,edge1D,'boundary')[0][0][0]
    vert1=np.array([e for e in vert1 if e not in vert1D])
    # on detecte les aretes et sommets de l'interface pour Omega_2
    edge2=es.locate(m2,X-xmin2)
    edge2D=es.locate(m2,(X-xmax2)*(Y-ymin)*(Y-ymax))
    vert2=es.connexcomp(m2,edge2,'boundary')[0][0][0]
    vert2D=es.connexcomp(m2,edge2D,'boundary')[0][0][0]
    vert2=np.array([e for e in vert2 if e not in vert2D])
    # on detecte le numero des inconnues dans le domaine voisin
    # aretes
    connectedge12=-np.ones(len(edge1),int)
    connectedge21=-np.ones(len(edge2),int)
    for i in range(len(edge1)):
        stop=1
        j=0
        while j<len(m2.Kin) and stop:
            if np.linalg.norm(m1.xs_b[edge1[i]]-m2.xs_i[j])<1e-6:
                connectedge12[i]=j
                stop=0
            else :
                j+=1
    for i in range(len(edge2)):
        stop=1
        j=0
        while j<len(m1.Kin) and stop:
            if np.linalg.norm(m2.xs_b[edge2[i]]-m1.xs_i[j])<1e-6:
                connectedge21[i]=j
                stop=0
            else :
                j+=1                
        
    # sommets
    connectvert12=-np.ones(len(vert1),int)
    connectvert21=-np.ones(len(vert2),int)
    for i in range(len(vert1)):
        stop=1
        j=0
        while j<m2.nvert and stop:
            if np.linalg.norm(m1.vert[vert1[i]]-m2.vert[j])<1e-6:
                connectvert12[i]=j
                stop=0
            else :
                j+=1
    for i in range(len(vert2)):
        stop=1
        j=0
        while j<m1.nvert and stop:
            if np.linalg.norm(m2.vert[vert2[i]]-m1.vert[j])<1e-6:
                connectvert21[i]=j
                stop=0
            else :
                j+=1 
                
    gamma12edge=[]
    gamma21edge=[]            
    return edge1,edge1D,vert1,vert1D,edge2,edge2D,vert2,vert2D,connectedge12,connectedge21,connectvert12,connectvert21,gamma12edge,gamma21edge            

# reconstruction des uL sur la frontiere de domb
def reconstruct_uL_mat(dom,m,gamma,phiV,phiC,domb,mb,gammab,phiVb,phiCb,phiCb_bnd,xmax1,xmin2):
     S0=phiV[m.inner[0][gamma]]
     S1=phiV[m.inner[1][gamma]]
    
#     K1=m.Kin[gamma]
     K2=m.Lin[gamma]
     ind=testdom(m,K2,domb,xmax1,xmin2)
#     K=phiC[K1]
#     K[ind2]=phiC[K2[ind]]
     
     D=m.m0Ks_i[gamma]+m.m1Ks_i[gamma]
     D2=m.m0Ls_i[gamma]+m.m1Ls_i[gamma]
     D[ind]=D2[ind]
    
     
     Kb=phiCb[mb.Kbnd[gammab]]
     Db=mb.mesD_b[gammab]
     
     
     Dtot=D+Db
     
     return phiCb_bnd[gammab],Kb,-D/Dtot
 
def reconstruct_uL_iter(dom,u,m,gamma,phiV,phiC,domb,mb,gammab,phiVb,phiCb,xmax1,xmin2,Adiff):
     S0=phiV[m.inner[0][gamma]]
     S1=phiV[m.inner[1][gamma]]
    
     K1=m.Kin[gamma]
     K2=m.Lin[gamma]
     ind=testdom(m,K2,domb,xmax1,xmin2)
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
 
 
def Bloc_jacobi(data_meshes,data_connect,data_pb,data_domain):
    #recuperation des donnees
    m1,m1_bnd,D1_bnd,Nunk1,m2,m2_bnd,D2_bnd,Nunk2,Nunk = data_meshes  
    edge1,edge1D,vert1,vert1D,edge2,edge2D,vert2,vert2D,connectedge12,connectedge21,connectvert12,connectvert21, gamma12edge, gamma21edge = data_connect
    Adiff,eta,source = data_pb
    xmin1,xmax1,xmin2,xmax2,ymin,ymax = data_domain
    # domaine Omega1 
    U1=ddfv.DDFVanisotropic(m1,m1_bnd,D1_bnd,Adiff)
    row1,col1,val1=U1[0]
    row1_rhs,val1_rhs=U1[1]
    row1b, col1b, val1b=ddfv.DDFVvolume(m1,D1_bnd,eta)
    #Domaine Omega2
    U2=ddfv.DDFVanisotropic(m2, m2_bnd,D2_bnd,Adiff)
    row2,col2,val2=U2[0]
    row2+=Nunk1
    col2+=Nunk1
    row2_rhs,val2_rhs=U2[1]
    row2_rhs+=Nunk1
    row2b, col2b, val2b=ddfv.DDFVvolume(m2,D2_bnd,eta)
    row2b+=Nunk1
    col2b+=Nunk1
    # contribution de la source
    rrhs1,drhs1=ddfv.DDFVsource(m1,source,D1_bnd)
    rrhs2,drhs2=ddfv.DDFVsource(m2,source,D2_bnd)
    rrhs2+=Nunk1
    # gestion de l'interface
    # sommets
    row1i=conc((D1_bnd[1][vert1],D1_bnd[1][vert1]))
    col1i=conc((D1_bnd[1][vert1],D2_bnd[1][connectvert12]+Nunk1))
    val1i=conc((1+0*D1_bnd[1][vert1],-1+0*D1_bnd[1][vert1]))
    
    r2i=D2_bnd[1][vert2]+Nunk1
    row2i=conc((r2i,r2i))
    col2i=conc((r2i,D1_bnd[1][connectvert21]))
    val2i=conc((1+0*D2_bnd[1][vert2],-1+0*D2_bnd[1][vert2]))
    
    # aretes 
    # Domaine Omega 1
    rowie1=np.array([])
    colie1=np.array([])
    valie1=np.array([])
    rowie1_rhs=np.array([])
    valie1_rhs=np.array([])
    for i in range(len(edge1)):
        i1=edge1[i]
        i2=connectedge12[i]
        K=m1.Kbnd[i1]
        mD=m1.mesD_b[i1]#demi diamant dans Omega_1
        N01=m1.N01_b[i1]
        if m2.centres[m2.Kin[i2],0]>xmax1:
            L=m2.Kin[i2]+Nunk1
            NKL=-m2.NKL_i[i2]
            N01+=m2.N01K_i[i2]
            mD+=m2.m0Ks_i[i2]+m2.m1Ks_i[i2]
        else :
            L=m2.Lin[i2]+Nunk1
            NKL=m2.NKL_i[i2]
            N01+=m2.N01L_i[i2]
            mD+=m2.m0Ls_i[i2]+m2.m1Ls_i[i2]
        S0=m2.inner[0,i2]
        S1=m2.inner[1,i2]
        print(i,K,L,S0,S1)
        TKs01 = gms(gmmv(Adiff(m2.xs_i[i2]),NKL),N01)/2.0/mD
        TKsKs = gms(gmmv(Adiff(m2.xs_i[i2]),NKL),NKL)/2.0/mD
        rowie1 = conc((rowie1, [K], [K]))
        colie1 = conc((colie1, [K], [L]))
        valie1 = conc((valie1, [TKsKs], [-TKsKs]))
        if D2_bnd[1][S0]>-1:
             S0+=Nunk1
             rowie1 = conc((rowie1, [K]))
             colie1 = conc((colie1, [S0]))
             valie1 = conc((valie1, [TKs01]))
        else:  
            if len(m2_bnd['dirstr'][1]) > 1:
                v=TKs01*m2_bnd['dirstr'][1][1][S0]
                rowie1_rhs=conc((rowie1_rhs,[K]))
                valie1_rhs=conc((valie1_rhs,[-v]))
        if D2_bnd[1][S1]>-1:
             S1+=Nunk1
             rowie1 = conc((rowie1, [K]))
             colie1 = conc((colie1, [S1]))
             valie1 = conc((valie1, [-TKs01]))
        else:  
            if len(m2_bnd['dirstr'][1]) > 1:
                v=TKs01*m2_bnd['dirstr'][1][1][S1]
                rowie1_rhs=conc((rowie1_rhs,[K]))
                valie1_rhs=conc((valie1_rhs,[v]))         
    # Domaine Omega 2
    rowie2=[]
    colie2=[]
    valie2=[]
    rowie2_rhs=[]
    valie2_rhs=[]
    for i in range(len(edge2)):
        i2=edge2[i]
        i1=connectedge21[i]
        K=m2.Kbnd[i2]+Nunk1
        mD=m2.mesD_b[i2]#demi diamant dans Omega_1
        N01=m2.N01_b[i2]
        if m1.centres[m1.Kin[i1],0]<xmin2:
            L=m1.Kin[i1]
            NKL=-m1.NKL_i[i1]
            N01+=m1.N01K_i[i1]
            mD+=m1.m0Ks_i[i1]+m1.m1Ks_i[i1]
        else :
            L=m1.Lin[i1]
            NKL=m1.NKL_i[i1]
            N01+=m1.N01L_i[i1]
            mD+=m1.m0Ls_i[i1]+m1.m1Ls_i[i1]
        S0=m1.inner[0,i1]
        S1=m1.inner[1,i1]
        print(i,K,L,S0,S1)
        TKs01 = gms(gmmv(Adiff(m1.xs_i[i1]),NKL),N01)/2.0/mD
        TKsKs = gms(gmmv(Adiff(m1.xs_i[i1]),NKL),NKL)/2.0/mD
        rowie2 = conc((rowie2, [K], [K]))
        colie2 = conc((colie2, [K], [L]))
        valie2 = conc((valie2, [TKsKs], [-TKsKs]))
        if D1_bnd[1][S0]>-1:
             rowie2 = conc((rowie2, [K]))
             colie2 = conc((colie2, [S0]))
             valie2 = conc((valie2, [TKs01]))
        else:  
            if len(m1_bnd['dirstr'][1]) > 1:
                v=TKs01*m1_bnd['dirstr'][1][1][S0]
                rowie2_rhs=conc((rowie2_rhs,[K]))
                valie2_rhs=conc((valie2_rhs,[-v]))
        if D1_bnd[1][S1]>-1:
             rowie2 = conc((rowie2, [K]))
             colie2 = conc((colie2, [S1]))
             valie2 = conc((valie2, [-TKs01]))
        else:  
            if len(m1_bnd['dirstr'][1]) > 1:
                v=TKs01*m1_bnd['dirstr'][1][1][S1]
                rowie2_rhs=conc((rowie2_rhs,[K]))
                valie2_rhs=conc((valie2_rhs,[v]))           
        
    # on rassemble toutes les contributions
    row=conc((row1,row1b,row1i,rowie1,row2,row2b,rowie2))
    col=conc((col1,col1b,col1i,colie1,col2,col2b,colie2))
    val=conc((val1,val1b,val1i,valie1,val2,val2b,valie2))
    
    row_rhs=conc((rrhs1,row1_rhs,rowie1_rhs,rrhs2,row2_rhs,rowie2_rhs))
    val_rhs=conc((drhs1,val1_rhs,valie1_rhs,drhs2,val2_rhs,valie2_rhs))
    
    # on assemble matrice augmentee et le second membre associé
    A= spsp.csr_matrix((val, (row, col)),shape=(Nunk,Nunk))
    b = spsp.csc_matrix((val_rhs, (row_rhs, np.zeros(row_rhs.shape, dtype='int'))),
                        shape=(Nunk, 1))    
    # Construction des matrices pour le bloc Jacobi
    AA1=A[:Nunk1,:]
    A11=AA1[:,:Nunk1]
    A12=AA1[:,Nunk1:]
    AA2=A[Nunk1:,:]
    A22=AA2[:,Nunk1:]
    A21=AA2[:,:Nunk1]
    b1j=b[:Nunk1]
    b2j=b[Nunk1:]
    return A,b,A11,A12,A21,A22,b1j,b2j

def Schwarz_dir_fullunknowns(data_meshes,data_connect,data_pb,data_domain):
    # recuperation des donnees
    m1,m1_bnd,D1_bnd,Nunk1,m2,m2_bnd,D2_bnd,Nunk2 = data_meshes  
    gamma1edge = data_connect[0] #edge1
    gamma1s = data_connect[2] # vert1
    gamma12edge = data_connect[8] #connectedge
    gamma12s = data_connect[10]#connectvert
    gamma2edge = data_connect[4] #edge2
    gamma2s = data_connect[6] # vert2
    gamma21edge = data_connect[9] #conectedge
    gamma21s = data_connect[11]#connect vert
    connect1bnd = data_connect[1]# edge1D numero des aretes du bord de Omega_1 incluse dans bord de bar Omega
    connect2bnd = data_connect[5]# edge2D numero des aretes du bord de Omega_2 incluse dans bord de bar Omega
 
   # connect1C=np.array([0,1,2,3,4,5])
    #connect1V=np.array([0,1,2,3,4,5,6,7,8,9,10,11])
    #connect2C=np.array([4,5,6,7,8,9,10,11])
    #connect2V=np.array([2,9,10,5,11,12,8,13,14,15,16,17,18,19,20])  
    
    #connect1bnd_e=np.array([0,1,2,3,4,5,6,7])#numera des aretes dans bar omega
    #connect2bnd_e=np.array([3,8,9,7,10,11,12,13,14,15])#numera des aretes dans bar omega
    
    #gamma1b=[7,8]
    #gamma2b=[1,5]
    
    
    Adiff,eta,source = data_pb
    xmin1,xmax1,xmin2,xmax2,ymin,ymax = data_domain
    
    # gestion des inconnues avec les inconnues du bord
    m1,m1_bnd,D1_bnd,Nunk1,m2,m2_bnd,D2_bnd,Nunk2 = data_meshes
    phiC1,phiV1,phiC1_bnd,phiV1_bnd = D1_bnd
    phiC2,phiV2,phiC2_bnd,phiV2_bnd = D2_bnd
    # Assemblage des matrices
    row1,col1,val1=ddfv.DDFVanisotropic_full_unknowns_mat(m1, m1_bnd,D1_bnd,Adiff)
    row1b, col1b, val1b=ddfv.DDFVvolume(m1,D1_bnd,eta)
    row1=np.concatenate((row1,row1b))
    col1=np.concatenate((col1,col1b))
    val1=np.concatenate((val1,val1b))
    row1bb,col1bb,val1bb=reconstruct_uL_mat(2,m2,gamma12edge,phiV2,phiC2,1,m1,gamma1edge,phiV1,phiC1,phiC1_bnd,xmax1,xmin2)
    row1=np.concatenate((row1,row1bb))
    col1=np.concatenate((col1,col1bb))
    val1=np.concatenate((val1,val1bb))
    A1= spsp.csr_matrix((val1, (row1, col1)),shape=(Nunk1,Nunk1))
    
    row2,col2,val2=ddfv.DDFVanisotropic_full_unknowns_mat(m2, m2_bnd,D2_bnd,Adiff)
    row2b, col2b, val2b=ddfv.DDFVvolume(m2,D2_bnd,eta)
    row2=np.concatenate((row2,row2b))
    col2=np.concatenate((col2,col2b))
    val2=np.concatenate((val2,val2b))
    row2bb,col2bb,val2bb=reconstruct_uL_mat(1,m1,gamma21edge,phiV1,phiC1,2,m2,gamma2edge,phiV2,phiC2,phiC2_bnd,xmax1,xmin2)
    row2=np.concatenate((row2,row2bb))
    col2=np.concatenate((col2,col2bb))
    val2=np.concatenate((val2,val2bb))
    A2= spsp.csr_matrix((val2, (row2, col2)),shape=(Nunk2,Nunk2))
    
    # contribution de la source
    rrhs1,drhs1=ddfv.DDFVsource_full_unknowns(m1,source,D1_bnd)
    rrhs2,drhs2=ddfv.DDFVsource_full_unknowns(m2,source,D2_bnd)
    
    return A1,rrhs1,drhs1,Nunk1,A2,rrhs2,drhs2,Nunk2

def testdom(m,ind,dom,xmax1,xmin2):
    if dom==1:
        return np.where(m.centres[ind,0]>xmax1)[0]
    if dom==2:
        return np.where(m.centres[ind,0]<xmin2)[0]
    