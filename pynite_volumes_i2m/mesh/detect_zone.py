# -*- coding: utf-8 -*-
"""
Created on Mon May 20 09:37:14 2019

@author: fhubert
"""

from mesh import edgestruct as es
import numpy as np
import matplotlib.pyplot as plt
plt.close('all')

savemesh = False
maillage_rectangle = True

if maillage_rectangle:
    a = 0
    b = 1
    c = 0
    d = 1
    nx = 20
    ny = 20
    m = es.rectangle(nx,ny)
    filename='rect_'+str(nx)
else:
    filename='mesh1_4'

    m = es.load('../../mesh_files/pvm/'+filename+'.Mesh.pvm')

    
choix_forme = 1


def forme_def(choix,x):
    """form_def(choix,x)
        
    """
    if choix==1:
        phi=(x[:,0]-0.5)**2+(x[:,1]-0.5)**2-0.2**2<0
        nomphi='disk'
        
    if choix==2:
        phi=(x[:,0])**2+(x[:,1])**2-0.4**2<0  
        nomphi='diskq'
        
    if choix==3:
        phi=x[:,1]*(x[:,0]-0.5)**2+(x[:,1]-0.5)**2-0.2**2<0
        nomphi='bivalv'
        
    if choix==4:
        phi=(np.tanh(0.1*(x[:,0]-0.2))>0)*(np.tanh(0.1*(x[:,0]-0.8))<0)*((x[:,1]-0.5)*(x[:,0]-0.5)**2+(x[:,1]-0.5)**2-0.2**2<0)   
   
    return phi,nomphi



# mesh transform

def mesh_zone(m, phic,nomphi,filename,savemesh):    
        
    plt.figure(1)
    if m.nvol<100:
        es.plotdiscrete(m,1*phic,mesh = True, centers = True, vertices =True)
    else:
        es.plotdiscrete(m,1*phic,mesh=True)    
    
    # creation d'un maillage correspondant mailles dont le centre est dans la zone phi<0
    # on parcourt les arètes interieures
    # Si Kin et Lin sont dans la zone phi<0 on a une arete interieure du maillage
    # Si Kin ou Lin sont dans la zone phi<0 on a une arete exterieure du maillage
    # il faut creer des tableaux temp_vert, temp_vol, temp_in, temp_bnd qui font le lien entre
    # les numeros des elements dans le maillage de depart et ceux dans le nouveau maillage 
    # -1 indique que l'elements n'appartient pas au nouveau maillage
    # temp_*_bis sont des tableaux qui a un numero du nouveau maillage donne son numero dans l'ancien 

   
    temp_vert = -np.ones(m.nvert,dtype=int)
    temp_vol = -np.ones(m.nvol,dtype=int)
    temp_in = -np.ones(m.nin,dtype=int)
    temp_in_bnd =-np.ones(m.nin,dtype=int)
    temp_bnd = -np.ones(m.nbnd,dtype=int)
    nvert = 0
    nvol = 0
    nin = 0
    nbnd = 0
    temp_vert_bis = []
    temp_vol_bis = []
    temp_in_bis = []
    temp_bnd_bis = [] #numero de l'arete si interieure -numero de l'arete -1 si exterieure
    inner0 = []
    inner1 = []
    Kin = []
    Lin = []
    bnd0 = []
    bnd1 = []
    Kbnd = []

    for i in range(m.nin):
        if phic[m.Kin[i]] and phic[m.Lin[i]] :
            
            temp_in[i] = nin  
            temp_in_bis.append(i)
            nin += 1
            if temp_vol[m.Kin[i]] < 0:
                temp_vol[m.Kin[i]] = nvol
                temp_vol_bis.append(m.Kin[i])
                nvol += 1
            if  temp_vol[m.Lin[i]] < 0:
                temp_vol[m.Lin[i]] = nvol
                temp_vol_bis.append(m.Lin[i])
                nvol += 1  
            if temp_vert[m.inner[0][i]] < 0:
                temp_vert[m.inner[0][i]] = nvert
                temp_vert_bis.append(m.inner[0][i])
                nvert += 1 
            if temp_vert[m.inner[1][i]] < 0:
                temp_vert[m.inner[1][i]] = nvert
                temp_vert_bis.append(m.inner[1][i])
                nvert += 1 
            inner0.append(temp_vert[m.inner[0][i]])
            inner1.append(temp_vert[m.inner[1][i]])
            Kin.append(temp_vol[m.Kin[i]])
            Lin.append(temp_vol[m.Lin[i]])
            
        if  phic[m.Kin[i]] and not phic[m.Lin[i]] : 
            temp_in_bnd[i] = nbnd  
            temp_bnd_bis.append(i)
            nbnd += 1
            if temp_vol[m.Kin[i]] < 0:
                temp_vol[m.Kin[i]] = nvol
                temp_vol_bis.append(m.Kin[i])
                nvol += 1
            if temp_vert[m.inner[0][i]] < 0:
                temp_vert[m.inner[0][i]] = nvert
                temp_vert_bis.append(m.inner[0][i])
                nvert += 1 
            if temp_vert[m.inner[1][i]] < 0:
                temp_vert[m.inner[1][i]] = nvert
                temp_vert_bis.append(m.inner[1][i])
                nvert += 1 
            bnd0.append(temp_vert[m.inner[0][i]])
            bnd1.append(temp_vert[m.inner[1][i]])
            Kbnd.append(temp_vol[m.Kin[i]])
            
        if  not phic[m.Kin[i]] and phic[m.Lin[i]] :
            temp_in_bnd[i] = nbnd 
            temp_bnd_bis.append(i)
            nbnd += 1
            if temp_vol[m.Lin[i]]<0:
                temp_vol[m.Lin[i]] = nvol
                temp_vol_bis.append(m.Lin[i])
                nvol += 1
            if temp_vert[m.inner[0][i]] < 0:
                temp_vert[m.inner[0][i]] = nvert
                temp_vert_bis.append(m.inner[0][i])
                nvert += 1 
            if temp_vert[m.inner[1][i]] < 0:
                temp_vert[m.inner[1][i]] = nvert
                temp_vert_bis.append(m.inner[1][i])
                nvert += 1 
            bnd0.append(temp_vert[m.inner[0][i]])
            bnd1.append(temp_vert[m.inner[1][i]])
            Kbnd.append(temp_vol[m.Lin[i]])
    
    for i in range(m.nbnd): 
        if  phic[m.Kbnd[i]] : 
            temp_bnd[i] = nbnd  
            temp_bnd_bis.append(-i-1)
            nbnd += 1
            if temp_vol[m.Kbnd[i]] < 0:
                temp_vol[m.Kbnd[i]] = nvol
                temp_vol_bis.append(m.Kbnd[i])
                nvol += 1
            if temp_vert[m.bnd[0][i]] < 0:
                temp_vert[m.bnd[0][i]] = nvert
                temp_vert_bis.append(m.bnd[0][i])
                nvert += 1 
            if temp_vert[m.bnd[1][i]] < 0:
                temp_vert[m.bnd[1][i]] = nvert
                temp_vert_bis.append(m.inner[1][i])
                nvert += 1 
            bnd0.append(temp_vert[m.inner[0][i]])
            bnd1.append(temp_vert[m.inner[1][i]])
            Kbnd.append(temp_vert[m.Kin[i]])
            
    ## vertices
    vert = m.vert[temp_vert_bis]
    
    # centers 
    centers = m.centres[temp_vol_bis]
    inner = np.array([inner0,inner1],dtype=int)
    bnd = np.array([bnd0,bnd1],dtype=int)
    
    mnew = es.Mesh(centers,vert,inner,bnd,np.array(Kin,dtype=int),np.array(Lin,dtype=int),np.array(Kbnd,dtype=int))
    mnew.getbox()
    plt.figure()
    
    if mnew.nvol<100:
        mnew.plotmesh()
    else :
        mnew.plotmesh_light()
    if savemesh :
        nomfichier='../../mesh_files/pvm/'+filename+'_'+nomphi+'.'
        mnew.savemesh(nomfichier,True) 
        
    return mnew,temp_vert,temp_vol,temp_in,temp_in_bnd,temp_bnd,temp_vert_bis,temp_vol_bis,temp_in_bis,temp_bnd_bis

#phic,nomphi = forme_def(choix_forme,m.centres)
#U = mesh_zone(m, phic,nomphi,filename,savemesh)
#m = U[0]
