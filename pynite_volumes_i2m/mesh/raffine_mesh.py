#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  5 15:30:41 2022

@author: florencehubert
"""

import edgestruct as es
import numpy as np
import matplotlib.pyplot as plt
from pynite_volumes_i2m.stdvf import DDFV_mesh as ddfvm

""" 
Two methods of refinments

First one restricted to triangle/quandrangle mesh
   each triangle is plit into 4 homotopic triangles
   each rectangle is split into 4 homotopic rectangles
Second one  can be use for any type of cells
    consists in joigning the center of the cell to the center of each edge
    geometrical properties of the mesh not conserved
"""
filename = 'carre_bench1_1'
namax = 5 # number max of edges for a control volume 
method = 1
nnrefinement = 1

if method == 1:
    name = 'r_'
elif method ==2 :
    name = 's_'    

plt.close('all')
filenameb = '../../mesh_files/pvm/'  + filename +'.Mesh.pvm'

m = es.load(filenameb)
       
ffilename='../../mesh_files/pvm/'+name+filename+'_0.'
m.savemesh(ffilename,True)
       
plt.figure(1,figsize=[10,10])
plt.clf()
r=0
m.plotmesh_light()

figname= '../../mesh_files/pvm/'+name+filename+'_'+str(r)+'.png'
#plt.savefig(figname)


for r in range(nnrefinement):
    print('refinment r=',r+1)
    m = ddfvm.DDFV(m,'barycenter')
   
    
    # Volumes reconstruction in terms of edges
    
    temp_vol = np.zeros((m.nvol,namax+1),int)
    
    for i in range(m.nin):
      #  print(i,m.Kin[i],m.Lin[i],temp_vol[m.Kin[i],0],temp_vol[m.Lin[i],0])
        temp_vol[m.Kin[i],0] += 1
        temp_vol[m.Kin[i],temp_vol[m.Kin[i],0]] = i
     
        temp_vol[m.Lin[i],0] += 1
        temp_vol[m.Lin[i],temp_vol[m.Lin[i],0]] = i
        
      #  print(i,m.Kin[i],m.Lin[i],temp_vol[m.Kin[i],0],temp_vol[m.Lin[i],0])
       
    for i in range(m.nbnd):
        temp_vol[m.Kbnd[i],0]  += 1
        temp_vol[m.Kbnd[i],temp_vol[m.Kbnd[i],0]] = -i-1    
    
    #print(temp_vol)
    if method == 1:
        ind_tri  = np.where (temp_vol[:,0] == 3)[0]
        ntri = np.size(ind_tri)
        ind_quad = np.where (temp_vol[:,0] == 4)[0]
        nquad = np.size(ind_quad)
        if ntri+nquad< m.nvol :
            print('impossible to refine this mesh by this method')
    elif method ==2:
        ind_tri = []
        ntri = 0
        ind_quad = [i for i in range(m.nvol)]
        nquad=m.nvol
        print('WARNING : this method is not adapted to locally refined meshes')
    # Volumes reconstruction in terms of vertices
    temp_volb = np.zeros((m.nvol,namax+1),int)
    
    
    for i   in range(m.nvol):
        t = np.zeros((2,temp_vol[i,0]),int)
        for j in range(temp_vol[i,0]):
            na=temp_vol[i,j+1]
            if na<0:
                t[0,j] = m.bnd[0,-na-1]
                t[1,j] = m.bnd[1,-na-1]
            else :
                t[0,j] = m.inner[0,na]
                t[1,j] = m.inner[1,na]
        tt=np.zeros(temp_vol[i,0])
        tt[0]=t[0,0]
        tt[1]=t[1,0]
        k=1
        l=list(range(1,temp_vol[i,0]))
        ll=[temp_vol[i,1]]
        while k<(temp_vol[i,0]-1):
            
            for j in l:
              
                if t[0,j] == tt[k]:
                    k+=1
                    tt[k] = t[1,j]
                    l.remove(j)
                    ll.append(temp_vol[i,j+1])
                elif t[1,j] == tt[k]:
                    k+=1
                    tt[k] = t[0,j]
                    l.remove(j)
                    ll.append(temp_vol[i,j+1])
        ll.append(temp_vol[i,1+l[0]])            
        temp_volb[i,0] =  temp_vol[i,0]
        temp_volb[i,1:temp_volb[i,0]+1]=tt
        temp_vol[i,1:temp_vol[i,0]+1]=ll
   # print(temp_vol)         
   # print(temp_volb)
    
      
    
    # new mesh construction 
    #vertices    
    vert = np.zeros ((m.nvert+ m.nin+m.nbnd+nquad,2))
    
    vert[:m.nvert,:] = m.vert
    vert[m.nvert:m.nvert+m.nin,:] = m.xs_i
    vert[m.nvert+m.nin:m.nvert+m.nin+m.nbnd,:] = m.xs_b
    vert[m.nvert+m.nin+m.nbnd:,:] = m.centres[ind_quad,:]
    
    nvert_ai = m.nvert
    nvert_ab = m.nvert+m.nin
    nvert_cen = m.nvert+m.nin+m.nbnd
    
    # new volumes defined by their vertices
    if method == 1 :
        vol = np.zeros ((4*ntri+4*nquad,namax+1),int)
        cent = np.zeros ((4*ntri+4*nquad,2))
    if method == 2:   
        nn=sum(temp_vol[:,0])
        vol = np.zeros ((nn,namax+1),int)
        cent = np.zeros ((nn,2))
    k = 0
    for i in ind_tri:
       
        nar = []
        for j in range(1,4):
           
            na =  temp_vol[i,j]
            if na<0:
                nar.append( nvert_ab-(na+1))
            else:
                nar.append(nvert_ai+na)
                
        vol[k,0] = 3
    
        for j in range(3):
            vol[k,1+j] = nar[j]
        cent[k,0] = sum(vert[vol[k,1:4],0])/3 
        cent[k,1] = sum(vert[vol[k,1:4],1])/3
        k+=1
         
        for j in range(3):
             vol[k,0] = 3
             vol[k,1] = nar[j]
             vol[k,2] = nar[j-1]
            
             vol[k,3] = temp_volb[i,j+1]
             cent[k,0] = sum(vert[vol[k,1:4],0])/3 
             cent[k,1] = sum(vert[vol[k,1:4],1])/3 
             k+=1
           
    for ii in range(len(ind_quad)):
        i=ind_quad[ii]
        nar = []
        for j in range(1,temp_vol[i,0]+1):
            na =  temp_vol[i,j]
            if na<0:
                nar.append( nvert_ab-(na+1))
            else:
                nar.append(nvert_ai+na)
                
       
         
        for j in range(temp_vol[i,0]):
             vol[k,0] = 4
             vol[k,1] = nar[j]
          
             vol[k,3] = nar[j-1]
           
             vol[k,2] = temp_volb[i,j+1]
             vol[k,4] = nvert_cen+ii
             cent[k,0] = sum(vert[vol[k,1:5],0])/4
             cent[k,1] = sum(vert[vol[k,1:5],1])/4 
             k+=1
    #print(m.nvol,k,vol)  
    
    for i in range(k):
        v=vol[i,1:vol[i,0]+1].tolist()
        v.append(vol[i,1])
       # print(v)
        plt.plot(vert[v,0],vert[v,1])
    nvol_new = k     
    # creation of the edges
    na = sum(vol[:,0])
    temp_edge = np.zeros((na,3),int)
    s = 0
    j1=0
    for i in range(nvol_new):
        for j in range(vol[i,0]):
            if j1<vol[i,0]:
                j1=j+1
            else:
                j1=1
            if j>0:
                j2 = j
            else:
                j2 = vol[i,0]
            temp_edge[s,2] = i
            temp_edge[s,0] = min(vol[i,j1],vol[i,j2])
            temp_edge[s,1] = max(vol[i,j1],vol[i,j2])
            s+=1
    #print('old=',temp_edge) 
    temp_edge = temp_edge[np.lexsort((temp_edge[:,1],temp_edge[:,0]))]
   # print('new=',temp_edge)      
    
    s = 0
    nin = 0
    nbnd = 0
    inner = np.zeros((na,2),int)
    Kin = np.zeros(na,int)
    Lin = np.zeros(na,int)
    bnd = np.zeros((na,2),int)
    Kbnd = np.zeros(na,int)
    Lbnd = np.zeros(na,int)
    while s<na:
        if (temp_edge[s,0]==temp_edge[s+1,0] and temp_edge[s,1]==temp_edge[s+1,1]):
            inner[nin,:] = temp_edge[s,:2]
            Kin[nin] = temp_edge[s,2]
            Lin[nin] = temp_edge[s+1,2]
            nin+=1
            s+=2
        else:    
            bnd[nbnd,:] = temp_edge[s,:2]
            Kbnd[nbnd] = temp_edge[s,2]
            nbnd+=1
            s+=1
    
    newm =  es.Mesh(cent, vert, inner[:nin,:].T, bnd[:nbnd,:].T, Kin[:nin], Lin[:nin], Kbnd[:nbnd])         
            
            
    plt.figure(2,figsize=[10,10])
    plt.clf()
    
    newm.plotmesh_light()         
    ffilename='../../mesh_files/pvm/'+name+filename+'_'+str(r+1)+'.'
    newm.savemesh(ffilename,True)
    figname= '../../mesh_files/pvm/'+name+filename+'_'+str(r+1)+'.png'
    plt.savefig(figname)
    m=newm
    
    
    