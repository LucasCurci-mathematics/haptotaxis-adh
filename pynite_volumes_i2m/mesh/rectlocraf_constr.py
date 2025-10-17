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
"""
Construction d'un maillage rectangle localement raffine
maillage grossier de taille Nx x Ny
mailles deux fois plus raffinées d'indices i =(i0,...i0+ni-1), j=(j0,...,j0+nj-1)
"""
check=False

raf = 2
bx = 2
by = 2
Lx = 1
Ly = 1
Nx = Lx*bx**raf
Ny = Ly*by**raf


loc = 'center_h_band'

if loc == 'center':
    i0 = int(Nx/4)
    j0 = int(Ny/4)
    ni = round(Nx/2)
    nj = round(Ny/2)
    
if loc == 'SWcorner':
    i0 = 0
    j0 = 0
    ni = round(Nx/2)
    nj = round(Ny/2)
if loc == 'NWcorner':
    i0 = 0
    j0 = int(Ny/2)
    ni = round(Nx/2)
    nj = round(Ny/2)  
if loc == 'NEcorner':
    i0 = int(Ny/2)
    j0 = int(Ny/2)
    ni = round(Nx/2)
    nj = round(Ny/2)     
if loc == 'SEcorner':
    i0 = int(Ny/2)
    j0 = 0
    ni = round(Nx/2)
    nj = round(Ny/2)     
if loc == 'center_h_band' or loc == 'center_h_bandbis' :
     i0 = 0
     j0 = int(Ny/4)
     ni = Nx
     nj = round(Ny/2)
    
if loc == 'center_v_band' or loc == 'center_v_bandbis' :
    i0 = int(Nx/4)
    j0 = 0
    ni = round(Nx/2)
    nj = Ny    

if loc == 'right':
    i0 = int(Nx/2)
    j0 = 0
    ni = round(Nx/2)
    nj = round(Ny) 
    
if loc == 'left':
    i0 = 0
    j0 = 0
    ni = round(Nx/2)
    nj = round(Ny) 
    
filename = ''#'../../mesh_files/pvm/'+'rectlocraf_'+str(bx)+'_'+str(by)+'_'+loc+'_'+str(raf)+'.'
figname = filename+'png'

nc = Nx*Ny+3*ni*nj
center = np.zeros((nc,2))  
nv = (Nx+1)*(Ny+1)+3*ni*nj  +ni+nj
vert = np.zeros((nv,2))  

# construction des centres, utilisation d'une variable intermediaire
# phic[i,j,k,l] numerotation des volumes primaux i,j maille grossiere, k,l raffinement
phic = np.zeros((Nx,Ny,2,2),'int') 
hx=Lx/Nx
hy=Ly/Ny
k=0
for i in range(Nx):
    for j in range(Ny):
        if (i<i0 or i>i0+ni-1 or j<j0 or j>j0+nj-1) :
            phic[i,j,0,0]=k
            center[k,0]=(i+1/2)*hx
            center[k,1]=(j+1/2)*hy
            k+=1
        else:
            phic[i,j,0,0]=k
            center[k,0]=(i+1/4)*hx
            center[k,1]=(j+1/4)*hy
            k+=1
            phic[i,j,1,0]=k
            center[k,0]=(i+3/4)*hx
            center[k,1]=(j+1/4)*hy
            k+=1
            phic[i,j,0,1]=k
            center[k,0]=(i+1/4)*hx
            center[k,1]=(j+3/4)*hy
            k+=1
            phic[i,j,1,1]=k
            center[k,0]=(i+3/4)*hx
            center[k,1]=(j+3/4)*hy
            k+=1
          
# phiv[i,j,k,l] numerotation des sommets i,j maille grossiere, k,l raffinement
 
phiv = np.zeros((Nx+1,Ny+1,2,2),'int') 
k=0
for i in range(Nx+1):
    for j in range(Ny+1):
        if (i<i0 or i>i0+ni or j<j0 or j>j0+nj) or (i==i0+ni and j==j0+nj) :
            phiv[i,j,0,0]=k
            vert[k,0]=(i)*hx
            vert[k,1]=(j)*hy
            k+=1
           
        elif (i==i0+ni and j>=j0 and j<j0+nj):
            phiv[i,j,0,0]=k
            vert[k,0]=(i)*hx
            vert[k,1]=(j)*hy
            k+=1
            phiv[i,j,0,1]=k
            vert[k,0]=(i)*hx
            vert[k,1]=(j+1/2)*hy
            k+=1
           
        elif (j==j0+nj and i>=i0 and i<i0+ni):     
            phiv[i,j,0,0]=k
            vert[k,0]=(i)*hx
            vert[k,1]=(j)*hy
            k+=1
            phiv[i,j,1,0]=k
            vert[k,0]=(i+1/2)*hx
            vert[k,1]=(j)*hy
            k+=1
            
        else:      
            phiv[i,j,0,0]=k
            vert[k,0]=(i)*hx
            vert[k,1]=(j)*hy
            k+=1
            phiv[i,j,1,0]=k
            vert[k,0]=(i+1/2)*hx
            vert[k,1]=(j)*hy
            k+=1
            phiv[i,j,0,1]=k
            vert[k,0]=(i)*hx
            vert[k,1]=(j+1/2)*hy
            k+=1
            phiv[i,j,1,1]=k
            vert[k,0]=(i+1/2)*hx
            vert[k,1]=(j+1/2)*hy
            k+=1   
           
        


# creation des aretes interieures
nin = 2*(Nx-1)*(Ny-1)+ni-1+nj-1+6*ni*nj +nj+ni+ni+nj+ni+nj#majoration du nombre d'aretes interieures
inner = np.zeros((2,nin),int)
Kin = np.zeros((nin,),int)
Lin = np.zeros((nin,),int)

ki=0
i=0
if i0>0:
    for j in range(1,Ny):
            if (i<i0 or i>i0+ni or j<j0 or j>j0+nj) or (i==i0+ni and j==j0+nj) :
               
                inner[0,ki] = phiv[i,j,0,0]
                inner[1,ki] = phiv[i+1,j,0,0]
                Kin[ki] = phic[i,j-1,0,0]
                Lin[ki] = phic[i,j,0,0]
               
                ki+=1
elif j0>0:
    for j in range(1,j0):
        inner[0,ki] = phiv[i,j,0,0]
        inner[1,ki] = phiv[i+1,j,0,0]
        Kin[ki] = phic[i,j-1,0,0]
        Lin[ki] = phic[i,j,0,0]
        ki+=1 
    j=j0
    inner[0,ki] = phiv[i,j,0,0]
    inner[1,ki] = phiv[i,j,1,0]
    Kin[ki] = phic[i,j-1,0,0]
    Lin[ki] = phic[i,j,0,0]
    ki+=1
    inner[0,ki] = phiv[i,j,1,0]
    inner[1,ki] = phiv[i+1,j,0,0]
    Kin[ki] = phic[i,j-1,0,0]
    Lin[ki] = phic[i,j,1,0]
    ki+=1
    inner[0,ki] = phiv[i,j,1,0]
    inner[1,ki] = phiv[i,j,1,1]
    Kin[ki] = phic[i,j,0,0]
    Lin[ki] = phic[i,j,1,0]
    ki+=1
    inner[0,ki] = phiv[i,j,0,1]
    inner[1,ki] = phiv[i,j,1,1]
    Kin[ki] = phic[i,j,0,0]
    Lin[ki] = phic[i,j,0,1]
    ki+=1
    inner[0,ki] = phiv[i+1,j,0,1]
    inner[1,ki] = phiv[i,j,1,1]
    Kin[ki] = phic[i,j,1,0]
    Lin[ki] = phic[i,j,1,1]
    ki+=1
    inner[0,ki] = phiv[i,j+1,1,0]
    inner[1,ki] = phiv[i,j,1,1]
    Kin[ki] = phic[i,j,1,1]
    Lin[ki] = phic[i,j,0,1]
    ki+=1
    for j in range(j0+1,j0+nj):
        inner[0,ki] = phiv[i,j,0,0]
        inner[1,ki] = phiv[i,j,1,0]
        Kin[ki] = phic[i,j-1,0,1]
        Lin[ki] = phic[i,j,0,0]
        ki+=1
        inner[0,ki] = phiv[i,j,1,0]
        inner[1,ki] = phiv[i+1,j,0,0]
        Kin[ki] = phic[i,j-1,1,1]
        Lin[ki] = phic[i,j,1,0]
        ki+=1
        inner[0,ki] = phiv[i,j,1,0]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,0,0]
        Lin[ki] = phic[i,j,1,0]
        ki+=1
        inner[0,ki] = phiv[i,j,0,1]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,0,0]
        Lin[ki] = phic[i,j,0,1]
        ki+=1
        inner[0,ki] = phiv[i+1,j,0,1]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,1,0]
        Lin[ki] = phic[i,j,1,1]
        ki+=1
        inner[0,ki] = phiv[i,j+1,1,0]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,1,1]
        Lin[ki] = phic[i,j,0,1]
        ki+=1
    j=j0+nj
    inner[0,ki] = phiv[i,j,0,0]
    inner[1,ki] = phiv[i,j,1,0]
    Kin[ki] = phic[i,j-1,0,1]
    Lin[ki] = phic[i,j,0,0]
    ki+=1 
    inner[0,ki] = phiv[i,j,1,0]
    inner[1,ki] = phiv[i+1,j,0,0]
    Kin[ki] = phic[i,j-1,1,1]
    Lin[ki] = phic[i,j,0,0]
    ki+=1 
    for j in range(j0+nj+1,Ny):
        inner[0,ki] = phiv[i,j,0,0]
        inner[1,ki] = phiv[i+1,j,0,0]
        Kin[ki] = phic[i,j-1,0,0]
        Lin[ki] = phic[i,j,0,0]
        ki+=1
else:
    j=j0
    inner[0,ki] = phiv[i,j,1,0]
    inner[1,ki] = phiv[i,j,1,1]
    Kin[ki] = phic[i,j,0,0]
    Lin[ki] = phic[i,j,1,0]
    ki+=1
    inner[0,ki] = phiv[i,j,0,1]
    inner[1,ki] = phiv[i,j,1,1]
    Kin[ki] = phic[i,j,0,0]
    Lin[ki] = phic[i,j,0,1]
    ki+=1
    inner[0,ki] = phiv[i+1,j,0,1]
    inner[1,ki] = phiv[i,j,1,1]
    Kin[ki] = phic[i,j,1,0]
    Lin[ki] = phic[i,j,1,1]
    ki+=1
    inner[0,ki] = phiv[i,j+1,1,0]
    inner[1,ki] = phiv[i,j,1,1]
    Kin[ki] = phic[i,j,1,1]
    Lin[ki] = phic[i,j,0,1]
    ki+=1
    for j in range(j0+1,j0+nj):
        inner[0,ki] = phiv[i,j,0,0]
        inner[1,ki] = phiv[i,j,1,0]
        Kin[ki] = phic[i,j-1,0,1]
        Lin[ki] = phic[i,j,0,0]
        ki+=1
        inner[0,ki] = phiv[i,j,1,0]
        inner[1,ki] = phiv[i+1,j,0,0]
        Kin[ki] = phic[i,j-1,1,1]
        Lin[ki] = phic[i,j,1,0]
        ki+=1
        inner[0,ki] = phiv[i,j,1,0]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,0,0]
        Lin[ki] = phic[i,j,1,0]
        ki+=1
        inner[0,ki] = phiv[i,j,0,1]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,0,0]
        Lin[ki] = phic[i,j,0,1]
        ki+=1
        inner[0,ki] = phiv[i+1,j,0,1]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,1,0]
        Lin[ki] = phic[i,j,1,1]
        ki+=1
        inner[0,ki] = phiv[i,j+1,1,0]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,1,1]
        Lin[ki] = phic[i,j,0,1]
        ki+=1
    j=j0+nj 
    if j<Ny:
        inner[0,ki] = phiv[i,j,0,0]
        inner[1,ki] = phiv[i,j,1,0]
        Kin[ki] = phic[i,j,0,0]
        Lin[ki] = phic[i,j-1,0,1]
        ki+=1  
        inner[0,ki] = phiv[i,j,1,0]
        inner[1,ki] = phiv[i+1,j,0,0]
        Kin[ki] = phic[i,j,0,0]
        Lin[ki] = phic[i,j-1,1,1]
        ki+=1  
    for j in range(j0+nj+1,Ny):
        inner[0,ki] = phiv[i,j,0,0]
        inner[1,ki] = phiv[i+1,j,0,0]
        Kin[ki] = phic[i,j,0,0]
        Lin[ki] = phic[i,j-1,0,0]
        ki+=1   
                
j=0  
if j0>0:  
    for i in range(1,Nx):
    
        if (i<i0 or i>i0+ni or j<j0 or j>j0+nj) or (i==i0+ni and j==j0+nj) :
           
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j+1,0,0]
            Kin[ki] = phic[i-1,j,0,0]
            Lin[ki] = phic[i,j,0,0]        
            ki+=1 
elif i0>0:
     for i in range(1,i0): 
           
        inner[0,ki] = phiv[i,j,0,0]
        inner[1,ki] = phiv[i,j+1,0,0]
        Kin[ki] = phic[i-1,j,0,0]
        Lin[ki] = phic[i,j,0,0]        
        ki+=1 
        
     i=i0
     inner[0,ki] = phiv[i,j,0,0]
     inner[1,ki] = phiv[i,j,0,1]
     Kin[ki] = phic[i-1,j,0,0]
     Lin[ki] = phic[i,j,0,0]        
     ki+=1  
     inner[0,ki] = phiv[i,j,0,1]
     inner[1,ki] = phiv[i,j+1,0,0]
     Kin[ki] = phic[i-1,j,0,0]
     Lin[ki] = phic[i,j,0,1]        
     ki+=1      
     inner[0,ki] = phiv[i,j,1,0]
     inner[1,ki] = phiv[i,j,1,1]
     Kin[ki] = phic[i,j,0,0]
     Lin[ki] = phic[i,j,1,0]
     ki+=1
     inner[0,ki] = phiv[i,j,0,1]
     inner[1,ki] = phiv[i,j,1,1]
     Kin[ki] = phic[i,j,0,0]
     Lin[ki] = phic[i,j,0,1]
     ki+=1
     inner[0,ki] = phiv[i+1,j,0,1]
     inner[1,ki] = phiv[i,j,1,1]
     Kin[ki] = phic[i,j,1,0]
     Lin[ki] = phic[i,j,1,1]
     ki+=1
     inner[0,ki] = phiv[i,j+1,1,0]
     inner[1,ki] = phiv[i,j,1,1]
     Kin[ki] = phic[i,j,1,1]
     Lin[ki] = phic[i,j,0,1]
     ki+=1
     for i in range(i0+1,i0+ni): 
           
        inner[0,ki] = phiv[i,j,0,0]
        inner[1,ki] = phiv[i,j,0,1]
        Kin[ki] = phic[i-1,j,1,0]
        Lin[ki] = phic[i,j,0,0]        
        ki+=1  
        inner[0,ki] = phiv[i,j,0,1]
        inner[1,ki] = phiv[i,j+1,0,0]
        Kin[ki] = phic[i-1,j,1,1]
        Lin[ki] = phic[i,j,0,1]        
        ki+=1      
        inner[0,ki] = phiv[i,j,1,0]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,0,0]
        Lin[ki] = phic[i,j,1,0]
        ki+=1
        inner[0,ki] = phiv[i,j,0,1]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,0,0]
        Lin[ki] = phic[i,j,0,1]
        ki+=1
        inner[0,ki] = phiv[i+1,j,0,1]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,1,0]
        Lin[ki] = phic[i,j,1,1]
        ki+=1
        inner[0,ki] = phiv[i,j+1,1,0]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,1,1]
        Lin[ki] = phic[i,j,0,1]
        ki+=1
     i=i0+ni 
     if i<Nx:
         inner[0,ki] = phiv[i,j,0,0]
         inner[1,ki] = phiv[i,j,0,1]
         Kin[ki] = phic[i-1,j,1,0]
         Lin[ki] = phic[i,j,0,0]        
         ki+=1
         inner[0,ki] = phiv[i,j,0,1]
         inner[1,ki] = phiv[i,j+1,0,0]
         Kin[ki] = phic[i-1,j,1,1]
         Lin[ki] = phic[i,j,0,0]        
         ki+=1
     for i in range(i0+ni+1,Nx): 
           
        inner[0,ki] = phiv[i,j,0,0]
        inner[1,ki] = phiv[i,j+1,0,0]
        Kin[ki] = phic[i-1,j,0,0]
        Lin[ki] = phic[i,j,0,0]        
        ki+=1
else:
    for i in range(i0+1,i0+ni): 
           
        inner[0,ki] = phiv[i,j,0,0]
        inner[1,ki] = phiv[i,j,0,1]
        Kin[ki] = phic[i-1,j,1,0]
        Lin[ki] = phic[i,j,0,0]        
        ki+=1  
        inner[0,ki] = phiv[i,j,0,1]
        inner[1,ki] = phiv[i,j+1,0,0]
        Kin[ki] = phic[i-1,j,1,1]
        Lin[ki] = phic[i,j,0,1]        
        ki+=1
        inner[0,ki] = phiv[i,j,1,0]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,0,0]
        Lin[ki] = phic[i,j,1,0]
        ki+=1
        inner[0,ki] = phiv[i,j,0,1]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,0,0]
        Lin[ki] = phic[i,j,0,1]
        ki+=1
        inner[0,ki] = phiv[i+1,j,0,1]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,1,0]
        Lin[ki] = phic[i,j,1,1]
        ki+=1
        inner[0,ki] = phiv[i,j+1,1,0]
        inner[1,ki] = phiv[i,j,1,1]
        Kin[ki] = phic[i,j,1,1]
        Lin[ki] = phic[i,j,0,1]
        ki+=1
    i=i0+ni
    inner[0,ki] = phiv[i,j,0,0]
    inner[1,ki] = phiv[i,j,0,1]
    Kin[ki] = phic[i-1,j,1,0]
    Lin[ki] = phic[i,j,0,0]        
    ki+=1   
    inner[0,ki] = phiv[i,j,0,1]
    inner[1,ki] = phiv[i,j+1,0,0]
    Kin[ki] = phic[i-1,j,1,1]
    Lin[ki] = phic[i,j,0,0]        
    ki+=1
    for i in range(i0+ni+1,Nx): 
           
        inner[0,ki] = phiv[i,j,0,0]
        inner[1,ki] = phiv[i,j+1,0,0]
        Kin[ki] = phic[i-1,j,0,0]
        Lin[ki] = phic[i,j,0,0]        
        ki+=1
    
for i in range(1,Nx):
    for j in range(1,Ny):
        if (i<i0 or i>i0+ni or j<j0 or j>j0+nj) or (i==i0+ni and j==j0+nj) :
           
           
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i+1,j,0,0]
            Kin[ki] = phic[i,j-1,0,0]
            Lin[ki] = phic[i,j,0,0]
           
            ki+=1
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j+1,0,0]
            Kin[ki] = phic[i-1,j,0,0]
            Lin[ki] = phic[i,j,0,0]
            
            ki+=1
                
        elif (i==i0+ni  and j>=j0 and j<j0+nj):
         
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i+1,j,0,0]
            Kin[ki] = phic[i,j-1,0,0]
            Lin[ki] = phic[i,j,0,0]
           
            ki+=1
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j,0,1]
            Kin[ki] = phic[i-1,j,1,0]
            Lin[ki] = phic[i,j,0,0]
            
            ki+=1
            inner[0,ki] = phiv[i,j,0,1]
            inner[1,ki] = phiv[i,j+1,0,0]
            Kin[ki] = phic[i-1,j,1,1]
            Lin[ki] = phic[i,j,0,0]
           
            ki+=1
           
        elif (j==j0+nj and i>=i0 and i<i0+ni):  
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j,1,0]
            Kin[ki] = phic[i,j-1,0,1]
            Lin[ki] = phic[i,j,0,0]
            
            ki+=1
            inner[0,ki] = phiv[i,j,1,0]
            inner[1,ki] = phiv[i+1,j,0,0]
            Kin[ki] = phic[i,j-1,1,1]
            Lin[ki] = phic[i,j,0,0]
           
            ki+=1
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j+1,0,0]
            Kin[ki] = phic[i-1,j,0,0]
            Lin[ki] = phic[i,j,0,0]
            
            ki+=1
         
        elif (i==i0 and j==j0):
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j,1,0]
            Kin[ki] = phic[i,j-1,0,0]
            Lin[ki] = phic[i,j,0,0]
            ki+=1
            inner[0,ki] = phiv[i,j,1,0]
            inner[1,ki] = phiv[i+1,j,0,0]
            Kin[ki] = phic[i,j-1,0,0]
            Lin[ki] = phic[i,j,1,0]
            ki+=1
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j,0,1]
            Kin[ki] = phic[i-1,j,0,0]
            Lin[ki] = phic[i,j,0,0]
            ki+=1
            inner[0,ki] = phiv[i,j,0,1]
            inner[1,ki] = phiv[i,j+1,0,0]
            Kin[ki] = phic[i-1,j,0,0]
            Lin[ki] = phic[i,j,0,1]
            ki+=1
            inner[0,ki] = phiv[i,j,1,0]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,0,0]
            Lin[ki] = phic[i,j,1,0]
            ki+=1
            inner[0,ki] = phiv[i,j,0,1]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,0,0]
            Lin[ki] = phic[i,j,0,1]
            ki+=1
            inner[0,ki] = phiv[i+1,j,0,1]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,1,0]
            Lin[ki] = phic[i,j,1,1]
            ki+=1
            inner[0,ki] = phiv[i,j+1,1,0]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,1,1]
            Lin[ki] = phic[i,j,0,1]
            ki+=1
        elif (i==i0 and j>j0 and j<j0+nj):
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j,1,0]
            Kin[ki] = phic[i,j-1,0,1]
            Lin[ki] = phic[i,j,0,0]
            ki+=1
            inner[0,ki] = phiv[i,j,1,0]
            inner[1,ki] = phiv[i+1,j,0,0]
            Kin[ki] = phic[i,j-1,1,1]
            Lin[ki] = phic[i,j,1,0]
            ki+=1
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j,0,1]
            Kin[ki] = phic[i-1,j,0,0]
            Lin[ki] = phic[i,j,0,0]
            ki+=1
            inner[0,ki] = phiv[i,j,0,1]
            inner[1,ki] = phiv[i,j+1,0,0]
            Kin[ki] = phic[i-1,j,0,0]
            Lin[ki] = phic[i,j,0,1]
          
            ki+=1
            inner[0,ki] = phiv[i,j,1,0]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,0,0]
            Lin[ki] = phic[i,j,1,0]
            ki+=1
            inner[0,ki] = phiv[i,j,0,1]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,0,0]
            Lin[ki] = phic[i,j,0,1]
            ki+=1
            inner[0,ki] = phiv[i+1,j,0,1]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,1,0]
            Lin[ki] = phic[i,j,1,1]
            ki+=1
            inner[0,ki] = phiv[i,j+1,1,0]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,1,1]
            Lin[ki] = phic[i,j,0,1]
            ki+=1
        elif (j==j0 and i>i0 and i<i0+ni):
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j,1,0]
            Kin[ki] = phic[i,j-1,0,0]
            Lin[ki] = phic[i,j,0,0]
            ki+=1
            inner[0,ki] = phiv[i,j,1,0]
            inner[1,ki] = phiv[i+1,j,0,0]
            Kin[ki] = phic[i,j-1,0,0]
            Lin[ki] = phic[i,j,1,0]
            ki+=1
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j,0,1]
            Kin[ki] = phic[i-1,j,1,0]
            Lin[ki] = phic[i,j,0,0]
            ki+=1
            inner[0,ki] = phiv[i,j,0,1]
            inner[1,ki] = phiv[i,j+1,0,0]
            Kin[ki] = phic[i-1,j,1,1]
            Lin[ki] = phic[i,j,0,1]
            ki+=1
            inner[0,ki] = phiv[i,j,1,0]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,0,0]
            Lin[ki] = phic[i,j,1,0]
            ki+=1
            inner[0,ki] = phiv[i,j,0,1]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,0,0]
            Lin[ki] = phic[i,j,0,1]
            ki+=1
            inner[0,ki] = phiv[i+1,j,0,1]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,1,0]
            Lin[ki] = phic[i,j,1,1]
            ki+=1
            inner[0,ki] = phiv[i,j+1,1,0]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,1,1]
            Lin[ki] = phic[i,j,0,1]
            ki+=1
        else:    
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j,1,0]
            Kin[ki] = phic[i,j-1,0,1]
            Lin[ki] = phic[i,j,0,0]
            ki+=1
            inner[0,ki] = phiv[i,j,1,0]
            inner[1,ki] = phiv[i+1,j,0,0]
            Kin[ki] = phic[i,j-1,1,1]
            Lin[ki] = phic[i,j,1,0]
            ki+=1
          
            inner[0,ki] = phiv[i,j,0,0]
            inner[1,ki] = phiv[i,j,0,1]
            Kin[ki] = phic[i-1,j,1,0]
            Lin[ki] = phic[i,j,0,0]
            ki+=1
         
            inner[0,ki] = phiv[i,j,0,1]
            inner[1,ki] = phiv[i,j+1,0,0]
            Kin[ki] = phic[i-1,j,1,1]
            Lin[ki] = phic[i,j,0,1]
            ki+=1
            inner[0,ki] = phiv[i,j,1,0]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,0,0]
            Lin[ki] = phic[i,j,1,0]
            ki+=1
            inner[0,ki] = phiv[i,j,0,1]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,0,0]
            Lin[ki] = phic[i,j,0,1]
            ki+=1
            inner[0,ki] = phiv[i+1,j,0,1]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,1,0]
            Lin[ki] = phic[i,j,1,1]
            ki+=1
            inner[0,ki] = phiv[i,j+1,1,0]
            inner[1,ki] = phiv[i,j,1,1]
            Kin[ki] = phic[i,j,1,1]
            Lin[ki] = phic[i,j,0,1]
            ki+=1
          
# creation des aretes exterieures
nbnd = 2*(Nx+Ny)+2*ni+2*nj #majoration du nombre d'arete du bord
bnd = np.zeros((2,nbnd),int)
Kbnd = np.zeros((nbnd,),int)            
kb=0            
#i=0
if i0>0:
    for j in range(Ny):
        bnd[0,kb] = phiv[0,j,0,0]
        bnd[1,kb] = phiv[0,j+1,0,0]
        Kbnd[kb] = phic[0,j,0,0]
        kb+=1
else:
    for j in range(0,j0):
        bnd[0,kb] = phiv[0,j,0,0]
        bnd[1,kb] = phiv[0,j+1,0,0]
        Kbnd[kb] = phic[0,j,0,0]
        kb+=1
      
    for j in range(j0,j0+nj):
        bnd[0,kb] = phiv[0,j,0,0]
        bnd[1,kb] = phiv[0,j,0,1]
        Kbnd[kb] = phic[0,j,0,0]
        kb+=1
        bnd[0,kb] = phiv[0,j+1,0,0]
        bnd[1,kb] = phiv[0,j,0,1]
        Kbnd[kb] = phic[0,j,0,1]
        kb+=1
    for j in range(j0+nj,Ny):
        bnd[0,kb] = phiv[0,j,0,0]
        bnd[1,kb] = phiv[0,j+1,0,0]
        Kbnd[kb] = phic[0,j,0,0]
        kb+=1  
if j0+nj<Ny:
    for i in range(Nx):
        bnd[0,kb] = phiv[i,Ny,0,0]
        bnd[1,kb] = phiv[i+1,Ny,0,0]
        Kbnd[kb] = phic[i,Ny-1,0,0]
        kb+=1   
else:
    for i in range(i0):
        bnd[0,kb] = phiv[i,Ny,0,0]
        bnd[1,kb] = phiv[i+1,Ny,0,0]
        Kbnd[kb] = phic[i,Ny-1,0,0]
        kb+=1 
    for i in range(i0,i0+ni):
        bnd[0,kb] = phiv[i,Ny,0,0]
        bnd[1,kb] = phiv[i,Ny,1,0]
        Kbnd[kb] = phic[i,Ny-1,0,1]
        kb+=1 
        bnd[0,kb] = phiv[i,Ny,1,0]
        bnd[1,kb] = phiv[i+1,Ny,0,0]
        Kbnd[kb] = phic[i,Ny-1,1,1]
        kb+=1
    for i in range(i0+ni,Nx):
        bnd[0,kb] = phiv[i,Ny,0,0]
        bnd[1,kb] = phiv[i+1,Ny,0,0]
        Kbnd[kb] = phic[i,Ny-1,0,0]
        kb+=1 
        
if i0+ni<Nx:
    for j in range(Ny):
        bnd[0,kb] = phiv[Nx,j,0,0]
        bnd[1,kb] = phiv[Nx,j+1,0,0]
        Kbnd[kb] = phic[Nx-1,j,0,0]
        kb+=1  
else:     
    for j in range(j0):
        bnd[0,kb] = phiv[Nx,j,0,0]
        bnd[1,kb] = phiv[Nx,j+1,0,0]
        Kbnd[kb] = phic[Nx-1,j,0,0]
        kb+=1
    for j in range(j0,j0+nj):
        bnd[0,kb] = phiv[Nx,j,0,0]
        bnd[1,kb] = phiv[Nx,j,0,1]
        Kbnd[kb] = phic[Nx-1,j,1,0]
        kb+=1
        bnd[0,kb] = phiv[Nx,j,0,1]
        bnd[1,kb] = phiv[Nx,j+1,0,0]
        Kbnd[kb] = phic[Nx-1,j,1,1]
        kb+=1
    for j in range(j0+nj,Ny):
        bnd[0,kb] = phiv[Nx,j,0,0]
        bnd[1,kb] = phiv[Nx,j+1,0,0]
        Kbnd[kb] = phic[Nx-1,j,0,0]
        kb+=1
        
if j0>0:
    for i in range(Nx):
        bnd[0,kb] = phiv[i,0,0,0]
        bnd[1,kb] = phiv[i+1,0,0,0]
        Kbnd[kb] = phic[i,0,0,0]
        kb+=1 
else:
    if i0>0:
        for i in range(0,i0):
            bnd[0,kb] = phiv[i,0,0,0]
            bnd[1,kb] = phiv[i+1,0,0,0]
            Kbnd[kb] = phic[i,0,0,0]
            kb+=1      
    for i in range(i0,i0+ni):
        bnd[0,kb] = phiv[i,0,0,0]
        bnd[1,kb] = phiv[i,0,1,0]
        Kbnd[kb] = phic[i,0,0,0]
        kb+=1 
        bnd[0,kb] = phiv[i,0,1,0]
        bnd[1,kb] = phiv[i+1,0,0,0]
        Kbnd[kb] = phic[i,0,1,0]
        kb+=1 
    for i in range(i0+ni,Nx):
        bnd[0,kb] = phiv[i,0,0,0]
        bnd[1,kb] = phiv[i+1,0,0,0]
        Kbnd[kb] = phic[i,0,0,0]
        kb+=1    
        

          
m=  es.Mesh(center[:nc], vert[:nv], inner[:,:ki], bnd[:,:kb], Kin[:ki], Lin[:ki], Kbnd[:kb])  

if check:
    for i in range(ki):
        print('inner',i,inner[0,i], inner[1,i],Kin[i],Lin[i])
    for i in range(kb):
        print('bnb',i,bnd[0,i], bnd[1,i],Kbnd[i])
#check manuel du maillage
plt.figure(1,figsize=[10,10])
if m.nvol<100:
    
    m.plotmesh(lw=3)
   
else:    
    m.plotmesh_light()
plt.savefig(figname)    
m.savemesh(filename,True)


if m.nvol<100:
    m=ddfvm.DDFV(m)
    plt.figure(3,figsize=[10,10])
    m.plotmesh_primal_dual_diamond()
