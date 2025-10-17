#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 12 18:10:45 2021

@author: fhubert
"""
from edgestruct import *
import numpy as np
import matplotlib.pyplot as plt
plt.close('all')

a=0
b=1
c=0
d=1
nx=100
ny=nx
alpha=2
choix_deformation=1

def decalage(x,y,choix_deformation):
    if choix_deformation==1:
        return y+0.1*np.sin(np.pi*x)*np.sin(np.pi*y)*np.exp(-(x-0.5)**2*alpha)
    if choix_deformation==2:
        return y+0.2*np.sin(np.pi*x)**25*np.sin(np.pi*y)**2

filename='../../mesh_files/pvm/quadrangle'+str(choix_deformation)+'_nx='+str(nx)+'_ny='+str(ny)+'.'
m = rectangle(nx,ny,a,b,c,d)





for i in range(m.nvert):
    m.vert[i,1]=decalage(m.vert[i,0],m.vert[i,1],choix_deformation)


m.getbox()
m.plotmesh_light()    
m.savemesh(filename,True)

plt.figure()
x=np.arange(0,1,0.01)
plt.plot(x,np.sin(np.pi*x)**2)