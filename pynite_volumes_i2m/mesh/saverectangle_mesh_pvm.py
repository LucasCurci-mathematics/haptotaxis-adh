# -*- coding: utf-8 -*-
"""
Created on Mon May 20 09:37:14 2019

@author: fhubert
"""

import matplotlib.pyplot as plt
import edgestruct as es
from pynite_volumes_i2m.stdvf import VF4_basics as vf4

plt.close('all')

list=[2]
indmin=[4]
indmax=[5]

# mesh transform
k=0
for n in list:    
    for i in range(indmin[k],indmax[k]+1):
        filenameb='rect'+str(n)+'_'+str(i)
        
        M = es.rectangle(n**(i+1),n**(i+1))
        M.plotmesh_light()
        namemesh='../../mesh_files/pvm/'+filenameb
        #M.savemesh(namemesh)
        #namesave='../../mesh_files/pvm/'+filenameb+'.png'
        #plt.savefig(namesave)
        plt.close('all')
    k+=1
 
   

    
    
