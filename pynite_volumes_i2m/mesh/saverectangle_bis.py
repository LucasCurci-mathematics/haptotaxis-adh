#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct  3 19:00:29 2022

@author: lucascurci
"""

import matplotlib.pyplot as plt
import edgestruct as es

plt.close('all')

list = [2]
indmin = [0]
indmax = [7]

# mesh transform
k = 0
for n in list:    
    for i in range(indmin[k],indmax[k]+1):
        filenameb ='vrect'+str(n)+'_'+str(i-1)     
        M = es.rectangle(2**i, 2*n**i,0,1,0,2)
        M.plotmesh_light()
        namemesh = '../../mesh_files/pvm/' + filenameb + '.'
        M.savemesh(namemesh,replace=True)
        namesave = '../../mesh_files/pvm/' + filenameb+'.png'
        plt.savefig(namesave)
        plt.close('all')
    k += 1
 
   

    
    
