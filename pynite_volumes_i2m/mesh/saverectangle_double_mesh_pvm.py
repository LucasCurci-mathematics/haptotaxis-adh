#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 27 16:02:14 2022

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
        filenameb ='drect'+str(n)+'_'+str(i)     
        M = es.rectangle(2*n**(i+1), 2*n**(i+1),0,2,0,2)
        M.plotmesh_light()
        namemesh = '../../mesh_files/pvm/' + filenameb + '.'
        M.savemesh(namemesh)
        namesave = '../../mesh_files/pvm/' + filenameb+'.png'
        plt.savefig(namesave)
        plt.close('all')
    k += 1
 
   

    
    
