# -*- coding: utf-8 -*-
"""
Created on Mon May 20 09:37:14 2019

@author: fhubert
"""

from convert import *

listmesh=['mesh3_','mesh4_','mesh5_','mesh6','mesh7','rect2dom']
indmin=[0,1,1,-1,-1,-1]
indmax=[5,2,5-1,-1,-1]

listmesh=['mesh4_1_','mesh4_2_']
indmin=[1,1]
indmax=[6,6]

# mesh transform
k=0
for filename in listmesh:
    if indmin[k]>=0:
        for i in range(indmin[k],indmax[k]+1):
            filenameb=filename+str(i)
            convert_benchtyp1_to_pvm(filenameb)
    else:
         convert_benchtyp1_to_pvm(filename)
         
    k+=1

    
    
