# -*- coding: utf-8 -*-
"""
Created on Mon May 20 09:37:14 2019

@author: fhubert
"""

from convert import *

#listmesh=['bench1_recouv_quad_','bench1_recouv_tri_','maillagerecouvrement_bench1_quadNeuNew_','maillagerecouvrement_bench1_triNeuNew_','quad_recouv_bench1_','tri_recouv_bench1_']
#indmin=[2,2,2,2,2,2]
#indmax=[3,3,3,3,3,3]

#listmesh=['maillageCarreunite_TrianglesNeuNew_','maillageCarreunite_quadNeuNew_']
#indmin=[1,1]
#indmax=[1,1]
#listmesh=['test3mesh_rightconf_x1.3_y0.2','test3mesh_rightsym_x1.3_y0.2','test3mesh_left_x1.3_y0.2']
#indmin=[-1,-1,-1]
#indmax=[0,0,0]
#listmesh=['maillage_bench1_sym_','maillage_bench1_','carre_bench1_','bench1_carre_','bench1_carre_bench1_sym_','bench_carre_bench1_']
#indmin=[0,0,0,0,0,0]
#indmax=[0,0,2,2,0,2]
#listmesh=['dilatebench1_rect2_','bench1_dilaterect2_rect2_','bench1_dilaterect2_','rect2_dilaterect2_rect2_','rect2_dilate2_rect2_','rect2_dilate2_','dilaterect2_rect2_']
#indmin=[1,1,0,1,1,1,1]
#indmax=[1,1,0,1,1,1,1]
#listmesh=['bench1_dilatebench1_']
#indmin=[0]
#indmax=[0]
listmesh=['maillage_recouvrement_bench1_rect4_','bench1_maillage_recouvrement_rect2_']
indmin=[1,1]
indmax=[4,5]


# mesh transform
k=0
for filename in listmesh:
    if indmin[k]>=0:
        for i in range(indmin[k],indmax[k]+1):
            filenameb=filename+str(i)
            convert_vf_to_pvm(filenameb,'barycenter')
    else:
         convert_vf_to_pvm(filename,'barycenter')
         
    k+=1

    
    
