# -*- coding: utf-8 -*-
"""
Created on Mon May 20 09:37:14 2019

@author: fhubert
"""

import matplotlib.pyplot as plt
import edgestruct as es
from pynite_volumes_i2m.stdvf import VF4_basics as vf4

plt.close('all')

listmesh=['bench_carre_bench1',
        'bench1_carre',
        'bench1_carre_bench1_sym',
        'bench1_dilatebench1',
        'bench1_dilatebench1_rect2',
        'bench1_dilaterect2',
        'bench1_dilaterect2_rect2',
        'bench1_maillage_recouvrement_rect2',
        'bench1_recouv_quad',
        'bench1_recouv_tri',
        'carre_bench1',
        'channel2_nx=20_ny=20',
        'channel4_nx=20_ny=20',
        'channel5_nx=20_ny=20',
        'channel6_nx=20_ny=20',
        'dilaterect2_rect2_1_new',
        'dilaterect2_rect2',
        'dmesh1',
        'maillage_bench1',
        'maillage_bench1_sym',
        'maillage_recouvrement_bench1_rect4',
        'maillageCarreunite_quadNeuNew',
        'maillageCarreunite_TrianglesNeuNew',
        'maillagerecouvrement_bench1_quadNeuNew',
        'maillagerecouvrement_bench1_triNeuNew',
        'maillagerecouvrement_quadNeuNew',
        'maillagerecouvrement_triNeuNew',
        'mesh1',
        'mesh1_disk',
        'mesh3',
        'mesh4_1',
        'mesh4_2',
        'mesh5',
        'mesh6',
        'mesh7',
        'quad_recouv_bench1',
        'quadrangle1_nx=20_ny=20',
        'quadrangle1_nx=30_ny=30',
        'quadrangle1_nx=40_ny=40',
        'quadrangle1_nx=41_ny=41',
        'quadrangle1_nx=50_ny=50',
        'quadrangle1_nx=200_ny=200',
        'quadrangle2_nx=20_ny=20',
        'quadrangle2_nx=25_ny=25',
        'quadrangle2_nx=30_ny=30',
        'quadrangle2_nx=40_ny=40',
        'rect_disk',
        'rect2',
        'rect2_dilate2_rect2',
        'rect2_dilaterect2_1_new',
        'rect2_dilaterect2',
        'rect2_dilaterect2_rect2',
        'rect2dom',
        'test3mesh_left_x=1.3_y=0.2',
        'test3mesh_left_x1.3_y0.2',
        'test3mesh_rightconf_x=1.3_y=0.2',
        'test3mesh_rightconf_x1.3_y0.2',
        'test3mesh_rightsym_x=1.3_y=0.2',
        'test3mesh_rightsym_x1.3_y0.2',
        'test4mesh_left_x=1.1_y=0.4',
        'test4mesh_left_x=1.3_y=0.2',
        'test4mesh_rightconf_x=1.3_y=0.2',
        'test4mesh_rightsym_x=1.3_y=0.2',
        'testmesh_tri_x=1.3_y=0.2',
        'tri_recouv_bench1',
        'dilatebench1_rect2',
        'maillage_recouvrement_bench1_rect4',
        'bench1_maillage_recouvrement_rect2']

indmin=[0,0,0,0,1,0,1,1,2,2,0,-1,-1,-1,-1,-1,1,1,0,0,1,1,1,2,2,1,1,1,1,0,1,1
        ,1,-1,-1,2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1
        ,-1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,2,1,1,1]

indmax=[2,2,0,0,1,0,1,1,3,3,1,-1,-1,-1,-1,-1,1,5,0,0,1,1,1,3,3,1,1,6,5,5,5,4
        ,4,-1,-1,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,5,1,1
        ,-1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,2,1,4,5]

Admissibility=[True]*len(indmin)

# mesh transform
k=0
i=0
for filename in listmesh:
    if indmin[k]>=0:
        for i in range(indmin[k],indmax[k]+1):
            filenameb=filename+'_'+str(i)
            
            M = es.load('../../mesh_files/pvm/'+filenameb+'.Mesh.pvm')
            M.plotmesh_light()
            # Admissibility of the mesh
            try:
                E=vf4.VF4(M)
            except ValueError:
                Admissibility[k]=False
#            # png 
            namesave='../../mesh_files/pvm/'+filenameb+'.png'
            plt.savefig(namesave)
            plt.close('all')
            i+=1
    else:
         M = es.load('../../mesh_files/pvm/'+filename+'.Mesh.pvm')
         M.plotmesh_light()
         # Admissibility of the mesh
         try:
                E=vf4.VF4(M)
         except ValueError:
                Admissibility[k]=False
         #png
         namesave='../../mesh_files/pvm/'+filename+'.png'
         plt.savefig(namesave)
         plt.close('all')
         i+=1
    k+=1
   

    
    
