#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr  8 14:46:06 2020

@author: fhubert
"""

from pynite_volumes_i2m.mesh import edgestruct as es
import DDFV_basics as ddfv
import DDFV_mesh as ddfvm
import scipy.sparse as spsp
import scipy.sparse.linalg as spla
import numpy as np
import matplotlib.pyplot as plt
#from Examples_template import *
#import pynite_volumes_i2m.exact.lowd as ld
from pynite_volumes_i2m.exact import general as gen
import os

DIR=os.getcwd()

plt.close('all')

listmesh=['maillage_bench1_sym_','maillage_bench1_','carre_bench1_','bench1_carre_','bench1_carre_bench1_sym_','bench_carre_bench1_']
indmin=[0,0,0,0,0,0]
indmax=[0,0,2,2,0,2]

plt.figure(1)
k=0
for filename in listmesh:
    if indmin[k]>=0:
        for i in range(indmin[k],indmax[k]+1):
            filenameb='../../mesh_files/pvm/'+filename+str(i)+'.Mesh.pvm'
            filename_sav=DIR+'/../../../../Dropbox/Martin/Draft_on_Overlapping/'+filename+str(i)+'.png'
            M = es.load(filenameb)
        #transformationen DDFVMesh
        #changement eventuel des centres
            M=ddfvm.DDFV(M,'barycenter')
            print(filenameb)
            plt.clf()
            M.plotmesh_primal_dual_diamond()
            plt.savefig(filename_sav)
            plt.pause(0.01)
    else:
         filename_sav=DIR+'/../../../../Dropbox/Martin/Draft_on_Overlapping/'+filename+'.png'
         filenameb='../../mesh_files/pvm/'+filename+'.Mesh.pvm'
         M = es.load(filenameb)
    #transformationen DDFVMesh
    #changement eventuel des centres
         M=ddfvm.DDFV(M,'barycenter')
         print(filenameb)
         plt.clf()
         M.plotmesh_primal_dual_diamond()
         plt.savefig(filename_sav)
         plt.pause(0.01)
    k+=1        

    

  

