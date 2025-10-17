#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  9 15:39:26 2021

@author: julien
"""
from pynite_volumes_i2m.mesh import edgestruct as es
import DDFV_basics as ddfv
import DDFV_mesh as ddfvm
import numpy as np
#from Examples_template import *
#import pynite_volumes_i2m.exact.lowd as ld
import pynite_volumes_i2m.exact.general as gen
import pynite_volumes_i2m.exact.general2 as gen2
import timeit

sig = 0.3

M = es.load('../../mesh_files/pvm/rect2_4.Mesh.pvm')

M = ddfvm.DDFV(M, 'barycenter')
Tmax=0.2
dt=0.05
tps = np.arange(0, Tmax, dt)
Nt = len(tps)

gen1 = '''
T, X, Y = gen.nvars(3)
Ue = gen.exp@[-(X-T-0.5)*(X-T-0.5)*(1/sig**2)-(Y-T-0.5)*(Y-T-0.5)*(1/sig**2)]
ue = Ue.curry()
def source(t):
    return gen.laplacian(ue(t))
uexa = M.discretize(source(tps[0]))
'''

t1 = timeit.timeit(gen1, globals=globals(), number=1)
print(t1)

# direct = '''
# x = np.concatenate((M.centres[:, 0], M.vert[:, 0], M.xs_b[:, 0]))
# y = np.concatenate((M.centres[:, 1], M.vert[:, 1], M.xs_b[:, 1]))
# udir = np.exp(-(x-tps[0]-0.5)**2/sig**2-(y-tps[0]-0.5)**2/sig**2)
# '''
# print(timeit.timeit(direct, globals=globals(), number=5))


withgen2 = '''
Ue2 = gen2.parse('exp(-(x-t-0.5)**2/sig**2-(y-t-0.5)**2/sig**2)')
source2 = gen2.laplacian(Ue2, 'x', 'y')
def s(t):
    def ft(x):
        return eval(gen2.ev(source2, t='t', x="x[...,0]", y="x[..., 1]"))
    return ft
ugen2 = M.discretize(s(tps[0]))
'''

t2 = timeit.timeit(withgen2, globals=globals(), number=1)
print(t2)