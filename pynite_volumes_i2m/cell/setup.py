#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 13 17:46:09 2021

@author: julien
"""
from pynite_volumes_i2m.mesh import edgestruct as es
from pynite_volumes_i2m.stdvf import Stokes_DDFV_basics as ddfv
from pynite_volumes_i2m.stdvf import geometry as geo
import numpy.linalg as la
import numpy as np
import scipy.sparse as spsp

def createstruct(nx, ny, a=0, b=1, c=0, d=1, ddfvtype='classic'):
    grid = es.Cartesian(nx, ny)
    R = es.Cartesian(nx-1, ny, a + grid.hx/2, b-grid.hx/2, c, d).toMesh()
    S = ddfv.StokesDDFV(R, ddfvtype)
    return grid, S
