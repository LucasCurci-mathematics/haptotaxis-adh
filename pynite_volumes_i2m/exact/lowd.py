#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May  9 18:10:19 2020

@author: julien
"""

import numpy as np
import pynite_volumes_i2m.exact.general as gen


T = gen.linear([0.0, 1.0]).asCinf(3)
X = gen.linear([0.0, 0.0, 1.0]).asCinf(3)
Y = gen.linear([0.0, 0.0, 0.0, 1.0]).asCinf(3)

def dt(u):
    return u.d(np.array([1, 0, 0]))

def dx(u):
    return u.d(np.array([0, 1, 0]))

def dy(u):
    return u.d(np.array([0, 0, 1]))

def dtt(u):
    return u.d(np.array([2, 0, 0]))

def dtx(u):
    return u.d(np.array([1, 1, 0]))

def dty(u):
    return u.d(np.array([1, 0, 1]))

def dxx(u):
    return u.d(np.array([0, 2, 0]))

def dxy(u):
    return u.d(np.array([0, 1, 1]))

def dyy(u):
    return u.d(np.array([0, 0, 2]))

def lapsp(u):
    return dxx(u)+dyy(u)

def gradsp(u):
    return gen.CinfArray([dx(u), dy(u)])

def divsp(u):
    u = gen.CinfArray(u)
    return dx(u[0])+dy(u[1])

def curry(u):
    def cut(t):
        def cux(x):
            return u([t, x[0], x[1]])
        return gen.Function(cux)
    return gen.Function(cut)