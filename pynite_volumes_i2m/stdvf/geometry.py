#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 28 16:08:09 2020

@author: julien
"""
import numpy as np


def turn(u):
    """Rotate a 2D vector of pi/2 in the direct sense"""
    if u.ndim == 1:
        return np.array([-u[1], u[0]])
    else:
        return np.stack((-u[:, 1], u[:, 0]), axis=1)


def wedge(u, v):
    """Compute the wedge product of two 2D vectors"""
    if u.ndim > 1:
        return u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
    else:
        return u[0]*v[1]-u[1]*v[0]


def multscalar(u, v):
    """Compute the scalar product of two 2D vectors. Work line by line for two
    arrays of shape (n, 2).


    u can also be of shape (m, n, 2) while v is (n, 2), in this case the result
    will be of shape (m, n)
    """
    if u.ndim == 1:
        return u[0]*v[0]+u[1]*v[1]
    else:
        return np.einsum('...jk,jk->...j', u, v)
    
def multmatvect(A, v):
    """Compute the matrix product of a matrix A and a vector v. Work line by line for two
    arrays of shape (m,n,n) and (m, n), the result be of shape (m, n)
    """
   
   
    if v.ndim==1:
        return A.dot(v)
    else :
         z=0.0*v
         for i in range(np.shape(v)[0]):
            z[i,:]=A[i,:,:].dot(v[i,:])
         return z   


def triarea(a, b, c):
    """Compute the area of a triangle given by three vertices"""
    return 0.5*abs(wedge(b-a, c-a))
