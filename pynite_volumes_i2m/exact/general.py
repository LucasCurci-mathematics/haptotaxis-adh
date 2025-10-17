#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May  9 18:07:33 2020

@author: julien
"""
import numpy as np
from scipy.special import binom
from more_itertools import set_partitions


# Class definitions

class Function():
    def __init__(self, f):
        self.f = f

    def __call__(self, x):
        return self.f(x)

    def __add__(self, other):
        if callable(other):
            def s(x):
                return self.f(x)+other(x)
        elif np.isscalar(other):
            def s(x):
                return self.f(x)+other
        else:
            return NotImplemented
        return Function(s)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        if callable(other):
            def m(x):
                return self.f(x)*other(x)
        elif np.isscalar(other):
            def m(x):
                return self.f(x)*other
        else:
            return NotImplemented
        return Function(m)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __sub__(self, other):
        if callable(other):
            def d(x):
                return self.f(x)-other(x)
        elif np.isscalar(other):
            def d(x):
                return self.f(x)-other
        else:
            return NotImplemented
        return Function(d)

    def __rsub__(self, other):
        if callable(other):
            def d(x):
                return other(x)-self.f(x)
        elif np.isscalar(other):
            def d(x):
                return other-self.f(x)
        else:
            return NotImplemented
        return Function(d)

    def __truediv__(self, other):
        if callable(other):
            def q(x):
                return self.f(x)/other(x)
        elif np.isscalar(other):
            if other != 0:
                def q(x):
                    return self.f(x)/other
            else:
                raise ZeroDivisionError
        return Function(q)

    def __rtruediv__(self, other):
        if callable(other):
            def q(x):
                return other(x)/self.f(x)
        elif np.isscalar(other):
            def q(x):
                return other/self.f(x)
        else:
            return NotImplemented
        return Function(q)

    def __neg__(self):
        def n(x):
            return -self.f(x)
        return Function(n)

    def __matmul__(self, other):
        if callable(other):
            def c(x):
                return self(other(x))
            return Function(c)
        elif isinstance(other, list) or isinstance(other, tuple):
            for o in other:
                if not callable(o):
                    return NotImplemented
            else:
                def c(x):
                    X = []
                    for o in other:
                        X.append(o(x))
                    return self.f(*X)
                return c
        else:
            return NotImplemented

    def __pow__(self, n):
        if isinstance(n, int):
            def p(x):
                return self(x)**n
            return Function(p)
        else:
            return NotImplemented

    def __and__(self, other):
        if callable(other):
            def t(x):
                return [self(x), other(x)]
            return Function(t)
        else:
            return NotImplemented


class CinfFunction():
    def __init__(self, D, nv):
        self.Du = D
        self.nvar = nv

    def __call__(self, x):
        return self.asFun()(x)

    def asFun(self):
        return self.Du(np.zeros(self.nvar, dtype='int'))

    def __add__(self, other):
        if isinstance(other, CinfFunction):
            if self.nvar != other.nvar:
                raise ValueError('Functions not defined on the same space')

            def Ds(r):
                return self.Du(np.array(r))+other.Du(np.array(r))
        elif np.isscalar(other):

            def Ds(r):
                r = np.array(r)
                if (r == 0).all():
                    return self.Du(r)+other
                else:
                    return self.Du(r)
        else:
            return NotImplemented
        return CinfFunction(Ds, self.nvar)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        if isinstance(other, CinfFunction):
            if self.nvar != other.nvar:
                raise ValueError('Functions not defined on the same space')

            def Dp(r):
                res = 0
                for k in multiindex(r+1):
                    res += (multinom(r, k)*self.Du(k)*other.Du(r-k))
                return res
        elif np.isscalar(other):
            def Dp(r):
                return other*self.Du(np.array(r))
        else:
            return NotImplemented
        return CinfFunction(Dp, self.nvar)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __sub__(self, other):
        return self.__add__(-other)

    def __rsub__(self, other):
        return (-self).__add__(other)

    def __neg__(self):
        def Dm(r):
            return -self.Du(r)
        return CinfFunction(Dm, self.nvar)

    def d(self, s):
        r = format_diff(s)
        if len(r) > self.nvar:
            q = r[self.nvar:].nonzero()[0]
            if q.size != 0:
                raise ValueError('Trying to differentiate with respect to non'
                                 + ' existent variables: '
                                 + str(r[self.nvar+q]))
            else:
                r = r[:self.nvar]
        else:
            r = np.concatenate((r, np.zeros(self.nvar-len(r), dtype='int')))

        def D(v):
            return self.Du(v+r)
        return CinfFunction(D, self.nvar)

    def __matmul__(self, other):
        other = CinfArray(other)
        if not other.shape:
            oarrival = 1
        else:
            oarrival = len(other)
        if oarrival != self.nvar:
            raise ValueError('Cannot compose left function with'
                             + str(self.nvar) + 'variables with right'
                             + ' function with ' + str(oarrival)
                             + ' components')
        d = self.nvar
        Df = self.d
        g = np.atleast_1d(other)

        def Dc(r):
            if np.sum(r) == 0:
                return self.asFun()@other
            res_tot = 0
            Id = []
            for i in range(other.nvar):
                Id += r[i]*[i]
            for I in set_partitions(Id):
                k = len(I)
                for m in np.ndindex(k*(d,)):
                    res_part = 1
                    for s in range(k):
                        res_part *= g[m[s]].d(I[s]).asFun()
                    res_tot += (Df(m).asFun()@other)*res_part
            return res_tot
        return CinfFunction(Dc, other.nvar)
    
    def curry(self, cut=1):
        if cut > self.nvar:
            raise ValueError('Cannot curryfy function of ' + str(self.nvar)
                             + ' variables with respect to '+ str(cut) 
                             + ' first variable(s)')
        if self.nvar == cut:
            return self
        conc = np.concatenate
        def dext(rb):
            def dextrb(x):
                x = np.atleast_1d(x)
                def doth(re):
                    def dothre(y):
                        y = np.atleast_1d(y)
                        sx = x.shape[:-1]
                        sy = y.shape[:-1]
                        r = np.empty(sx+sy)
                        for k in np.ndindex(sx):
                            for l in np.ndindex(sy):                              
                                r[k+l] = self.Du(conc((rb, re)))(conc((x[k], y[l])))
                        return r
                    return Function(dothre)
                return CinfFunction(doth, self.nvar-cut)
            return Function(dextrb)             
        return CinfFunction(dext, cut)


class CinfArray(np.ndarray):
    def __new__(cls, inarray):
        inarray = np.array(inarray, dtype='object')
        # inarray = np.atleast_1d(inarray)
        obj = np.asarray(inarray).view(cls)
        s = inarray.shape
        n = (inarray[len(s)*(0,)]).nvar
        for k in np.ndindex(s):
            if (inarray[k]).nvar != n:
                raise ValueError('Inconsistent number of variable for ' +
                                 'functions in array')
        obj.nvar = n
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.nvar = getattr(obj, 'nvar', None)

    def __call__(self, x):
        s = self.shape
        x = np.atleast_1d(x)
        if x.shape[-1] != self.nvar:
            raise ValueError('Argument shape mismatch. Last dimension '
                             + 'must be ' + str(self.nvar))
        else:
            xs = x.shape[:-1]
            res = np.empty(xs+s)
        for k in np.ndindex(s):
            res[(...,)+k] = (self[k])(x)
        return res

    def d(self, s):
        sh = self.shape
        A = np.empty(sh, dtype='object')
        for k in np.ndindex(sh):
            A[k] = (self[k]).d(s)
        return CinfArray(A)


class Polynomial():
    def __init__(self, nz):
        nz = np.array(nz)
        if nz.size == 0:
            self.coeffs = np.array(0)
        else:
            self.coeffs = nz

    def trim(self):
        q = np.atleast_1d(self.coeffs).nonzero()
        if self.coeffs.ndim == 0:
            return self
        elif self.coeffs.ndim > 1:
            for i in range(self.coeffs.ndim):
                if (q[i] != 0).any():
                    break
            else:
                i = self.coeffs.ndim
            self.coeffs = np.asarray(self.coeffs[i*(0,)])
        else:
            if q[0].size == 0:
                self.coeffs = np.array(0, dtype=self.coeffs.dtype)
            else:
                d = np.max(q[0])
                self.coeffs = self.coeffs[:d+1]

    def asnvar(self, n):
        if n <= self.coeffs.ndim:
            return self
        else:
            A = self.coeffs
            for i in range(n-self.coeffs.ndim):
                A = np.stack((A,))
            return Polynomial(A)

    def asCinf(self, nvar):
        Q = self.asnvar(nvar)

        def Du(v):
            dvp = Q.d(v)
            return Function(dvp.__call__)
        return CinfFunction(Du, nvar)

    def __call__(self, x):
        x = np.atleast_1d(x)
        self.trim()
        c = self.coeffs
        d = c.ndim
        if d == 0:
            return c.item()*np.ones(x.shape[:-1])
        if x.shape[-1] < d:
            raise ValueError('The argument does not have enough components: it'
                             + ' should have at least ' + str(d)
                             + ' components')
        else:
            y = x[..., :d][..., -1::-1]
        q = np.stack(c.nonzero())
        s = np.lexsort(q)[-1::-1]
        a0 = q[:, s[0]]
        alpha = multiindex(c.shape, a0)
        r = np.zeros(x.shape[:-1]+(d+1,), dtype=x.dtype)
        r[..., 0] = c[tuple(a0)]
        am = next(alpha).copy()
        for a in alpha:
            k = np.max((a - am).nonzero()[0])
            r[..., k+1] = y[..., k]*(np.sum(r[..., :k+2], axis=-1))
            r[..., 1:k+1] = np.zeros(k)
            r[..., 0] = c[tuple(a)]
            am = a.copy()
        return np.sum(r, axis=-1)

    def d(self, s):
        r = format_diff(s)
        c = self.coeffs
        if len(r) > c.ndim:
            return Polynomial(np.array(0, dtype=c.dtype))
        elif len(r) < c.ndim:
            r = np.concatenate((r, np.zeros(c.ndim-len(r), dtype=c.dtype)))
        r = r[-1::-1]
        for i in range(len(r)):
            if r[i] > c.shape[i]-1:
                return Polynomial(np.array(0, dtype=c.dtype))
        dcs = tuple(np.array(c.shape, dtype='int')-r)
        dc = np.zeros(dcs, dtype=c.dtype)
        for k in multiindex(c.shape):
            if (k < r).any():
                continue
            mk = 1
            for s in range(c.ndim):
                mk = mk*np.prod(np.arange(k[s]-r[s]+1, k[s]+1))
            dc[tuple(k-r)] += mk*c[tuple(k)]
        D = Polynomial(dc)
        D.trim()
        return D

    def __repr__(self):
        return 'Polynomial({})'.format(str(self.coeffs))

    def __add__(self, other):
        self.trim()
        if isinstance(other, Polynomial):
            other.trim()
            cs = self.coeffs
            co = other.coeffs
            Cs, Co = coexpand(cs, co)
            p = Polynomial(Cs+Co)
            p.trim()
            return p
        if isinstance(other, CinfFunction):
            if self.coeffs.ndim > other.nvar:
                raise ValueError("Can't add Polynomial"
                                 + " with " + str(self.coeffs.ndim)
                                 + " variables to CinfFunction with "
                                 + str(other.nvar) + " variables")
            sf = self.asCinf(other.nvar)
            return sf + other
        if np.isscalar(other):
            s = Polynomial(self.coeff + other)
            s.trim()
            return s
        else:
            return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self):
        return Polynomial(-self.coeffs)

    def __sub__(self, other):
        return self.__add__(-other)

    def __rsub__(self, other):
        return (-self).__add__(other)

    def __mul__(self, other):
        self.trim()
        if isinstance(other, Polynomial):
            def mul(big, small):
                ne = big.ndim-small.ndim
                for i in range(ne):
                    small = np.expand_dims(small, 0)
                m = np.array(big.shape)+np.array(small.shape)
                cm = np.zeros(tuple(m))
                for k in multiindex(big.shape):
                    for l in multiindex(small.shape):
                        cm[tuple(k+l)] += c[tuple(k)]*d[tuple(l)]
                p = Polynomial(cm)
                p.trim()
                return p
            other.trim()
            c = self.coeffs
            d = other.coeffs
            if c.ndim >= d.ndim:
                return mul(c, d)
            else:
                return mul(d, c)
        if isinstance(other, CinfFunction):
            p = other*self.asCinf(other.nvar)
            return p
        if np.isscalar(other):
            p = Polynomial(other*self.coeffs)
            p.trim()
            return p
        else:
            return NotImplemented

    def __rmul__(self, other):
        return self.__mul(other)

    def __getitem__(self, key):
        try:
            c = self.coeffs[key]
        except IndexError:
            c = np.asscalar(np.array([0], dtype=self.coeffs.dtype))
        return c

    def __setitem__(self, key, value):
        self.coeffs[key] = value

    def __pow__(self, n):
        if n == 0:
            return Polynomial(1)
        if n == 1:
            return self
        if n >= 2:
            self.trim()
            P = self
            P2 = self.__mul__(self)
            Q = 1
            while n > 1:
                if (n % 2) == 0:
                    Q = P2.__mul__(Q)
                    n = n // 2
                else:
                    Q = P.__mul__(Q)
                    n -= 1
            return Q


# Functions used in the classes

def coexpand(c, d):
    def inflate(long, short):
        q = long.ndim-short.ndim
        common = tuple(np.maximum(long.shape[q:], short.shape))
        resl = np.zeros(long.shape[:q]+common)
        ress = np.zeros(long.shape[:q]+common)
        for k in np.ndindex(short.shape):
            ress[q*(0,)+k] = short[k]
        for k in np.ndindex(long.shape):
            resl[k] = long[k]
        return resl, ress

    r = c.shape
    s = d.shape
    if len(s) >= len(r):
        rd, rc = inflate(d, c)
    else:
        rc, rd = inflate(c, d)
    return rc, rd


def multiindex(r, rmax=None):
    r = np.array(r, dtype='int')-1
    if (r != 0).any():
        d = np.max(r.nonzero()[0])
    else:
        d = 0
    if rmax is None:
        rmax = r
    else:
        rmax = np.array(rmax, dtype='int')
    q = rmax.copy()
    while (q != 0).any():
        yield q
        for j in range(d):
            if q[j] != 0:
                q[j] -= 1
                break
        else:
            j = d
            if q[d] > 1:
                q[d] -= 1
            else:
                q[d] = 0
                d -= 1
        q[:j] = r[:j]
    yield q


def multinom(r, k):
    C = binom(r, k)
    return np.prod(C)


def format_diff(s):
    if isinstance(s, np.ndarray):
        return np.atleast_1d(s)
    else:
        M = 0
        q = []
        for k in s:
            if k in {'x', 'X'}:
                k = 0
            if k in {'y', 'Y'}:
                k = 1
            if k in {'z', 'Z'}:
                k = 2
            if k in {'t', 'T'}:
                k = 3
            try:
                k = int(k)
            except ValueError:
                raise ValueError('Could not understand derivation with respect'
                                 + ' to ' + str(k) + ' in ' + str(s))
            q.append(k)
            M = max(M, k)
        M += 1
        r = np.zeros(M, dtype='int')
        for k in q:
            r[k] += 1
        return r

# Functions to be used outside

# Affine polynomials

def linear(v):
    v = np.atleast_1d(v)
    d = len(v)-1
    c = np.zeros(d*(2,), dtype=v.dtype)
    c[d*(0,)] = v[0]
    for i in range(d):
        c[(d-i-1)*(0,)+(1,)+i*(0,)] = v[i+1]
    return Polynomial(c)

# Trigonometric functions


sn = Function(np.sin)
cs = Function(np.cos)


def Dtrig(eps):
    def Dcos(r):
        if (r[0] % 4) == (0+3*eps) % 4:
            return sn
        if (r[0] % 4) == (1+3*eps) % 4:
            return cs
        if (r[0] % 4) == (2+3*eps) % 4:
            return -sn
        if (r[0] % 4) == (3+3*eps) % 4:
            return -cs
    return Dcos


sin = CinfFunction(Dtrig(False), 1)
cos = CinfFunction(Dtrig(True), 1)

# Exponential functions

expf = Function(np.exp)

def Dexp(r):
    return expf


exp = CinfFunction(Dexp, 1)


#Hyperbolic functions

#coshf = (1/2) * (expf + (1 / expf))
#
#sinhf = (1/2) * (expf -  (1 / expf) )
#
#tanhf = sinhf / coshf

coshf = Function(np.cosh)
sinhf = Function(np.sinh)
tanhf = Function(np.tanh)

def Dcosh(r):
    if (r[0] % 2) == 0:
        return coshf
    else:        
        return sinhf


def Dsinh(r):
    if (r[0] % 2) == 0:
        return sinhf
    else:
        return coshf
        
def Dtanh(r):
    if r[0] == 0:
        return tanhf
    elif r[0] == 1:
        return 1 - tanhf*tanhf
    elif r[0] == 2:
        return -2*tanhf * (1 - tanhf*tanhf)
    else:
        raise ValueError("Can't derive tanh more than 2 times")
        

cosh = CinfFunction(Dcosh,1)

sinh = CinfFunction(Dsinh,1)

tanh = CinfFunction(Dtanh,1)


# Abs function
abs = Function(np.abs)


#identity function
Id = Function(lambda x:x)


# Logarithm

def Dlog(r):
    if r[0] == 0:
        return Function(np.log)
    else:
        def drlog(x):
            return (-1)**(r[0]-1)*np.prod(np.arange(1, r[0]))/x**r[0]
        return Function(drlog)


log = CinfFunction(Dlog, 1)

# Square root


def Dsqrt(r):
    if r[0] == 0:
        return Function(np.sqrt)
    else:
        def drsqrt(x):
            return np.prod(1/2-np.arange(r[0]))*x**(1/2-r[0])
        return Function(drsqrt)


sqrt = CinfFunction(Dsqrt, 1)

# Variables

def nvars(n):
    X = []
    k = 0
    c = [0.0, 1.0]
    while k<n:
        X.append(linear(c).asCinf(n))
        c = [0.0] + c
        k += 1
    return tuple(X)


# Differential operators

# Gradient


def gradient(f):
    f = CinfArray(f)
    d = f.nvar
    s = f.shape
    v = np.empty((d,)+s, dtype='object')
    for i in range(d):
        for k in np.ndindex(s):
            v[(i,)+k] = f[k].d(np.array(i*(0,)+(1,)+(d-i-1)*(0,), dtype='int'))
    return CinfArray(v)


# Laplacian


def laplacian(f):
    d = f.nvar

    v0 = f.d(np.array((2,)+(d-1)*(0,), dtype='int'))
    for i in range(1, d):
        v0 += f.d(np.array(i*(0,)+(2,)+(d-i-1)*(0,), dtype='int'))
    return v0

# Divergence


def div(f, axis=0):
    f = CinfArray(f)
    d = f.nvar
    s = f.shape
    if s[axis] != d:
        raise ValueError('Cannot take divergence with respect to axis '
                         + str(axis) + ' of size ' + str(s[axis])
                         + ' for a function of ' + str(d) + ' variable(s)')
    d0 = np.empty(s[:axis]+s[axis+1:], dtype='object')
    for k in np.ndindex(s[:axis]):
        for l in np.ndindex(s[axis+1:]):
            d0[k+l] = f[k+(0,)+l].d(np.array((1,)+(d-1)*(0,), dtype='int'))
            for i in range(1, d):
                d0[k+l] += f[k+(i,)+l].d(np.array(i*(0,)+(1,)+(d-i-1)*(0,),
                                                  dtype='int'))
    if not s[:axis]+s[axis+1:]:
        return d0[()]
    else:
        return CinfArray(d0)
