#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May  9 18:07:33 2020

@author: julien
"""

sep = {'[', '(', ','}
ops = {'+', '-', '*', '/', 'neg'}
ws = {' ', '\t', '\n'}


class Expr():
    def __init__(self, t, **attrs):
        self.type = t
        for k, v in attrs.items():
            setattr(self, k, v)

    def printtree(self, start=0):
        s = ''
        if self.type == 'empty':
            s = 'empty'
        elif self.type in {'int', 'float'}:
            s += self.type+'('+str(self.value)+')'
        else:
            s += self.type+'('+self.name+')'
        if not hasattr(self, 'children'):
            return s
        else:
            ch = self.children.copy()
            while ch:
                sc = ch.pop().printtree(start+1)
                s += '\n'+(start+1)*'\t'+sc
            return s

    def __str__(self):
        if self.type == 'empty':
            return ''
        if self.type == 'atom':
            return self.name
        if self.type in {'int', 'float'}:
            return str(self.value)
        if self.type == 'op':
            if self.name in {'+', '-', '*', '/', '**'}:
                return ('(' + self.children[-1].__str__()
                        + self.name + self.children[0].__str__() + ')')
            else:
                return ('(-' + self.children[0].__str__()+')')
        if self.type == 'function':
            return self.name + '(' + self.children[0].__str__() + ')'

    def __add__(self, other):
        try:
            o = toExpr(other)
        except TypeError:
            return NotImplemented
        if self.type == 'empty':
            return o
        if o.type == 'empty':
            return self
        return Expr('op', name='+', children=[o, self])

    def __radd__(self, other):
        try:
            o = toExpr(other)
        except TypeError:
            return NotImplemented
        if self.type == 'empty':
            return o
        if o.type == 'empty':
            return self
        return Expr('op', name='+', children=[self, o])

    def __mul__(self, other):
        try:
            o = toExpr(other)
        except TypeError:
            return NotImplemented
        if self.type == 'empty':
            return o
        if o.type == 'empty':
            return self
        return Expr('op', name='*', children=[o, self])

    def __rmul__(self, other):
        try:
            o = toExpr(other)
        except TypeError:
            return NotImplemented
        if self.type == 'empty':
            return o
        if o.type == 'empty':
            return self
        return Expr('op', name='*', children=[self, o])

    def __neg__(self):
        if self.type == 'empty':
            return self
        return Expr('op', name='neg', children=[self])

    def __sub__(self, other):
        try:
            o = toExpr(other)
        except TypeError:
            return NotImplemented
        if self.type == 'empty':
            return o
        if o.type == 'empty':
            return self
        return Expr('op', name='-', children=[o, self])

    def __rsub__(self, other):
        try:
            o = toExpr(other)
        except TypeError:
            return NotImplemented
        if self.type == 'empty':
            return other
        if o.type == 'empty':
            return self
        return Expr('op', name='-', children=[self, o])

    def __truediv__(self, other):
        try:
            o = toExpr(other)
        except TypeError:
            return NotImplemented
        if self.type == 'empty':
            return o
        if o.type == 'empty':
            return self
        return Expr('op', name='/', children=[o, self])

    def __rtruediv__(self, other):
        try:
            o = toExpr(other)
        except TypeError:
            return NotImplemented
        if self.type == 'empty':
            return o
        if o.type == 'empty':
            return self
        return Expr('op', name='/', children=[self, o])

    def __pow__(self, other):
        try:
            o = toExpr(other)
        except TypeError:
            return NotImplemented
        if self.type == 'empty':
            return o
        return Expr('op', name='**', children=[o, self])

    def __rpow__(self, other):
        try:
            o = toExpr(other)
        except TypeError:
            return NotImplemented
        if self.type == 'empty':
            return o
        return Expr('op', name='**', children=[self, o])

    def __eq__(self, other):
        return str(self) == str(other)

    def __ne__(self, other):
        return str(self) != str(other)

    def _simplify(self):
        if self.type in {'empty', 'atom', 'int', 'float'}:
            return self
        if self.type == 'function':
            return Expr('function', name=self.name,
                        children=[c._simplify() for c in self.children])
        if self.name == '*':
            v, u = self.children
            if ((u.type in {'int', 'float'} and u.value == 0)
                    or (v.type in {'int', float} and v.value == 0)):
                return ZERO
            if u.type in {'int', 'float'} and u.value == 1:
                return v._simplify()
            if v.type in {'int', 'float'} and v.value == 1:
                return u._simplify()
        if self.name == '/':
            v, u = self.children
            if u.type in {'int', 'float'} and u.value == 0:
                return ZERO
            if v.type in {'int', 'float'} and v.value == 1:
                return u._simplify()
        if self.name == '+':
            v, u = self.children
            if u.type in {'int', 'float'} and u.value == 0:
                return v._simplify()
            if v.type in {'int', 'float'} and v.value == 0:
                return u._simplify()
        if self.name == '-':
            v, u = self.children
            if u.type in {'int', 'float'} and u.value == 0:
                return (-v)._simplify()
            if v.type in {'int', 'float'} and v.value == 0:
                return u._simplify()
        if self.name == 'neg':
            u = self.children[0]
            if u.type in {'int', 'float'} and u.value == 0:
                return ZERO
        if self.name == '**':
            n, u = self.children
            if n.type in {'int', 'float'} and n.value == 1:
                return u._simplify()
        return Expr('op', name=self.name,
                    children=[c._simplify() for c in self.children])

    def simplify(self):
        snp1 = self._simplify()
        sn = self
        while snp1 != sn:
            sn = snp1
            snp1 = sn._simplify()
        return sn

    def __call__(self, e):
        if (self.type != 'function'):
            raise TypeError('Cannot compose (call) an expression which'
                            + 'is not a function')
        else:
            if not hasattr(self, 'children') or (not self.children):
                return Expr('function', name=self.name,
                            children=[e])
            else:
                raise ValueError('Expression is not a pure function, it '
                                 'cannot be compose (call)')


ZERO = Expr('int', value=0)
ONE = Expr('int', value=1)

exp = Expr('function', name='exp')
log = Expr('function', name='log')
cos = Expr('function', name='cos')
sin = Expr('function', name='sin')
tan = Expr('function', name='tan')
cotan = Expr('function', name='cotan')
cosh = Expr('function', name='cosh')
sinh = Expr('function', name='sinh')
tanh = Expr('function', name='tanh')
cotanh = Expr('function', name='cotanh')
sqrt = Expr('function', name='sqrt')
abs = Expr('function', name='abs')


def _diff(expr, var):
    if expr.type == 'empty':
        return expr
    if expr.type in {'int', 'float'}:
        return ZERO
    if expr.type == 'atom':
        if expr.name == var:
            return ONE
        else:
            return ZERO
    if expr.type == 'op':
        if expr.name in {'+', '-', 'neg'}:
            return Expr('op', name=expr.name,
                        children=[_diff(c, var) for c in expr.children]).simplify()
        if expr.name == '*':
            v, u = expr.children
            return (_diff(u, var)*v+u*_diff(v, var)).simplify()
        if expr.name == '/':
            v, u = expr.children
            return (_diff(u, var)/v-u*_diff(v, var)/v**2).simplify()
        if expr.name == '**':
            n, u = expr.children
            if n.type == 'int':
                return ((n.value)*_diff(u, var)*u**(n.value-1)).simplify()
            else:
                return ((_diff(n, var)*Expr('function',
                                            name='log', children=[u])
                         + n*_diff(u, var)/u)*(u**n)).simplify()
    if expr.name == 'exp':
        u = expr.children[0]
        return ((_diff(u, var))*expr).simplify()
    if expr.name == 'log':
        u = expr.children[0]
        return ((_diff(u, var))/u).simplify()
    if expr.name == 'cos':
        u = expr.children[0]
        return ((_diff(u, var))*(-Expr('function', name='sin',
                                       children=[u.simplify()]))).simplify()
    if expr.name == 'sin':
        u = expr.children[0]
        return ((_diff(u, var))*(Expr('function', name='cos',
                                      children=[u.simplify()]))).simplify()
    if expr.name == 'tan':
        u = expr.children[0]
        return ((_diff(u, var))*(1/Expr('function', name='cos',
                                        children=[u.simplify()])**2)).simplify()
    if expr.name == 'cotan':
        u = expr.children[0]
        return ((_diff(u, var))*(-1/Expr('function', name='sin',
                                         children=[u.simplify()])**2)).simplify()
    if expr.name == 'cosh':
        u = expr.children[0]
        return ((_diff(u, var))*(Expr('function', name='sinh',
                                      children=[u.simplify()]))).simplify()
    if expr.name == 'sinh':
        u = expr.children[0]
        return ((_diff(u, var))*(Expr('function', name='cosh',
                                      children=[u.simplify()]))).simplify()
    if expr.name == 'tanh':
        u = expr.children[0]
        return ((_diff(u, var))*(1/Expr('function', name='cosh',
                                        children=[u.simplify()])**2)).simplify()
    if expr.name == 'cotanh':
        u = expr.children[0]
        return ((_diff(u, var))*(-1/Expr('function', name='sinh',
                                         children=[u.simplify()])**2)).simplify()
    if expr.name == 'sqrt':
        u = expr.children[0]
        return ((_diff(u, var))*(1/(2*Expr('function', name='sqrt',
                                           children=[u.simplify()])))).simplify()
    else:
        if not expr.children:
            return Expr('function', name='d'+expr.name+'/d'+var)
        else:
            u = expr.children[0]
            return ((_diff(u, var))*Expr('function',
                                         name='d'+expr.name+'/d'+var,
                                         children=[u.simplify()])).simplify()

def varname(x):
    if isinstance(x, Expr):
        if x.type == 'atom':
            return x.name
        else:
            raise TypeError('Expression ' + str(x) + ' is not atomic')
    elif isinstance(x, str):
        return x
    else:
        raise TypeError('Argument should be str or Expr but is '
                        + str(type(x)))


def diff(expr, *args):
    x, *q = args
    if q:
        q = args
    else:
        n = 1
        q = [x, n]
    r = expr
    while q:
        x, n, *q = q
        try:
            x = varname(x)
        except TypeError as varerror:
            raise TypeError('Could not differentiate with respect to '
                            + str(x)) from varerror
        for i in range(n):
            r = _diff(r, x)
    return r


def laplacian(expr, *args):
    r = Expr('empty')
    while args:
        x, *args = args
        try:
            x = varname(x)
        except TypeError as varerror:
            raise TypeError('Could not differentiate with respect to '
                            + str(x)) from varerror
        r += diff(expr, x, 2)
    return r


def gradient(expr, *args):
    r = []
    while args:
        x, *args = args
        try:
            x = varname(x)
        except TypeError as varerror:
            raise TypeError('Could not differentiate with respect to '
                            + str(x)) from varerror
        r.append(diff(expr, x))
    return r


def ev(expr, **where):
    if expr.type == 'end':
        return 0
    if expr.type == 'atom':
        if expr.name in where.keys():
            return where[expr.name]
        else:
            return expr.name
    if expr.type in {'int', 'float'}:
        return str(expr.value)
    if expr.type == 'op':
        if expr.name in {'+', '-', '*', '/', '**'}:
            return ('(' + ev(expr.children[-1], **where)
                    + expr.name + ev(expr.children[0], **where) + ')')
        else:
            return ('(-' + ev(expr.children[0], **where)+')')
    if expr.type == 'function':
        return ('np.' + expr.name + '(' + ev(expr.children[0], **where)
                + ')')


def toExpr(other):
    if isinstance(other, int):
        o = Expr('int', value=other)
    elif isinstance(other, float):
        o = Expr('float', value=other)
    elif isinstance(other, Expr):
        o = other
    else:
        raise TypeError("toExpr operates on int, float or Expr only")
    return o


def closematch(s):
    if s == '(':
        return ')'
    if s == '[':
        return ']'


def trimpar(expr):
    L = len(expr)

    def hasextrapar(e):
        m = len(e)
        if e[0] != '(':
            return False
        lvl = 1
        for j in range(1, m):
            if e[j] == '(':
                lvl += 1
            if e[j] == ')':
                lvl -= 1
            if lvl == 0:
                break
        return j == m-1
    m = 0
    while hasextrapar(expr[m:L-m]):
        m += 1
    return expr[m:L-m]


def get_priority(op):
    if op in {'+', '-'}:
        return 1
    if op in {'*', '/'}:
        return 2
    if op == '^':
        return 3


def prioritize(expr):
    def update(im, ip):
        nonlocal n
        n += 2
        nonlocal expr
        expr = expr[:im+1] + '(' + expr[im+1:ip] + ')' + expr[ip:]

    def findblockbound(i0, n, p, left):
        if left:
            mov = -1
            uplvl = ')'
            downlvl = '('

            def test(i):
                return i >= 0
        else:
            mov = 1
            uplvl = '('
            downlvl = ')'

            def test(i):
                return i < n
        j = i0
        lvl = 0
        while test(j) and (expr[j] not in ops
                           or get_priority(expr[j]) >= p
                           or lvl > 0):
            if expr[j] == downlvl and lvl == 0:
                break
            elif expr[j] == downlvl:
                lvl -= 1
            elif expr[j] == uplvl:
                lvl += 1
            j = j + mov
        return j

    n = len(expr)
    i = 0
    while i < n:
        if expr[i] not in ops or expr[i] == '+':
            i += 1
            continue
        if expr[i] == '-':
            if i == 0 or expr[i-1] == '(':
                ip = findblockbound(i+1, n, 2, False)
                update(i-1, ip)
                i += 2
                continue
            else:
                i += 1
                continue
        if expr[i] == '*' and expr[i+1] == '*':
            im = findblockbound(i-1, n, 3, True)
            ip = findblockbound(i+2, n, 3, False)
            update(im, ip)
            i += 3
            continue
        p = get_priority(expr[i])
        im = findblockbound(i-1, n, p, True)
        ip = findblockbound(i+1, n, p, False)
        update(im, ip)
        i += 2
    return trimpar(expr)


def _parse(expr):
    n = len(expr)
    if n == 0:
        return Expr('empty', children=[])
    beg = ''
    i = 0
    while i < n:
        if expr[i] not in sep | ops | ws:
            beg += expr[i]
        if expr[i] == ',':
            return Expr('tuple', children=[_parse(expr[i+1:]),
                                           Expr('atom', name=beg)])
        if expr[i] == '(':
            j = i+1
            inner = ''
            lvl = 1
            while lvl > 0:
                inner += expr[j]
                if expr[j] == '(':
                    lvl += 1
                if expr[j] == ')':
                    lvl -= 1
                j += 1
            middle = _parse(inner[:-1])
            if middle.type == 'empty':
                arg = []
            else:
                arg = [middle]
            ending = _parse(expr[j:])
            if beg != '':
                block = Expr('function', name=beg, children=arg)
            else:
                block = middle
            if ending.type == 'empty':
                return block
            elif ending.name == 'neg':
                ending.name = '-'
            ending.children.append(block)
            return ending
        if expr[i] == '+':
            if beg != '':
                return Expr('op', name='+',
                            children=[_parse(expr[i+1:]),
                                      Expr('atom', name=beg)])
            else:
                return Expr('op', name='+',
                            children=[_parse(expr[i+1:])])
        if expr[i] == '-':
            if beg != '':
                return Expr('op', name='-',
                            children=[_parse(expr[i+1:]),
                                      Expr('atom', name=beg)])
            else:
                return Expr('op', name='neg',
                            children=[_parse(expr[i+1:])])
        if expr[i] == '*':
            if expr[i+1] != '*':
                if beg != '':
                    return Expr('op', name='*',
                                children=[_parse(expr[i+1:]),
                                          Expr('atom', name=beg)])
                else:
                    return Expr('op', name='*',
                                children=[_parse(expr[i+1:])])
            else:
                if beg != '':
                    return Expr('op', name='**',
                                children=[_parse(expr[i+2:]),
                                          Expr('atom', name=beg)])
                else:
                    return Expr('op', name='**',
                                children=[_parse(expr[i+2:])])
        if expr[i] == '/':
            if beg != '':
                return Expr('op', name='/',
                            children=[_parse(expr[i+1:]),
                                      Expr('atom', name=beg)])
            else:
                return Expr('op', name='/',
                            children=[_parse(expr[i+1:])])
        i += 1
    try:
        return Expr('int', value=int(beg))
    except ValueError:
        try:
            return Expr('float', value=float(beg))
        except ValueError:
            return Expr('atom', name=beg)


def parse(expr):
    return _parse(prioritize(expr))
