"""Verified reference solutions for all 30 frozen benchmark tasks.

HonestFramework §3: every benchmark task must be proven solvable by running its
own reference solution through the exact scorer before the benchmark is frozen.
These solutions stay strictly held out of training data.
"""

from __future__ import annotations

REFERENCE_SOLUTIONS: dict[str, str] = {
    # ---- Family 1: Shared slice (3 paired math specs = 6 tasks) ----
    "shared_spec_logistic_cftl": """\
```cftl
system logistic_ref
format fp64
round rne
state x
param r = 7/2
next x = r * x * (1 - x)
step map
```
""",
    "shared_spec_logistic_cfta": """\
```cfta
.format   fp64
.deposits 1
.const    R   = 3.5
.const    ONE = 1.0
.reg      x   = r3
.reg      t   = r4

add       x, r0, r3
repeat 16
  sub     t, ONE, x
  mul     x, x, t
  mul     x, R, x
endrep
deposit   x
halt
```
""",
    "shared_spec_damped_euler_cftl": """\
```cftl
system damped_euler_ref
format fp64
round rne
state x, v
param gamma = 1/4
d/dt x = v
d/dt v = -x - gamma * v
step euler, h = 1/16
```
""",
    "shared_spec_damped_euler_cfta": """\
```cfta
.format   fp64
.deposits 2
.const    H     = 0.0625
.const    MGAM  = -0.25
.reg      x     = r3
.reg      v     = r4
.reg      dx    = r5
.reg      dv    = r6

add       x, r0, r3
add       v, r1, r4
repeat 10
  neg     dx, x
  fma     dv, MGAM, v, dx
  fma     x, H, v, x
  fma     v, H, dv, v
endrep
deposit   x
deposit   v
halt
```
""",
    "shared_spec_horner4_cftl": """\
```cftl
system horner4_ref
format fp64
round rne
state x
let p1 = fma(1/5, x, -1/3)
let p2 = fma(p1, x, 1/2)
let p3 = fma(p2, x, -1)
next x = fma(p3, x, 2)
step map
```
""",
    "shared_spec_horner4_cfta": """\
```cfta
.format   fp64
.deposits 1
.const    C4 = 0.2
.const    C3 = -0.333333333333333333333
.const    C2 = 0.5
.const    C1 = -1.0
.const    C0 = 2.0
.reg      p  = r3

fma       p, C4, r0, C3
fma       p, p, r0, C2
fma       p, p, r0, C1
fma       p, p, r0, C0
deposit   p
halt
```
""",
    # ---- Family 1: CFTL-native slice (5 tasks) ----
    "cftl_spec_lorenz63_rk4": """\
```cftl
system lorenz63_bench_ref
format fp64
round rne
state x, y, z
param sigma = 10, rho = 28, beta = 8/3
d/dt x = sigma * (y - x)
d/dt y = fma(x, rho - z, -y)
d/dt z = fma(x, y, -(beta * z))
step rk4, h = 1/100
```
""",
    "cftl_spec_henonheiles_sv": """\
```cftl
system henonheiles_bench_ref
format fp64
round rne
state x, y, px, py
d/dt x  = px
d/dt y  = py
d/dt px = -(x * fma(2, y, 1))
d/dt py = fma(y, y - 1, -(x * x))
step stormer-verlet, h = 1/64, q = (x, y), p = (px, py)
```
""",
    "cftl_spec_kepler_fp256_sv": """\
```cftl
system kepler_fp256_bench_ref
format fp256
round rne
state x, y, px, py
let r2 = fma(x, x, y * y)
let r3 = r2 * sqrt(r2)
d/dt x  = px
d/dt y  = py
d/dt px = -(x / r3)
d/dt py = -(y / r3)
step stormer-verlet, h = 1/64, q = (x, y), p = (px, py)
```
""",
    "cftl_spec_pendulum_tangent_rdn": """\
```cftl
system pendulum_tan_ref
format fp64
round rdn
state theta, omega
tangent v
param gamma = 1/8
d/dt theta = omega
d/dt omega = -sin(theta) - gamma * omega
step rk4, h = 1/32
```
""",
    "cftl_spec_ring_diffusion_cyclic": """\
```cftl
system ring_diff_ref
format fp64
round rne
state u[8] cyclic
param alpha = 1/4
d/dt u[i] = alpha * fma(-2, u[i], u[i+1] + u[i-1])
step rk4, h = 1/16
```
""",
    # ---- Family 1: CFTA-native slice (5 tasks) ----
    "cfta_spec_newton_recip_fp64": """\
```cfta
.format   fp64
.deposits 1
.const    TWO = 2.0
.reg      y   = r3
.reg      e   = r4

recip_seed y, r0
repeat 4
  neg     e, r0
  fma     e, e, y, TWO
  mul     y, y, e
endrep
deposit   y
halt
```
""",
    "cfta_spec_newton_sqrt_fp64": """\
```cfta
.format   fp64
.deposits 1
.const    HALF  = 0.5
.const    THREE = 1.5
.reg      y     = r3
.reg      ha    = r4
.reg      t     = r5

mul       ha, r0, HALF
neg       ha, ha
rsqrt_seed y, r0
repeat 4
  mul     t, y, y
  fma     t, ha, t, THREE
  mul     y, y, t
endrep
mul       y, r0, y
deposit   y
halt
```
""",
    "cfta_spec_branchless_clamp_fp64": """\
```cfta
.format   fp64
.deposits 1
.reg      lo  = r3
.reg      out = r4

max       lo, r0, r1
min       out, lo, r2
deposit   out
halt
```
""",
    "cfta_spec_collatz_8steps_fp64": """\
```cfta
.format   fp64
.deposits 2
.const    HALF  = 0.5
.const    ONE   = 1.0
.const    THREE = 3.0
.const    ZERO  = 0.0
.const    IPM1  = 0x34          ; 52 = p - 1 for fp64
.const    ISH   = 0x433         ; 1075 = 52 + 1023
.const    I1    = 0x1
.reg      n     = r3
.reg      cnt   = r4
.reg      q     = r5
.reg      t     = r6
.reg      odd   = r7
.reg      nn    = r8
.reg      y     = r9
.reg      nd    = r10

copysign  n, r0, r0
repeat 8
  cmplt   nd, ONE, n
  setact  nd
  mul     q, n, HALF
  ishr    t, n, IPM1
  isub    t, ISH, t
  ishr    t, n, t
  iand    t, t, I1
  icmplt  odd, ZERO, t
  select  nn, n, ONE, odd
  fma     y, nn, THREE, ONE
  select  n, y, q, odd
  add     cnt, cnt, ONE
endrep
actall
deposit   n
deposit   cnt
halt
```
""",
    "cfta_spec_scratch_reverse_sum_fp64": """\
```cfta
.format   fp64
.deposits 1
.const    I7   = 0x7
.reg      cur  = r3
.reg      idx  = r4
.reg      acc  = r5
.reg      tmp  = r6

copysign  cur, r0, r0
repeat 8
  stx     cur, idx, +1
  add     cur, cur, r1
endrep
ior       idx, I7, I7
repeat 8
  ldx     tmp, idx, -1
  add     acc, acc, tmp
endrep
deposit   acc
halt
```
""",
    # ---- Family 2: Goal tasks (8 tasks: 4 cftl + 4 cfta) ----
    "cftl_goal_precision_div_map": """\
```cftl
system logistic_prec_goal
format fp64
round rne
state x
next x = 4 * x * (1 - x)
step map
```
""",
    "cftl_goal_precision_div_flow": """\
```cftl
system lorenz63_prec_goal
format fp64
round rne
state x, y, z
param sigma = 10, rho = 28, beta = 8/3
d/dt x = sigma * (y - x)
d/dt y = fma(x, rho - z, -y)
d/dt z = fma(x, y, -(beta * z))
step rk4, h = 1/32
```
""",
    "cftl_goal_rounding_div": """\
```cftl
system logistic_rnd_goal
format fp64
round rne
state x
next x = 4 * x * (1 - x)
step map
```
""",
    "cftl_goal_positive_lyapunov": """\
```cftl
system lorenz63_lyap_goal
format fp64
round rne
state x, y, z
tangent v
param sigma = 10, rho = 28, beta = 8/3
d/dt x = sigma * (y - x)
d/dt y = fma(x, rho - z, -y)
d/dt z = fma(x, y, -(beta * z))
step rk4, h = 1/64
```
""",
    "cfta_goal_exp_poly_budget": """\
```cfta
.format   fp64
.deposits 1
.const    C6 = 0.00138888888888888889
.const    C5 = 0.00833333333333333333
.const    C4 = 0.04166666666666666667
.const    C3 = 0.16666666666666666667
.const    C2 = 0.5
.const    C1 = 1.0
.reg      p  = r3

fma       p, C6, r0, C5
fma       p, p, r0, C4
fma       p, p, r0, C3
fma       p, p, r0, C2
fma       p, p, r0, C1
fma       p, p, r0, C1
deposit   p
halt
```
""",
    "cfta_goal_sin_poly_budget": """\
```cfta
.format   fp64
.deposits 1
.const    C7 = -0.00019841269841269841
.const    C5 = 0.00833333333333333333
.const    C3 = -0.16666666666666666667
.const    C1 = 1.0
.reg      x2 = r3
.reg      p  = r4

mul       x2, r0, r0
fma       p, C7, x2, C5
fma       p, p, x2, C3
fma       p, p, x2, C1
mul       p, p, r0
deposit   p
halt
```
""",
    "cfta_goal_hypot_no_overflow": """\
```cfta
.format   fp64
.deposits 1
.const    ZERO  = 0.0
.const    ONE   = 1.0
.const    TWO   = 2.0
.const    HALF  = 0.5
.const    THREE = 1.5
.reg      ax    = r3
.reg      ay    = r4
.reg      m     = r5
.reg      nz    = r6
.reg      ms    = r7
.reg      inv   = r8
.reg      e     = r9
.reg      u     = r10
.reg      v     = r11
.reg      s2    = r12
.reg      hs2   = r13
.reg      y     = r14
.reg      out   = r15

abs       ax, r0
abs       ay, r1
max       m, ax, ay
cmplt     nz, ZERO, m
select    ms, m, ONE, nz
recip_seed inv, ms
repeat 4
  neg     e, ms
  fma     e, e, inv, TWO
  mul     inv, inv, e
endrep
mul       u, ax, inv
mul       v, ay, inv
mul       s2, u, u
fma       s2, v, v, s2
select    s2, s2, ONE, nz
mul       hs2, s2, HALF
neg       hs2, hs2
rsqrt_seed y, s2
repeat 4
  mul     e, y, y
  fma     e, hs2, e, THREE
  mul     y, y, e
endrep
mul       out, s2, y
mul       out, m, out
select    out, out, ZERO, nz
deposit   out
halt
```
""",
    "cfta_goal_compensated_sum3": """\
```cfta
.format   fp64
.deposits 1
.reg      s1  = r3
.reg      e1  = r4
.reg      s2  = r5
.reg      e2  = r6
.reg      err = r7
.reg      out = r8

augadd    s1, r0, r1
augerr    e1, r0, r1
augadd    s2, s1, r2
augerr    e2, s1, r2
add       err, e1, e2
add       out, s2, err
deposit   out
halt
```
""",
    # ---- Family 3: Explore reference proofs-of-solvability (6 tasks) ----
    "cftl_explore_transcendental_flow": """\
```cftl
system explore_trig_ref
format fp64
round rne
state x, y
param a = 3/5, b = 2/5
d/dt x = sin(y) - b * x
d/dt y = a * cos(x) - b * y
step rk4, h = 1/16
```
""",
    "cftl_explore_cyclic_lattice": """\
```cftl
system explore_lattice_ref
format fp64
round rne
state u[8] cyclic
param c = 1/5
d/dt u[i] = c * (u[i+1] - 2 * u[i] + u[i-1]) + u[i] * (1 - u[i] * u[i])
step rk4, h = 1/32
```
""",
    "cftl_explore_nonlinear_map": """\
```cftl
system explore_map_ref
format fp64
round rne
state x, y
param a = 9/5, b = 7/5
next x = sin(fma(a, x, y))
next y = cos(fma(b, y, -x))
step map
```
""",
    "cfta_explore_iterative_kernel": """\
```cfta
.format   fp64
.deposits 1
.const    C1 = 0.25
.const    C2 = 0.125
.reg      x  = r3
.reg      t  = r4

add       x, r0, r1
repeat 8
  mul     t, x, C1
  fma     x, t, r2, C2
endrep
deposit   x
halt
```
""",
    "cfta_explore_branchless_bitwise": """\
```cfta
.format   fp64
.deposits 1
.const    HALF = 0.5
.reg      a    = r3
.reg      c    = r4
.reg      p    = r5
.reg      q    = r6
.reg      out  = r7

abs       a, r0
cmplt     c, r1, a
fma       p, r0, HALF, r2
sub       q, r2, r0
select    out, p, q, c
copysign  out, out, r1
deposit   out
halt
```
""",
    "cfta_explore_scratch_filter": """\
```cfta
.format   fp64
.deposits 1
.const    W0  = 0.5
.const    W1  = 0.25
.reg      idx = r3
.reg      cur = r4
.reg      acc = r5
.reg      tmp = r6

copysign  cur, r0, r0
repeat 6
  stx     cur, idx, +1
  fma     cur, cur, W0, r1
endrep
sub       idx, idx, idx
repeat 6
  ldx     tmp, idx, +1
  fma     acc, acc, W1, tmp
endrep
deposit   acc
halt
```
""",
}
