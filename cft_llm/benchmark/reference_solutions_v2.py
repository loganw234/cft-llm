"""Verified reference solutions for all 60 new tasks in benchmark_v2.

Used strictly by `freeze_v2.py` and unit tests to prove every task in
benchmark_v2 is solvable, well-posed, and 0%-leaked against training data.
"""

from __future__ import annotations

REFERENCE_SOLUTIONS_V2: dict[str, str] = {
    # ==================================================================
    # 1. Shared Spec Pairs (12)
    # ==================================================================
    "v2_shared_spec_cubic_map_cftl": """```cftl
system v2_cubic_map
format fp64
round rne
step map
state x
param a = 3/2
param b = 1/2
next x = a * x - b * x * x * x
```""",
    "v2_shared_spec_cubic_map_cfta": """```cfta
.format fp64
.deposits 1
.const A = 1.5
.const NB = -0.5
.reg x = r3
.reg x2 = r4
.reg x3 = r5
.reg ax = r6

add x, r0, r3
repeat 12
  mul x2, x, x
  mul x3, x2, x
  mul ax, A, x
  fma x, NB, x3, ax
endrep
deposit x
halt
```""",
    "v2_shared_spec_sho_euler_cftl": """```cftl
system v2_sho_euler
format fp64
round rne
step euler, h = 1/16
state x, v
param w2 = 9/4
d/dt x = v
d/dt v = -w2 * x
```""",
    "v2_shared_spec_sho_euler_cfta": """```cfta
.format fp64
.deposits 2
.const H = 0.0625
.const NHW2 = -0.140625
.reg x = r3
.reg v = r4
.reg nx = r5

add x, r0, r3
add v, r1, r4
repeat 8
  fma nx, H, v, x
  fma v, NHW2, x, v
  sub x, nx, r7
endrep
deposit x
deposit v
halt
```""",
    "v2_shared_spec_horner5_odd_cftl": """```cftl
system v2_horner5_odd
format fp64
round rne
step map
state x
let x2 = x * x
let p = ((1/7) * x2 - 1/5) * x2 + 3/4
next x = p * x - 1/8
```""",
    "v2_shared_spec_horner5_odd_cfta": """```cfta
.format fp64
.deposits 1
.const C5 = 0.14285714285714285
.const C3 = -0.2
.const C1 = 0.75
.const C0 = -0.125
.reg x2 = r3
.reg acc = r4

mul x2, r0, r0
fma acc, C5, x2, C3
fma acc, acc, x2, C1
fma acc, acc, r0, C0
deposit acc
halt
```""",
    "v2_shared_spec_coupled_rot_cftl": """```cftl
system v2_coupled_rot
format fp64
round rne
step map
state x, y
param c = 7/8
param s = 1/4
next x = c * x - s * y
next y = s * x + c * y
```""",
    "v2_shared_spec_coupled_rot_cfta": """```cfta
.format fp64
.deposits 2
.const C = 0.875
.const S = 0.25
.const NS = -0.25
.reg x = r3
.reg y = r4
.reg t1 = r5
.reg nx = r6
.reg t2 = r7

add x, r0, r3
add y, r1, r4
repeat 10
  mul t1, C, x
  fma nx, NS, y, t1
  mul t2, S, x
  fma y, C, y, t2
  sub x, nx, r8
endrep
deposit x
deposit y
halt
```""",
    "v2_shared_spec_quad_rec_cftl": """```cftl
system v2_quad_rec
format fp64
round rne
step map
state x
param b = 3/4
param c = 1/8
next x = x * x - b * x + c
```""",
    "v2_shared_spec_quad_rec_cfta": """```cfta
.format fp64
.deposits 1
.const NB = -0.75
.const C = 0.125
.reg x = r3
.reg t = r4

add x, r0, r3
repeat 8
  fma t, x, x, C
  fma x, NB, x, t
endrep
deposit x
halt
```""",
    "v2_shared_spec_biquad_step_cftl": """```cftl
system v2_biquad_step
format fp64
round rne
step map
state x, y
param a1 = 3/4
param a2 = 1/8
param b0 = 1/4
next x = a1 * x - a2 * y + b0
next y = x
```""",
    "v2_shared_spec_biquad_step_cfta": """```cfta
.format fp64
.deposits 2
.const A1 = 0.75
.const NA2 = -0.125
.const B0 = 0.25
.reg x = r3
.reg y = r4
.reg nx = r5

add x, r0, r3
add y, r1, r4
repeat 8
  fma nx, A1, x, B0
  fma nx, NA2, y, nx
  sub y, x, r6
  sub x, nx, r6
endrep
deposit x
deposit y
halt
```""",

    # ==================================================================
    # 2. CFTL-Native Spec (10)
    # ==================================================================
    "v2_cftl_spec_rossler_rk4": """```cftl
system v2_rossler
format fp64
round rne
step rk4, h = 1/32
state x, y, z
param a = 1/5
param b = 1/5
param c = 57/10
d/dt x = -y - z
d/dt y = x + a * y
d/dt z = b + z * (x - c)
```""",
    "v2_cftl_spec_vanderpol_rk4": """```cftl
system v2_vanderpol
format fp64
round rne
step rk4, h = 1/32
state x, v
param mu = 3/2
d/dt x = v
d/dt v = mu * (1 - x * x) * v - x
```""",
    "v2_cftl_spec_lotka_volterra_rk4": """```cftl
system v2_lotka_volterra
format fp64
round rne
step rk4, h = 1/32
state x, y
param alpha = 3/2
param beta = 1
param gamma = 3/4
param delta = 1/2
d/dt x = alpha * x - beta * x * y
d/dt y = delta * x * y - gamma * y
```""",
    "v2_cftl_spec_duffing_sv_fp128": """```cftl
system v2_duffing_sv_fp128
format fp128
round rne
step stormer-verlet, h = 1/32, q = (q), p = (p)
state q, p
d/dt q = p
d/dt p = q - q * q * q
```""",
    "v2_cftl_spec_toda3_sv": """```cftl
system v2_toda3_sv
format fp64
round rne
step stormer-verlet, h = 1/32, q = (q), p = (p)
state q[3] cyclic, p[3] cyclic
d/dt q[i] = p[i]
d/dt p[i] = exp(q[i-1] - q[i]) - exp(q[i] - q[i+1])
```""",
    "v2_cftl_spec_chen_rk4_fp32": """```cftl
system v2_chen_fp32
format fp32
round rtz
step rk4, h = 1/128
state x, y, z
param a = 35
param b = 3
param c = 28
d/dt x = a * (y - x)
d/dt y = (c - a) * x - x * z + c * y
d/dt z = x * y - b * z
```""",
    "v2_cftl_spec_brusselator_rk4": """```cftl
system v2_brusselator
format fp64
round rne
step rk4, h = 1/32
state x, y
param a = 1
param b = 3
d/dt x = a - (b + 1) * x + x * x * y
d/dt y = b * x - x * x * y
```""",
    "v2_cftl_spec_thomas_rk4": """```cftl
system v2_thomas
format fp64
round rne
step rk4, h = 1/16
state x, y, z
param b = 1/5
d/dt x = sin(y) - b * x
d/dt y = sin(z) - b * y
d/dt z = sin(x) - b * z
```""",
    "v2_cftl_spec_fpu_ring6_sv": """```cftl
system v2_fpu_ring6
format fp64
round rne
step stormer-verlet, h = 1/32, q = (q), p = (p)
state q[6] cyclic, p[6] cyclic
param alpha = 1/4
d/dt q[i] = p[i]
d/dt p[i] = (q[i+1] - q[i]) - (q[i] - q[i-1]) + alpha * ((q[i+1] - q[i]) * (q[i+1] - q[i]) - (q[i] - q[i-1]) * (q[i] - q[i-1]))
```""",
    "v2_cftl_spec_duffing_tangent_rup": """```cftl
system v2_duffing_tangent_rup
format fp64
round rup
step rk4, h = 1/32
state x, y
tangent v
d/dt x = y
d/dt y = -x - (1/2) * x * x * x - (1/8) * y
```""",

    # ==================================================================
    # 3. CFTA-Native Spec (10)
    # ==================================================================
    "v2_cfta_spec_cbrt_fp64": """```cfta
.format fp64
.deposits 1
.const TWO = 2.0
.const THIRD = 0.3333333333333333
.const ONE = 1.0
.reg y = r3
.reg y2 = r4
.reg inv = r5
.reg negy2 = r6
.reg corr = r7
.reg q = r8

add y, ONE, r9
repeat 12
  mul y2, y, y
  neg negy2, y2
  recip_seed inv, y2
  repeat 4
    fma corr, negy2, inv, TWO
    mul inv, inv, corr
  endrep
  mul q, r0, inv
  fma y, TWO, y, q
  mul y, y, THIRD
endrep
deposit y
halt
```""",
    "v2_cfta_spec_quadratic_root_fp64": """```cfta
.format fp64
.deposits 1
.const FOUR = 4.0
.const TWO = 2.0
.const HALF = 0.5
.const ONE_P5 = 1.5
.reg disc = r3
.reg neg4a = r4
.reg s = r5
.reg hs = r6
.reg s2 = r7
.reg t = r8
.reg root = r9
.reg inv2a = r10
.reg twoa = r11
.reg neg2a = r12
.reg num = r13
.reg negb = r14

mul neg4a, FOUR, r0
neg neg4a, neg4a
mul disc, r1, r1
fma disc, neg4a, r2, disc
rsqrt_seed s, disc
mul hs, HALF, disc
neg hs, hs
repeat 4
  mul s2, s, s
  fma t, hs, s2, ONE_P5
  mul s, s, t
endrep
mul root, disc, s
neg negb, r1
add num, negb, root
mul twoa, TWO, r0
neg neg2a, twoa
recip_seed inv2a, twoa
repeat 4
  fma t, neg2a, inv2a, TWO
  mul inv2a, inv2a, t
endrep
mul root, num, inv2a
deposit root
halt
```""",
    "v2_cfta_spec_complex_mul_fp64": """```cfta
.format fp64
.deposits 2
.reg d = r3
.reg re = r4
.reg im = r5
.reg negb = r6
.reg ac = r7
.reg ad = r8

sub d, r0, r1
neg negb, r1
mul ac, r0, r2
fma re, negb, d, ac
mul ad, r0, d
fma im, r1, r2, ad
deposit re
deposit im
halt
```""",
    "v2_cfta_spec_smoothstep_fp64": """```cfta
.format fp64
.deposits 1
.const ZERO = 0.0
.const ONE = 1.0
.const TWO = 2.0
.const THREE = 3.0
.const NTWO = -2.0
.reg dx = r3
.reg span = r4
.reg nspan = r5
.reg inv = r6
.reg corr = r7
.reg t = r8
.reg t2 = r9
.reg poly = r10

sub dx, r0, r1
sub span, r2, r1
neg nspan, span
recip_seed inv, span
repeat 4
  fma corr, nspan, inv, TWO
  mul inv, inv, corr
endrep
mul t, dx, inv
max t, t, ZERO
min t, t, ONE
mul t2, t, t
fma poly, NTWO, t, THREE
mul poly, t2, poly
deposit poly
halt
```""",
    "v2_cfta_spec_twosum3_fp64": """```cfta
.format fp64
.deposits 2
.reg s1 = r3
.reg e1 = r4
.reg s2 = r5
.reg e2 = r6
.reg err = r7
.reg hi = r8
.reg lo = r9

augadd s1, r0, r1
augerr e1, r0, r1
augadd s2, s1, r2
augerr e2, s1, r2
add err, e1, e2
augadd hi, s2, err
augerr lo, s2, err
deposit hi
deposit lo
halt
```""",
    "v2_cfta_spec_agm6_fp64": """```cfta
.format fp64
.deposits 1
.const HALF = 0.5
.const ONE_P5 = 1.5
.reg a = r3
.reg b = r4
.reg na = r5
.reg prod = r6
.reg nhp = r7
.reg s = r8
.reg s2 = r9
.reg corr = r10

add a, r0, r11
add b, r1, r11
repeat 6
  add na, a, b
  mul na, na, HALF
  mul prod, a, b
  mul nhp, HALF, prod
  neg nhp, nhp
  rsqrt_seed s, prod
  repeat 4
    mul s2, s, s
    fma corr, nhp, s2, ONE_P5
    mul s, s, corr
  endrep
  mul b, prod, s
  sub a, na, r11
endrep
deposit a
halt
```""",
    "v2_cfta_spec_chebyshev_t5_fp64": """```cfta
.format fp64
.deposits 1
.const C16 = 16.0
.const NC20 = -20.0
.const C5 = 5.0
.reg x2 = r3
.reg acc = r4

mul x2, r0, r0
fma acc, C16, x2, NC20
fma acc, acc, x2, C5
mul acc, acc, r0
deposit acc
halt
```""",
    "v2_cfta_spec_l2_norm3_fp64": """```cfta
.format fp64
.deposits 1
.const HALF = 0.5
.const ONE_P5 = 1.5
.reg sq = r3
.reg nhs = r4
.reg s = r5
.reg s2 = r6
.reg corr = r7
.reg out = r8

mul sq, r0, r0
fma sq, r1, r1, sq
fma sq, r2, r2, sq
mul nhs, HALF, sq
neg nhs, nhs
rsqrt_seed s, sq
repeat 4
  mul s2, s, s
  fma corr, nhs, s2, ONE_P5
  mul s, s, corr
endrep
mul out, sq, s
deposit out
halt
```""",
    "v2_cfta_spec_scratch_dot4_fp64": """```cfta
.format fp64
.deposits 1
.const ONE = 1.0
.reg idx = r3
.reg v3 = r4
.reg acc = r5
.reg w = r6
.reg val = r7

add v3, r0, r1
stx r0, idx, +1
stx r1, idx, +1
stx r2, idx, +1
stx v3, idx, +1
ixor idx, idx, idx
add w, ONE, r8
repeat 4
  ldx val, idx, +1
  fma acc, w, val, acc
  add w, w, ONE
endrep
deposit acc
halt
```""",
    "v2_cfta_spec_fp128_recip_newton": """```cfta
.format fp128
.deposits 1
.const TWO = 2.0
.reg y = r3
.reg nega = r4
.reg corr = r5

neg nega, r0
recip_seed y, r0
repeat 6
  fma corr, nega, y, TWO
  mul y, y, corr
endrep
deposit y
halt
```""",

    # ==================================================================
    # 4. CFTL-Native Goal (8)
    # ==================================================================
    "v2_cftl_goal_prec_div_map_2d": """```cftl
system v2_goal_prec_map_2d
format fp64
round rne
step map
state x, y
param r = 4
param c = 1/64
next x = (1 - c) * r * x * (1 - x) + c * r * y * (1 - y)
next y = (1 - c) * r * y * (1 - y) + c * r * x * (1 - x)
```""",
    "v2_cftl_goal_prec_div_flow_sv": """```cftl
system v2_goal_prec_flow_sv
format fp64
round rne
step stormer-verlet, h = 1/8, q = (q1, q2), p = (p1, p2)
state q1, q2, p1, p2
d/dt q1 = p1
d/dt q2 = p2
d/dt p1 = -24 * q1 * q2 * q2 - 2 * q1 * q1 * q1 + 6 * q1
d/dt p2 = -24 * q1 * q1 * q2 - 2 * q2 * q2 * q2 + 6 * q2
```""",
    "v2_cftl_goal_prec_div_flow_rk4": """```cftl
system v2_goal_prec_flow_rk4
format fp64
round rne
step rk4, h = 1/16
state x, y, z
param sigma = 10
param rho = 32
param beta = 8/3
d/dt x = sigma * (y - x)
d/dt y = x * (rho - z) - y
d/dt z = x * y - beta * z
```""",
    "v2_cftl_goal_rounding_div_flow": """```cftl
system v2_goal_rnd_flow
format fp64
round rne
step rk4, h = 1/16
state x, y, z
param sigma = 12
param rho = 35
param beta = 8/3
d/dt x = sigma * (y - x)
d/dt y = x * (rho - z) - y
d/dt z = x * y - beta * z
```""",
    "v2_cftl_goal_rounding_div_map_tight": """```cftl
system v2_goal_rnd_map_tight
format fp64
round rne
step map
state x
param r = 398/100
next x = r * x * (1 - x)
```""",
    "v2_cftl_goal_pos_lyap_strong": """```cftl
system v2_goal_lyap_strong
format fp64
round rne
step rk4, h = 1/25
state x, y, z
tangent v
param sigma = 12
param rho = 31
param beta = 8/3
d/dt x = sigma * (y - x)
d/dt y = x * (rho - z) - y
d/dt z = x * y - beta * z
```""",
    "v2_cftl_goal_pos_lyap_map": """```cftl
system v2_goal_lyap_map
format fp64
round rne
step map
state x
tangent v
param r = 399/100
next x = r * x * (1 - x)
```""",
    "v2_cftl_goal_pos_lyap_4d": """```cftl
system v2_goal_lyap_4d
format fp64
round rne
step rk4, h = 1/32
state x, y, z, w
tangent v
param sigma = 10
param rho = 28
param beta = 8/3
param k = 1/2
d/dt x = sigma * (y - x) + w
d/dt y = x * (rho - z) - y
d/dt z = x * y - beta * z
d/dt w = -k * x - (1/4) * w
```""",

    # ==================================================================
    # 5. CFTA-Native Goal (8)
    # ==================================================================
    "v2_cfta_goal_cos_poly_budget": """```cfta
.format fp64
.deposits 1
.const C8 = 0.0000248015873015873
.const C6 = -0.001388888888888889
.const C4 = 0.041666666666666664
.const C2 = -0.5
.const ONE = 1.0
.reg x2 = r3
.reg p = r4

mul x2, r0, r0
fma p, C8, x2, C6
fma p, p, x2, C4
fma p, p, x2, C2
fma p, p, x2, ONE
deposit p
halt
```""",
    "v2_cfta_goal_atan_poly_budget": """```cfta
.format fp64
.deposits 1
.const C9 = 0.1111111111111111
.const C7 = -0.14285714285714285
.const C5 = 0.2
.const C3 = -0.3333333333333333
.const ONE = 1.0
.reg x2 = r3
.reg p = r4

mul x2, r0, r0
fma p, C9, x2, C7
fma p, p, x2, C5
fma p, p, x2, C3
fma p, p, x2, ONE
mul p, p, r0
deposit p
halt
```""",
    "v2_cfta_goal_log1p_poly_budget": """```cfta
.format fp64
.deposits 1
.const C7 = 0.14285714285714285
.const C6 = -0.16666666666666666
.const C5 = 0.2
.const C4 = -0.25
.const C3 = 0.3333333333333333
.const C2 = -0.5
.const ONE = 1.0
.reg p = r3

fma p, C7, r0, C6
fma p, p, r0, C5
fma p, p, r0, C4
fma p, p, r0, C3
fma p, p, r0, C2
fma p, p, r0, ONE
mul p, p, r0
deposit p
halt
```""",
    "v2_cfta_goal_tanh_budget": """```cfta
.format fp64
.deposits 1
.const C1 = 15.0
.const C2 = 6.0
.const C3 = 1.0
.const TWO = 2.0
.reg x2 = r3
.reg num = r4
.reg den = r5
.reg nden = r6
.reg inv = r7
.reg corr = r8

; Pade [3/2]: tanh(x) ~ x * (15 + x^2) / (15 + 6*x^2) (max err ~ 1.1e-3 on [-1,1])
mul x2, r0, r0
fma num, C3, x2, C1
mul num, num, r0
fma den, C2, x2, C1
neg nden, den
recip_seed inv, den
repeat 3
  fma corr, nden, inv, TWO
  mul inv, inv, corr
endrep
mul num, num, inv
deposit num
halt
```""",
    "v2_cfta_goal_hypot3_no_overflow": """```cfta
.format fp64
.deposits 1
.const HALF = 0.5
.const ONE_P5 = 1.5
.const TWO = 2.0
.reg a = r3
.reg b = r4
.reg c = r5
.reg m = r6
.reg nm = r7
.reg invm = r8
.reg corr = r9
.reg sa = r10
.reg sb = r11
.reg sc = r12
.reg sq = r13
.reg nhs = r14
.reg s = r15
.reg s2 = r16
.reg out = r17

abs a, r0
abs b, r1
abs c, r2
max m, a, b
max m, m, c
neg nm, m
recip_seed invm, m
repeat 4
  fma corr, nm, invm, TWO
  mul invm, invm, corr
endrep
mul sa, a, invm
mul sb, b, invm
mul sc, c, invm
mul sq, sa, sa
fma sq, sb, sb, sq
fma sq, sc, sc, sq
mul nhs, HALF, sq
neg nhs, nhs
rsqrt_seed s, sq
repeat 4
  mul s2, s, s
  fma corr, nhs, s2, ONE_P5
  mul s, s, corr
endrep
mul out, sq, s
mul out, out, m
deposit out
halt
```""",
    "v2_cfta_goal_compensated_lin3": """```cfta
.format fp64
.deposits 1
.const TWO = 2.0
.const NONE = -1.0
.reg s1 = r3
.reg e1 = r4
.reg s2 = r5
.reg e2 = r6
.reg err = r7
.reg tot = r8

augadd s1, r0, r2
augerr e1, r0, r2
augadd s2, s1, r1
augerr e2, s1, r1
add err, e1, e2
add tot, s2, err
fma tot, TWO, tot, r9
fma tot, NONE, r1, tot
deposit tot
halt
```""",
    "v2_cfta_goal_tight_sqrt_budget": """```cfta
.format fp64
.deposits 1
.const HALF = 0.5
.const ONE_P5 = 1.5
.reg nh = r3
.reg y = r4
.reg y2 = r5
.reg corr = r6

mul nh, HALF, r0
neg nh, nh
rsqrt_seed y, r0
repeat 4
  mul y2, y, y
  fma corr, nh, y2, ONE_P5
  mul y, y, corr
endrep
mul y, r0, y
deposit y
halt
```""",
    "v2_cfta_goal_absdiff_scale_budget": """```cfta
.format fp64
.deposits 1
.const ONE = 1.0
.const TWO = 2.0
.reg d1 = r3
.reg d2 = r4
.reg num = r5
.reg a0 = r6
.reg a2 = r7
.reg den = r8
.reg nden = r9
.reg inv = r10
.reg corr = r11

sub d1, r0, r1
abs d1, d1
sub d2, r1, r2
abs d2, d2
min num, d1, d2
abs a0, r0
abs a2, r2
max den, a0, a2
add den, den, ONE
neg nden, den
recip_seed inv, den
repeat 4
  fma corr, nden, inv, TWO
  mul inv, inv, corr
endrep
mul num, num, inv
deposit num
halt
```""",

    # ==================================================================
    # 6. Exploration Tasks (12)
    # ==================================================================
    "v2_cftl_explore_hamiltonian_sv": """```cftl
system v2_exp_hamiltonian_sv
format fp64
round rne
step stormer-verlet, h = 1/24, q = (q1, q2), p = (p1, p2)
state q1, q2, p1, p2
param k = 1/3
d/dt q1 = p1
d/dt q2 = p2
d/dt p1 = -sin(q1) - k * (q1 - q2) * (1 + q2 * q2)
d/dt p2 = -sin(q2) - k * (q2 - q1) * (1 + q1 * q1)
```""",
    "v2_cftl_explore_fp128_ode": """```cftl
system v2_exp_fp128_ode
format fp128
round rne
step rk4, h = 1/32
state x, y, z
param a = 3/5
let r2 = x * x + y * y + 1
d/dt x = -y - (a * x) / r2 + (1/4) * sin(z)
d/dt y = x - (a * y) / r2
d/dt z = (1/2) * cos(x) - (1/3) * z
```""",
    "v2_cftl_explore_tangent_flow": """```cftl
system v2_exp_tangent_flow
format fp64
round rne
step rk4, h = 1/24
state x, y, z
tangent v
param c = 1/4
d/dt x = -y + c * sin(z)
d/dt y = x - c * y * y * y
d/dt z = cos(x * y) - c * z
```""",
    "v2_cftl_explore_rational_bio": """```cftl
system v2_exp_rational_bio
format fp64
round rne
step rk4, h = 1/20
state x, y
param a = 7/4
param b = 3/5
let h1 = 1 / (1 + y * y)
let h2 = 1 / (1 + x * x)
d/dt x = a * h1 - b * x
d/dt y = a * h2 - (4/5) * y + (1/5) * x * h1
```""",
    "v2_cftl_explore_coupled_map_lattice": """```cftl
system v2_exp_cml8
format fp64
round rne
step map
state u[8] cyclic
param eps = 1/5
param mu = 3
next u[i] = (1 - eps) * (mu * sin(u[i])) + (eps / 2) * (sin(u[i-1]) + sin(u[i+1]))
```""",
    "v2_cftl_explore_fp32_rtz_flow": """```cftl
system v2_exp_fp32_rtz
format fp32
round rtz
step rk4, h = 1/24
state x, y
param c = 1/5
let d = 1 + x * x + y * y
d/dt x = y - c * x / d
d/dt y = -x - (1/2) * x * x * x + c * sin(y)
```""",
    "v2_cfta_explore_multi_deposit_2d": """```cfta
.format fp64
.deposits 2
.const C = 0.8660254037844386
.const S = 0.5
.const NS = -0.5
.const D = 0.125
.reg x = r3
.reg y = r4
.reg nx = r5
.reg ny = r6

add x, r0, r7
add y, r1, r7
repeat 5
  mul nx, C, x
  fma nx, NS, y, nx
  fma nx, D, r2, nx
  mul ny, S, x
  fma ny, C, y, ny
  sub x, nx, r7
  sub y, ny, r7
endrep
deposit x
deposit y
halt
```""",
    "v2_cfta_explore_compensated_loop": """```cfta
.format fp64
.deposits 1
.const HALF = 0.5
.const Q = 0.25
.reg sum = r3
.reg err = r4
.reg term = r5
.reg ns = r6
.reg ne = r7

add term, r0, r8
repeat 6
  augadd ns, sum, term
  augerr ne, sum, term
  add err, err, ne
  sub sum, ns, r8
  fma term, HALF, term, r1
  fma term, Q, r2, term
endrep
add sum, sum, err
deposit sum
halt
```""",
    "v2_cfta_explore_fp128_kernel": """```cfta
.format fp128
.deposits 1
.const ONE = 1.0
.const TWO = 2.0
.reg den = r3
.reg nden = r4
.reg inv = r5
.reg corr = r6
.reg out = r7

fma den, r0, r0, ONE
fma den, r1, r1, den
neg nden, den
recip_seed inv, den
repeat 5
  fma corr, nden, inv, TWO
  mul inv, inv, corr
endrep
fma out, r0, inv, r2
deposit out
halt
```""",
    "v2_cfta_explore_piecewise_clamp": """```cfta
.format fp64
.deposits 1
.const ZERO = 0.0
.const ONE = 1.0
.const HALF = 0.5
.const N1 = -1.0
.reg x = r3
.reg cond = r4
.reg pos = r5
.reg negv = r6
.reg out = r7

max x, r0, N1
min x, x, ONE
cmplt cond, x, ZERO
fma pos, HALF, x, r1
fma negv, x, x, r2
select out, negv, pos, cond
deposit out
halt
```""",
    "v2_cfta_explore_scratch_moving_avg": """```cfta
.format fp64
.deposits 1
.const Q = 0.25
.const H = 0.5
.reg idx = r3
.reg cur = r4
.reg sum = r5
.reg val = r6
.reg diff = r7
.reg var = r8

add cur, r0, r9
repeat 4
  stx cur, idx, +1
  fma cur, H, cur, r1
endrep
ixor idx, idx, idx
repeat 4
  ldx val, idx, +1
  add sum, sum, val
endrep
mul sum, sum, Q
ixor idx, idx, idx
repeat 4
  ldx val, idx, +1
  sub diff, val, sum
  fma var, diff, diff, var
endrep
fma var, Q, var, r2
deposit var
halt
```""",
    "v2_cfta_explore_fp32_compact": """```cfta
.format fp32
.deposits 1
.const ONE = 1.0
.const TWO = 2.0
.reg ax = r3
.reg den = r4
.reg nden = r5
.reg inv = r6
.reg corr = r7
.reg out = r8

abs ax, r0
add den, ax, ONE
neg nden, den
recip_seed inv, den
repeat 3
  fma corr, nden, inv, TWO
  mul inv, inv, corr
endrep
fma out, r0, inv, r1
deposit out
halt
```""",
}
