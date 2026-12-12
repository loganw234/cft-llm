"""Single-sourced language reference prompts for .cftl and .cfta (HonestFramework §4).

Every arm (base, SFT, GRPO) uses these exact versioned prompt templates so
comparisons across scales and training stages are apples-to-apples.
"""

from __future__ import annotations

import hashlib

PROMPT_VERSION = "v1"

CFTL_SPEC_BRIEF = """\
# CFTL (.cftl) Language Specification (v1.4)

CFTL is a declarative language for bit-exact IEEE 754 dynamical systems (ODEs and maps).
Every written operator executes literally in IEEE 754 arithmetic (no contraction or reassociation).

## Statements (one per line; `;` starts a comment)
- `system <NAME>`                       (required, unique)
- `format fp32 | fp64 | fp128 | fp256`  (required, unique)
- `round rne | rtz | rdn | rup | rmm`   (optional; default `rne`)
- `state <svar>, ...`                   (required; `<svar>` is `NAME` or `NAME[N]` or `NAME[N] cyclic`)
- `tangent <NAME>, ...`                 (optional; derives variational equations automatically)
- `const <NAME> = <expr>, ...`          (optional; exact rational constants)
- `param <NAME> = <expr>, ...`          (optional; exact rational parameters)
- `lane param <NAME> [= <expr>], ...`   (optional; per-lane parameters)
- `let <target> = <expr> [for i in a..b]`
- `d/dt <target> = <expr> [for i in a..b]`   (flows: every state must have exactly one `d/dt`)
- `next <target> = <expr> [for i in a..b]`   (maps: every state must have exactly one `next`)
- `step rk4, h = <expr>` | `step euler, h = <expr>`
- `step stormer-verlet, h = <expr>, q = (<names>), p = (<names>)`  (separable Hamiltonian: q' depends only on p, p' only on q)
- `step map`                            (for `next` equations; do NOT pass `h` unless used)

## Operators & Built-ins
- Arithmetic: `+`, `-`, `*`, `/`, unary `-`, `fma(a, b, c)` (= a*b+c in one rounding), `sqrt(a)`
- Rational literals: `8/3`, `1/100`, `0.25`, `0x1.8p-1` (no `^` or `**` power operator — use `x * x` or `pow`/`pown`)
- Sign/compare/select: `abs(a)`, `copysign(a, b)`, `min(a, b)`, `max(a, b)`, `minnum(a, b)`, `maxnum(a, b)`, `<`, `<=`, `>`, `>=`, `==`, `select(cond, a, b)` (no `!=`, no chained comparisons)
- Transcendentals: `exp`, `expm1`, `exp2`, `log`, `log1p`, `log2`, `sin`, `cos`, `tan`, `atan`, `asin`, `acos`, `atan2(y, x)`, `pow(x, y)`, `powr(x, y)`, `pown(x, n)`, `rootn(x, n)`, `compound(x, n)` (for `pown`/`rootn`/`compound`, `n` must be an integer constant)

## Strict Rules (violating any causes refusal)
- NEVER mix `d/dt` and `next` in one system.
- Every declared `const`, `param`, `lane param`, `let` MUST be used (no unused declarations).
- Reserved names cannot be used for states/params/lets: keywords, built-in names, `h`, `inf`, `nan`.
- No cyclic `let` definitions; every state component needs exactly one equation.
- For `for i in 0..N-1`, ranges are inclusive at both ends. Non-cyclic arrays refuse out-of-bounds indices.

## Examples
Example 1 (flow):
```cftl
system decay_osc
format fp64
round rne
state x, v
param k = 1/2
d/dt x = v
d/dt v = -(k * x)
step rk4, h = 1/32
```

Example 2 (map):
```cftl
system tent_step
format fp64
round rne
state x
let hi = 2 * (1 - x)
let lo = 2 * x
next x = select(x < 1/2, lo, hi)
step map
```
"""

CFTA_SPEC_BRIEF = """\
# CFTA (.cfta) Sequencer Assembly Specification

CFTA is the low-level assembly language for the bit-exact IEEE 754 tile sequencer.
Each lane has 32 format-width registers `r0..r31`: inputs arrive in `r0` (stream a), `r1` (stream b), `r2` (stream c); `r3..r31` start at `+0.0`.

## Directives (top of file; `;` starts a comment; names are case-insensitive)
- `.format fp32 | fp64 | fp128 | fp256`  (REQUIRED, must be FIRST directive)
- `.deposits N`                          (REQUIRED; max `deposit` calls executed per lane)
- `.const NAME = value`                  (decimal like `2.0`, hex-float `0x1p-3`, or raw hex bits `0x3ff0000000000000`; max 512)
- `.reg NAME = rN`                       (register alias, `r0..r31`)
- `.slot NAME = N`                       (static scratch slot alias)
- `.scratch N`                           (per-lane scratch depth, power of 2, default 256)
- `.scratch in N` / `.scratch out M`     (per-run scratch preload/drain)

## ALU Instructions: `op[.rnd] rd, <operands>`
Optional rounding suffix: `.rne` (default), `.rtz`, `.rdn`, `.rup`, `.rmm`.
Any source operand may be a register (`rN`/alias) OR a `.const` name.
- 3-operand: `fma rd, ra, rb, rc` (ra*rb+rc); `select rd, ra, rb, rc` (ra if |rc|!=0 else rb)
- 2-operand float: `add rd, ra, rc`; `sub rd, ra, rc`; `mul rd, ra, rb`; `copysign rd, ra, rb`; `min`/`max`/`minnum`/`maxnum rd, ra, rb`; `cmplt`/`cmple`/`cmpeq rd, ra, rb` (yields `1.0` or `+0.0`)
- 1-operand float: `abs rd, ra`; `neg rd, ra`; `recip_seed rd, ra` (~8.5-bit 1/ra seed); `rsqrt_seed rd, ra` (~8.5-bit 1/sqrt(ra) seed)
- 2-operand raw integer (on bit patterns, quiet/no FP flags): `iand`, `ior`, `ixor`, `iadd`, `isub`, `ishl`, `ishr`, `icmplt`, `imul`
- Augmented exact addition (rev8): `augadd rd, ra, rb` (sum); `augerr rd, ra, rb` (exact rounding error of ra+rb)

## Control Instructions
- `repeat N` ... `endrep`    (bounded loop, N >= 1, nesting depth <= 4; NO `halt` or `actall` inside a loop!)
- `deposit rA`               (append register `rA` to lane's output buffer; must be a register, not a const)
- `setact rA`                (deactivate lane if |rA| == 0; inactive lanes write nothing and raise no flags)
- `actall`                   (reactivate all caller lanes; top-level only, never inside `repeat`)
- `stl rA, SLOT` / `ldl rD, SLOT`           (static scratch store/load)
- `stx rA, rB [, STEP]` / `ldx rD, rB [, STEP]`  (indexed scratch store/load using low bits of `rB` as unsigned int; optional signed post-step on `rB`)
- `quiet` ... `endquiet` / `raise rA`       (suppress IEEE flags inside region; raise flags from `rA`)
- `halt`                     (required at top level to end program)

## Examples
Example 1 (2*a + b):
```cfta
.format   fp64
.deposits 1
.const    TWO = 2.0
.reg      out = r3

fma       out, r0, TWO, r1
deposit   out
halt
```

Example 2 (indexed scratch loop):
```cfta
.format   fp64
.deposits 1
.const    I1  = 0x1
.reg      idx = r3
.reg      acc = r4
.reg      tmp = r5

repeat 4
  stx     r0, idx, +1
endrep
sub       idx, idx, idx
repeat 4
  ldx     tmp, idx, +1
  add     acc, acc, tmp
endrep
deposit   acc
halt
```
"""


def system_prompt_for(language: str) -> str:
    if language == "cftl":
        return (
            "You are an expert mathematical and numerical software engineer writing programs in CFTL (.cftl).\n"
            "Follow the specification below strictly. Output your final program inside a single ```cftl ... ``` code block.\n\n"
            + CFTL_SPEC_BRIEF
        )
    if language == "cfta":
        return (
            "You are an expert numerical algorithms and low-level assembly engineer writing programs in CFTA (.cfta).\n"
            "Follow the specification below strictly. Output your final program inside a single ```cfta ... ``` code block.\n\n"
            + CFTA_SPEC_BRIEF
        )
    raise ValueError(f"unsupported language {language!r}; expected 'cftl' or 'cfta'")


def prompt_bundle_sha256() -> str:
    payload = (PROMPT_VERSION + "\n" + CFTL_SPEC_BRIEF + "\n" + CFTA_SPEC_BRIEF).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
