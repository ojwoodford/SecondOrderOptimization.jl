"""
    ValueLinearization(fdf)

The linearization of a [`HessianObjective`](@ref) in value form, for a static system: `fdf(x) -> (cost, g, H)`
returns the cost, the gradient and the Hessian at `x` as values (an `SVector` and an `SMatrix` or
`SHermitianCompact`, say), which the optimizer hands to the linear system without writing them to memory.
`HessianObjective(f, ValueLinearization(fdf))` is used as `HessianObjective(f, fdf!)` is.

With `constanthessian = static(true)` ([`HessianObjective`](@ref)), `fdf` also has the method
`fdf(x, nothing) -> (cost, g)`, which every linearization of a run after its first calls.

The linear system must be static: `x0` of static size with at most `MAX_STATIC_SYSTEM` variables and `H = nothing`,
or a static Hessian prototype (an `SMatrix` or `MMatrix`). Any other combination is an `ArgumentError` before
anything is evaluated. Only the lower triangle of `H` is read (as `SHermitianCompact` stores it), so `H` must be
symmetric; the gradient is taken in `Float64` and `H` in the system's element type.

# Example
```julia
using StaticArrays
f(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
fdf(x) = (f(x),
          SVector(-2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2), 200 * (x[2] - x[1]^2)),
          SMatrix{2, 2}(2 - 400 * x[2] + 1200 * x[1]^2, -400 * x[1], -400 * x[1], 200.0))
x, result = optimize(SVector(-1.2, 1.0), HessianObjective(f, ValueLinearization(fdf)))
```
"""
struct ValueLinearization{FDF}
    fdf::FDF     # fdf(x) -> (cost, g, H), and for a constant Hessian fdf(x, nothing) -> (cost, g)
end

"""
    HessianObjective(f, fdf!; H = nothing, constanthessian = static(false))

An objective given by its cost and by its gradient and Hessian, for [`optimize`](@ref) and
[`optimize!`](@ref).

- `f(x) -> cost` returns the scalar cost at `x`.
- `fdf!(g, H, x) -> cost` writes the gradient into `g` and the Hessian into `H` (both arrive
  zeroed), and returns the cost at `x`.
  Or, for a static problem, `ValueLinearization(fdf)`, with `fdf(x) -> (cost, g, H)` returning them as values (see
  [`ValueLinearization`](@ref)).
- `H` is the Hessian prototype: `nothing` (a static or dense system sized from `x0`), a `Matrix`,
  an `MMatrix`, a `SparseMatrixCSC`, or another package's prototype for which that package implements
  DampedLinearSolve's linear-system contract (a `SchurBlockHessian`, for Schur-complement elimination).
  The type of `H` selects the linear system, including elimination for a `SchurBlockHessian`; the
  `linsolver` option then names the solver for that system.
- `constanthessian = static(true)` declares that the Hessian does not depend on `x` (see below). A `StaticBool`, or a
  `Bool`, which is converted to one.

# A constant Hessian
For a cost whose Hessian is the same at every `x` (a linear least-squares problem, or a residual whose Jacobian is
constant, as in an inverse-compositional alignment), `constanthessian = static(true)` has it computed once per run. The
first linearization of each `optimize` or `optimize!` is the usual call; every later one of that run asks for the
gradient alone, passing `nothing` in place of `H`:
- in place, `fdf!(g, nothing, x) -> cost`, `g` arriving zeroed as usual;
- by value, for a [`ValueLinearization`](@ref), `fdf(x, nothing) -> (cost, g)`.

The gradient is the one at `x`, computed in full: nothing is inferred from the Hessian. The Hessian may differ between
runs, also on a reused workspace. The factorization of the undamped Hessian is kept too, so `:newton` and `:dogleg`
factorize once per run with `linsolver` `:auto`, `:cholesky` or `:ldl`; the other solvers keep nothing, and a damped solve
(Levenberg-Marquardt's, or a shifted retry) factorizes as usual. A dense or sparse system holds the kept factor beside
the storage of a damped solve. The declaration is a promise that is not checked: with a Hessian that does vary, the steps are those
of the start's Hessian. The linear system must be static, dense or sparse; with another package's prototype (a
`SchurBlockHessian`) the declaration is an `ArgumentError`.

# The Hessian prototype
- **Fill both triangles.** `fdf!` must write the full symmetric Hessian. Some solvers read only
  the upper triangle (dense Cholesky and Bunch-Kaufman, sparse `:cholesky`), but sparse
  `:auto`/`:ldl` need both, and `:qr` and the predicted cost reduction read every stored entry,
  so an upper-triangle-only `H` gives a wrong step or a wrong step-quality estimate.
- **Size and element type.** `H` must be `n×n`, where `n == nvars(x0)`; a mismatch is a
  `DimensionMismatch`. The element type of `H`, `Float64` or `Float32`, is the linear system's: a
  `Float32` prototype (a `Matrix{Float32}`, `SparseMatrixCSC{Float32}`, `MMatrix` or
  `SchurBlockHessian{Float32}`) gives a single-precision Hessian, its reduction and its factorization,
  while the variables, the gradient `g`, the step, the damping and the costs stay `Float64`. `fdf!` is
  handed `g::Vector{Float64}` and `H` in the prototype's type. A dense prototype of another matrix type
  is copied into a `Matrix` of its element type. Any other element type, or a `linsolver` that does not
  offer `Float32` for that system, is an `ArgumentError` (DampedLinearSolve's "Precision"). Without a
  prototype the Hessian is `Float64`.
- **Missing diagonal entries.** A sparse prototype should store every diagonal entry (explicit
  zeros are fine). If one is missing, a new matrix with explicit zeros on the diagonal is built
  and handed to `fdf!` in place of the prototype; its `nzval` layout differs from the
  prototype's, so an `fdf!` that writes by precomputed `nzval` positions of its own prototype
  would write to the wrong entries. Writing through `H[i, j]` works either way.
- **Which matrix holds the final Hessian.** `fdf!` writes into the linear system's own matrix.
  That is the prototype itself for a `Matrix` or a sparse matrix with every diagonal entry stored,
  and a copy otherwise. A static system (`H = nothing` with a static `x0`, or a static prototype such
  as an `MMatrix`) is a value: `fdf!` is handed static arrays of the optimizer's own (an `MVector`
  and an `MMatrix`, zeroed), whose values are passed on, and the prototype is never written. For
  a static problem the linearization can also be given as values: see [`ValueLinearization`](@ref). With a reused `workspace`, the matrix is the one
  from the call that built the workspace: an objective whose `H` is a different object of the
  same type and size (or, for a sparse `H`, the same pattern) reuses the cached system, and its
  `H` is left untouched.

# Example
```julia
f(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
function fdf!(g, H, x)
    g[1] = -2 * (1 - x[1]) - 400 * x[1] * (x[2] - x[1]^2)
    g[2] = 200 * (x[2] - x[1]^2)
    H[1, 1] = 2 - 400 * x[2] + 1200 * x[1]^2
    H[1, 2] = H[2, 1] = -400 * x[1]
    H[2, 2] = 200
    return f(x)
end
obj = HessianObjective(f, fdf!)
```
"""
struct HessianObjective{F, FDF, HM, C <: StaticBool}
    f::F        # f(x) -> cost
    fdf!::FDF   # fdf!(g, H, x) -> cost
    H::HM       # Hessian prototype, or nothing
    constanthessian::C   # whether the Hessian is the same at every x
end
HessianObjective(f, fdf!, H) = HessianObjective(f, fdf!, H, False())
HessianObjective(f, fdf!; H = nothing, constanthessian = False()) = HessianObjective(f, fdf!, H, makestaticbool(constanthessian))

"""
    JacobianObjective(f, resjac!, J)

A least-squares objective given by its cost and by its residual and Jacobian, for
[`optimize`](@ref) and [`optimize!`](@ref). By default the linear systems are solved by a QR
factorization of the Jacobian, never by forming `JᵀJ`, which is more accurate when `J` is ill
conditioned: a dense Householder QR for a dense `J`, and SuiteSparse's sparse QR (SPQR) for a sparse
one. For a dense `J`, `linsolver = :cholesky` or `:ldl` solves the normal equations instead (below).

- `f(x) -> cost` returns the true scalar cost at `x`. Trial points are scored with `f`: the
  optimizer never derives the cost from the residual, so the cost need not be `½‖r‖²` (with robust
  weighting it is not).
- `resjac!(r, J, x) -> cost` writes the residual into `r` (length `m`) and the Jacobian into `J`
  (`m × nvars(x)`, the derivative of `r` along the update `dx` of `update(x, dx)`), and returns
  the cost at `x`, equal to `f(x)`.
- **`resjac!` sets `r` and `J`; it does not add to them.** Unlike `g` and `H` for `fdf!` in
  [`HessianObjective`](@ref), they are not zeroed before each call: the optimizer never writes
  to `r` or `J`. So `resjac!` must set every entry of `r` on every call, and every entry of `J`
  that it writes at all must be set on every call. Entries of `J` that `resjac!` never writes keep
  the values the caller put in the prototype: a caller whose `resjac!` writes only part of `J`
  supplies a prototype with the rest already set (normally `zeros(m, n)`, for structural zeros).
  With an integer `m` the optimizer allocates `J` itself, as zeros. An entry written at some `x`
  and skipped at another keeps its old value, which is a bug in `resjac!`.
- `J` is required: a `Matrix` or `SparseMatrixCSC{T, Int}` prototype (`m × nvars(x0)`), `T` =
  `Float64` or `Float32`, or an integer `m`, the number of residuals, for a dense `Float64` system with
  its own matrix. A `Float32` prototype gives a single-precision `J` and factorization; `resjac!` is
  handed `r::Vector{Float64}` and `J` in the prototype's type, and the gradient `Jᵀr`, the step and the
  costs are `Float64`. A `linsolver` that does not offer `Float32` for the system (SPQR, for a sparse
  `J`) is an `ArgumentError`. A sparse prototype's stored entries are its pattern: `resjac!` must write only stored
  entries (through `nonzeros(J)`, or `J[i, j]` for a stored `(i, j)`). Writing any other entry
  inserts it, which changes the pattern, and the run throws an `ArgumentError`.
- `J` may also be another package's prototype for which that package implements DampedLinearSolve's
  linear-system contract, such as a `SchurBlockJacobian{T, RType}` (`T` `Float64` or `Float32`: the tables in
  `T`, the residual `Float64`, as BlockLinearSystems documents): the variables are
  partitioned into retained and eliminated blocks, and each step eliminates the eliminated blocks by
  QR, solves the reduced problem in the retained variables and back-substitutes. `resjac!` writes
  the Jacobian blocks and the residuals into `J` by row block (through that package's `blockentry`,
  `block(J, k, entry, nrows, ncols)` and `residual_block(J, k)`); its `r` argument is then an empty
  vector. `RType`, `Matrix{T}` or
  `SparseMatrixCSC{T, Int}`, is the storage of the reduced system. A prototype is the matrix `resjac!` writes
  into, with its values (a trial system, for `callbackchangesstate = false`, works on a copy
  made at the start of the run), except with an [`OptimizationWorkspace`](@ref): a workspace owns
  its Jacobian storage, set from the prototype handed in at the start of each run, and the
  prototype itself is then never written.

The quadratic model at `x` is `cost + (Jᵀr)ᵀdx + ½‖J dx‖²`: the gradient `Jᵀr` is computed by the
optimizer, and there is no residual-only callable. The model's gradient matches the true cost's
gradient only when the cost is `½‖r‖²` near `x`; for a reweighted cost, scale `r` and `J` so
that this holds.

# Supported combinations
| Jacobian prototype `J` | Linear system | `linsolver` |
|:---|:---|:---|
| integer `m ≥ 1`, or `Matrix` (`m × n`) | dense QR of `J`; static QR when `x0` has a static size and `m·n ≤ 48` | `:auto`, `:qr`; `:cholesky`, `:ldl` (form `JᵀJ` once per linearization and factor it; always the dense system, never the static one); `:lsmr` (with Krylov.jl) |
| `SparseMatrixCSC{T, Int}` | sparse QR of `J` (SPQR; `Float64` only) | `:auto`, `:qr`; `:lsmr` (with Krylov.jl) |
| `SchurBlockJacobian{T, Matrix{T}}` (another package's) | QR elimination, dense reduced system | `:auto`, `:qr` (QR of the reduced Jacobian); `:cholesky`, `:ldl` (factor its normal equations); `:lsmr` (with Krylov.jl) |
| `SchurBlockJacobian{T, SparseMatrixCSC{T, Int}}` (another package's) | QR elimination, sparse reduced system | `:auto`, `:qr` (sparse QR of the reduced Jacobian, SPQR; `Float64` only); `:cholesky` (sparse Cholesky of the reduced normal equations, falling back to LDLᵀ; `Float32` only where CHOLMOD offers it), `:ldl`; `:lsmr` (with Krylov.jl) |

Every row takes every iterator: the four built-in ones, `:levenbergmarquardt`, `:levenbergmarquardt_dtd`,
`:dogleg` and `:newton` (Gauss-Newton), and any written through the iterator interface (the tutorial's
gradient descent uses only the gradient `Jᵀr` and never solves the linear system). Everything else is rejected with an `ArgumentError` before `f` or `resjac!` is called: any
other prototype type, element type or index type, and any other `linsolver`.

The model Hessian is `JᵀJ`, so `iterator = :newton` is Gauss-Newton: each step solves
`JᵀJ dx = -Jᵀr` by the system's solver, with Newton's diagonal shift if the solve reports `J`
numerically rank deficient.
`:levenbergmarquardt_dtd` scales the damping by the running maximum of the squared column norms
of `J` (the diagonal of `JᵀJ`).

With a sparse `J`, each solve (each damping value tried) is a numeric SPQR factorization of
`[J; √λ D^½]`, whose ordering and symbolic analysis are done once, when the system is built. SPQR
allocates its working memory inside each factorization and frees it again; nothing else allocates
in the loop. The same holds for `:auto` and `:qr` with a `SchurBlockJacobian{Float64,
SparseMatrixCSC{Float64, Int}}` (SPQR is `Float64` only): the reduced Jacobian `J̃` has a fixed pattern, filled after each
elimination, and `[J̃; √λ D_r^½]` is factored by SPQR in the same way.

`linsolver = :lsmr` (with `using Krylov`) solves each damped step iteratively by LSMR on `J`,
dense or sparse, with the damping as LSMR's regularization and the Marquardt scaling as its
preconditioner `N`: nothing is factorized or augmented, `JᵀJ` is never formed, and nothing
allocates. Its tolerances are Krylov's defaults (`etol`, `axtol`, `btol` = √eps, `conlim` = 1/√eps,
at most `m + n` iterations), starting values that have not been measured. LSMR does not detect a
numerically rank-deficient `J`, except `m < n` undamped, which is reported as the QR solve reports
it.

`linsolver = :cholesky` or `:ldl`, with a dense `J`, solves the normal equations: the upper
triangle of `JᵀJ` is formed from `J` once per linearization (BLAS `syrk`, about `mn²/2`
multiply-adds), and each damping value tried factors `JᵀJ + λD` (`n³/3`, independent of `m`) by
Cholesky or Bunch–Kaufman, as for a [`HessianObjective`](@ref). That costs less than QR (about
`2mn²`) when `m` is well above `n`, but squares the condition number of `J`, so it suits a
well-conditioned `J`; `:auto` stays QR. The product and the factorization are BLAS and LAPACK calls.
See DampedLinearSolve's page on solvers for the costs and the damping floor.

For a small problem with a static number of variables (`x0` a `Number`, a `StaticVector` or a tuple of
them, with at most `MAX_STATIC_SYSTEM` variables) and a dense `J` with `m·n ≤ 48`, the optimizer uses a
static system: `J` is an `MMatrix` and `r` an `MVector`, and the QR solves are StaticArrays'. So `J`
may be any `AbstractMatrix` the optimizer allocates: write it by `J[i, j]`, not by assuming a `Matrix`.
With a `Matrix` prototype the static system works on a copy, and the prototype itself is not
written. The cap is a starting value, measured to be where the static system is faster.

A prototype whose column count is not `nvars(x0)` is a `DimensionMismatch`.

# Example
```julia
t = collect(range(0, 1; length = 20))
y = @. 2.0 * exp(-1.5 * t)
f(x) = 0.5 * sum(abs2, @. x[1] * exp(x[2] * t) - y)
function resjac!(r, J, x)
    @. r = x[1] * exp(x[2] * t) - y
    @. J[:, 1] = exp(x[2] * t)
    @. J[:, 2] = x[1] * t * exp(x[2] * t)
    return 0.5 * sum(abs2, r)
end
x, result = optimize([1.0, 0.0], JacobianObjective(f, resjac!, length(t)))
```
"""
struct JacobianObjective{F, RJ, JM}
    f::F            # f(x) -> cost
    resjac!::RJ     # resjac!(r, J, x) -> cost
    J::JM           # Matrix{Float64} prototype, or an Int: the number of residuals m

    function JacobianObjective(f::F, resjac!::RJ, J::JM) where {F, RJ, JM}
        checkjacobian(J)
        return new{F, RJ, JM}(f, resjac!, J)
    end
end

nresiduals(obj::JacobianObjective) = jacobian_nrows(obj.J)

# Everything checked before anything is allocated or any user function called
function checkobjective(x0, obj::JacobianObjective, options::OptimizationOptions)
    checkjacobian(obj.J)
    n = dynamic(nvars(x0))
    nc = jacobian_ncols(obj.J)
    if !isnothing(nc) && nc != n
        throw(DimensionMismatch("Jacobian prototype J has $nc columns, but the variables have $n degrees of freedom, so J must have $n columns."))
    end
    check_jacobian_linsolver(obj.J, linsolver_symbol(options.linsolver))
    return nothing
end
