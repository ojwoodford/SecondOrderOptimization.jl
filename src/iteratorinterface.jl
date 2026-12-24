# The functions an iterator calls on the loop's state `data` (an `OptimizationInternal`), so that an iterator reads no
# field of it and calls no function of the linear-system contract (`SecondOrderOptimization.IteratorInterface`). Each
# is a thin method over the linear system's function; the timing of the iterator's work lives here (in `solvestep!!`,
# `trialcost!!` and `linearizetrial!!`) and nowhere else. `data` is a value: a function that changes it returns the new
# state first, then its result (rules.md 17), and the caller uses what is returned.

@inline function solvestep!!(data::OptimizationInternal, options::OptimizationOptions)
    ls = data.linsystem
    status = Success
    ns = @elapsed_ns_if collectsstats(data) ((ls, status) = @inline solve!!(ls, options.linsolver))
    data = withfield(data, Val(:solves), data.solves + ns)
    status == Success || return withfield(data, Val(:linsystem), ls), false
    # A successful solve's x is finite (DampedLinearSolve's contract); the step is its negation
    x = getx(ls)
    ls = setx!!(ls, map!!(-, x, x))
    return withfield(data, Val(:linsystem), ls), true
end
@inline solvestep!!(data::OptimizationInternal, options::OptimizationOptions, λ) =
    solvestep!!(withfield(data, Val(:linsystem), dampen!!(data.linsystem, λ)), options)
@inline solvestep!!(data::OptimizationInternal, options::OptimizationOptions, λ, scaling) =
    solvestep!!(withfield(data, Val(:linsystem), dampen!!(data.linsystem, λ, scaling)), options)
@inline undamp!!(data::OptimizationInternal) = withfield(data, Val(:linsystem), dampen!!(data.linsystem, 0.0))
@inline systemisfinite(data::OptimizationInternal) = isfinitesystem(data.linsystem)
@inline systemeltype(data::OptimizationInternal) = systemeltype(data.linsystem)
@inline dampingfloor(data::OptimizationInternal) = dampingfloor(data.linsystem)
@inline getgradient(data::OptimizationInternal) = getb(data.linsystem)
@inline getstep(data::OptimizationInternal) = getx(data.linsystem)
# A work vector of the step's type: an array for a mutable system, a value (zero) for a value system
@inline similarstep(ls::AbstractLinearSystem) = similarstep(fillsbyvalue(ls), ls)
@inline similarstep(::False, ls) = similar(getx(ls))
@inline similarstep(::True, ls) = zero(getx(ls))
# The step set to `f` applied elementwise to `vs` (written into the step's storage for a mutable system)
@inline setstep!!(f::F, data::OptimizationInternal, vs::Vararg{Any, K}) where {F, K} =
    withfield(data, Val(:linsystem), setx!!(data.linsystem, map!!(f, getx(data.linsystem), vs...)))
@inline predictedchange(data::OptimizationInternal, s) = @inline quadratic_model_change(data.linsystem, s)
@inline curvature(data::OptimizationInternal, v) = quadform(getA(data.linsystem), v)
@inline maxdiagonal(data::OptimizationInternal) = max_diag(data.linsystem)
@inline getdiagonal!!(out, data::OptimizationInternal) = getdiag!!(out, data.linsystem)
@inline getbestcost(data::OptimizationInternal) = data.bestcost
# The trial point, the current point updated by the step (`update!` rebuilds an immutable variable)
@inline settrial!!(data::OptimizationInternal, s = getstep(data)) = withfield(data, Val(:varnext), update!(data.varnext, data.variables, s))
@inline function trialcost!!(data::OptimizationInternal, f::F) where F
    cost = 0.0
    ns = @elapsed_ns_if collectsstats(data) cost = @inline f(data.varnext)
    return withfield(data, Val(:costs), data.costs + ns), cost
end
# The one linearization (value-passing-interface.md, V2b): `ls, cost = linearizesystem!!(lin, ls, x, scratch)`, by the
# filling the system's type states. In place: `zero!!`, then `fdf!(getb(ls), getA(ls), x)`. By value:
# `ValueLinearization`'s `(cost, g, H)`, then `setsystem`. An in-place `fdf!` meeting a value system writes into static
# arrays, zeroed, whose values are handed on (the adapter): the state's `scratch`, built with the state, so that nothing
# is allocated whether or not `fdf!` is inlined (local arrays that a call does not inline are allocated on the heap).
@inline linearizesystem!!(lin::L, ls, x, scratch = nothing) where L = linearizesystem!!(fillsbyvalue(ls), lin, ls, x, scratch)
@inline function linearizesystem!!(::False, fdf!::F, ls, x, scratch) where F
    ls = zero!!(ls)
    cost = @inline fdf!(getb(ls), getA(ls), x)
    return ls, cost
end
@inline function linearizesystem!!(::True, lin::ValueLinearization, ls, x, scratch)
    cost, g, H = @inline lin.fdf(x)
    return setsystem(ls, g, H), cost
end
@inline function linearizesystem!!(::True, fdf!::F, ls, x, scratch) where F
    g, H = scratch === nothing ? adapterbuffers(getb(ls), systemeltype(ls)) : (fill!(scratch[1], 0.0), fill!(scratch[2], zero(eltype(scratch[2]))))
    cost = @inline fdf!(g, H, x)
    return setsystem(ls, g, H), cost
end
# A constant Hessian (`HessianObjective`'s `constanthessian`). The run's linearization is `ConstantHessian(fdf!)`, of
# which the loop calls `fdf!` itself once, at the start, and hands the iterators `GradientOnly(fdf!)`: that sets the
# cost and the gradient of a system whose `A` stays as it is. For any other linearization both are the identity.
struct ConstantHessian{FDF}
    fdf!::FDF
end
struct GradientOnly{FDF}
    fdf!::FDF
end
@inline firstlinearization(lin) = lin
@inline firstlinearization(lin::ConstantHessian) = lin.fdf!
@inline laterlinearization(lin) = lin
@inline laterlinearization(lin::ConstantHessian) = GradientOnly(lin.fdf!)
@inline function linearizesystem!!(::True, lin::GradientOnly{<:ValueLinearization}, ls, x, scratch)
    cost, g = @inline lin.fdf!.fdf(x, nothing)
    return setgradient(ls, g), cost
end
@inline function linearizesystem!!(::True, lin::GradientOnly, ls, x, scratch)
    g = fill!(scratch[1], 0.0)
    cost = @inline lin.fdf!(g, nothing, x)
    return setgradient(ls, g), cost
end
# The system a trial linearization is written into, undamped: the spare, or, for a gradient alone, the current system
# with the Hessian it has (the spare's own holds none, or a previous run's)
@inline trialtarget(lin, trial, ls) = sharex(trial, ls)
@inline trialtarget(::GradientOnly, trial, ls) = dampen!!(ls, 0.0)
# What the adapter hands an in-place `fdf!`: the types the static system's storage had (an MVector in Float64 and an
# MMatrix in the system's element type), zeroed
@inline adapterbuffers(::StaticVector{N}, ::Type{T}) where {N, T} = zero(MVector{N, Float64}), zero(MMatrix{N, N, T})
# The state's storage for the adapter: for an in-place linearization of a value system only
adapterscratch(::False, lin, ls) = nothing
adapterscratch(::True, ::Union{Nothing, ValueLinearization}, ls) = nothing
adapterscratch(b::True, lin::ConstantHessian, ls) = adapterscratch(b, lin.fdf!, ls)
adapterscratch(::True, lin, ls) = adapterbuffers(getb(ls), systemeltype(ls))

@inline function computelinearization!!(data, fdf!::FDF, x) where FDF
    ls = data.linsystem
    cost = 0.0
    ns = @elapsed_ns_if collectsstats(data) ((ls, cost) = linearizesystem!!(fdf!, ls, x, data.scratch))
    return withfield(withfield(data, Val(:gradients), data.gradients + ns), Val(:linsystem), ls), cost
end
@inline linearizetrial!!(data::OptimizationInternal, fdf!::FDF) where FDF = computelinearization!!(data, fdf!, data.varnext)
