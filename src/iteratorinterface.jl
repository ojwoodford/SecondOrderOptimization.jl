# The functions an iterator calls on the loop's state `data` (an `OptimizationInternal`), so that an iterator reads no
# field of it and calls no function of the linear-system contract (`SecondOrderOptimization.IteratorInterface`). Each
# is a thin method over the linear system's function; the timing of the iterator's work lives here (in `solvestep!!`,
# `trialcost!!` and `linearizetrial!!`) and nowhere else. `data` is a value: a function that changes it returns the new
# state first, then its result (rules.md 17), and the caller uses what is returned.

@inline function solvestep!!(data::OptimizationInternal, options::OptimizationOptions)
    ls = data.linsystem
    status = Success
    ns = @elapsed_ns_if collectsstats(data) ((ls, status) = solve!!(ls, options.linsolver))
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
@inline similarstep(ls::AbstractLinearSystem) = similar(getx(ls))
# The step set to `f` applied elementwise to `vs` (written into the step's storage for a mutable system)
@inline setstep!!(f::F, data::OptimizationInternal, vs::Vararg{Any, K}) where {F, K} =
    withfield(data, Val(:linsystem), setx!!(data.linsystem, map!!(f, getx(data.linsystem), vs...)))
@inline predictedchange(data::OptimizationInternal, s) = quadratic_model_change(data.linsystem, s)
@inline curvature(data::OptimizationInternal, v) = quadform(getA(data.linsystem), v)
@inline maxdiagonal(data::OptimizationInternal) = max_diag(data.linsystem)
@inline getdiagonal!(out, data::OptimizationInternal) = getdiag!(out, data.linsystem)
@inline getbestcost(data::OptimizationInternal) = data.bestcost
# The trial point, the current point updated by the step (`update!` rebuilds an immutable variable)
@inline settrial!!(data::OptimizationInternal, s = getstep(data)) = withfield(data, Val(:varnext), update!(data.varnext, data.variables, s))
@inline function trialcost!!(data::OptimizationInternal, f::F) where F
    cost = 0.0
    ns = @elapsed_ns_if collectsstats(data) cost = f(data.varnext)
    return withfield(data, Val(:costs), data.costs + ns), cost
end
function computelinearization!!(data, fdf!::FDF, x) where FDF
    ls = zero!!(data.linsystem)
    cost = 0.0
    ns = @elapsed_ns_if collectsstats(data) cost = fdf!(getb(ls), getA(ls), x)
    return withfield(withfield(data, Val(:gradients), data.gradients + ns), Val(:linsystem), ls), cost
end
@inline linearizetrial!!(data::OptimizationInternal, fdf!::FDF) where FDF = computelinearization!!(data, fdf!, data.varnext)
