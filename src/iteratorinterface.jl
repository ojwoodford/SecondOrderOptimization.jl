# The functions an iterator calls on the loop's state `data` (an `OptimizationInternal`) and the linear system `ls`, so
# that an iterator reads no field of either and calls no function of the linear-system contract
# (`SecondOrderOptimization.IteratorInterface`). Each is a thin method over the linear system's function; the timing of the
# iterator's work lives here (in `solvestep!!`, `trialcost!!` and `linearizetrial!!`) and nowhere else. Both are passed and
# returned: a function that changes one returns the new one first, then its result (rules.md 17), and the caller uses what
# is returned.

@inline function solvestep!!(data::OptimizationInternal, ls, options::OptimizationOptions, λ::Real = 0.0, scaling = nothing)
    step, status = data.step, Success
    ns = @elapsed_ns_if collectsstats(data) ((step, status) = @inline solve!!(step, ls, getgradient(data), options.linsolver, λ, scaling))
    data = withfield(data, Val(:solves), data.solves + ns)
    status == Success || return withfield(data, Val(:step), step), false
    # A successful solve's x is finite (DampedLinearSolve's contract); the step is its negation
    return withfield(data, Val(:step), map!!(-, step, step)), true
end
# (`readonce`: see maymutate.jl)
@inline getgradient(data::OptimizationInternal) = readonce(data.gradient)
@inline getstep(data::OptimizationInternal) = readonce(data.step)
@inline getbestcost(data::OptimizationInternal) = data.bestcost
# The step set to `f` applied elementwise to `vs` (written into the step's storage when it is an array)
@inline setstep!!(f::F, data::OptimizationInternal, vs::Vararg{Any, K}) where {F, K} = withfield(data, Val(:step), map!!(f, data.step, vs...))

# The queries on the system (`systemeltype` and `dampingfloor` are DampedLinearSolve's own)
@inline systemisfinite(ls) = isfinitesystem(ls)
@inline curvature(ls, v) = quadform(getA(ls), v)
@inline maxdiagonal(ls) = max_diag(ls)
@inline getdiagonal!!(out, ls) = getdiag!!(out, ls)
@inline predictedchange(data::OptimizationInternal, ls, s) = @inline quadratic_model_change(ls, getgradient(data), s)
# A work vector of the step's type: an array for a mutable system, a value for a value system; zero
@inline similarstep(ls) = zerovector(ls)

# The trial point, the current point updated by the step (`update!` rebuilds an immutable variable)
@inline settrial!!(data::OptimizationInternal, s = getstep(data)) = withfield(data, Val(:varnext), update!(data.varnext, readonce(data.variables), s))
@inline function trialcost!!(data::OptimizationInternal, f::F) where F
    cost = 0.0
    ns = @elapsed_ns_if collectsstats(data) cost = @inline f(data.varnext)
    return withfield(data, Val(:costs), data.costs + ns), cost
end
@inline linearizetrial!!(data::OptimizationInternal, ls, fdf!::FDF) where FDF = linearizeat!!(data, ls, fdf!, data.varnext)
