# The shared trial linearization (IteratorInterface): an iterator that expects its trial point to be accepted
# linearizes there, into a spare gradient and a spare system, while it evaluates the cost; the next `linearize!!` swaps
# those in instead of linearizing again. With a constant Hessian there is no spare system: the current one stays. Built
# according to `callbackchangesstate`: a callback that may change the state may also change the point or the cost after the
# trial, so then the component holds no spare and always evaluates `f`. An immutable value: the spares are values (with a
# static system) or references, and the swap is a rebinding.
struct TrialLinearization{G, L}
    gradient::G       # the spare gradient, or nothing
    trial::L          # the spare linear system, or nothing
    cost::Float64     # the cost at the trial point, when ready
    ready::WordFlag   # whether the spares hold the linearization at the trial point the loop will move to
end
TrialLinearization(ls, ::True) = TrialLinearization(nothing, nothing, NaN, WordFlag(false))
TrialLinearization(ls, ::False) = TrialLinearization(zerovector(ls), sparesystem(ls), NaN, WordFlag(false))

reset!!(tl::TrialLinearization) = TrialLinearization(tl.gradient, tl.trial, NaN, WordFlag(false))
discardtrial!!(tl::TrialLinearization) = TrialLinearization(tl.gradient, tl.trial, tl.cost, WordFlag(false))

@inline function trialcost!!(tl::TrialLinearization{Nothing}, data::OptimizationInternal, f::F, fdf!::FDF, likely::Bool) where {F, FDF}
    data, cost = trialcost!!(data, f)
    return tl, data, cost
end
@inline function trialcost!!(tl::TrialLinearization, data::OptimizationInternal, f::F, fdf!::FDF, likely::Bool) where {F, FDF}
    if !likely
        data, cost = trialcost!!(data, f)
        return tl, data, cost
    end
    g, trial, cost = tl.gradient, tl.trial, 0.0
    ns = @elapsed_ns_if collectsstats(data) ((g, trial, cost) = linearizesystem!!(fdf!, g, trial, data.varnext, data.scratch))
    return TrialLinearization(g, trial, cost, WordFlag(true)), withfield(data, Val(:gradients), data.gradients + ns), cost
end

# The iterator's trial linearization, if it holds one
triallinearization(itdata) = nothing

# The linearization at the point the loop moved to: a ready trial linearization swapped in, otherwise one at the current
# point. `linearize!!(tl, data, ls, fdf!)` is the trial linearization's part, from which an iterator that holds one builds
# its own `linearize!!`; the default, for an iterator that holds none, linearizes at the current point.
@inline function linearize!!(itdata, data, ls, fdf!::FDF) where FDF
    data, ls, cost = linearizeat!!(data, ls, fdf!, data.variables)
    return itdata, data, ls, cost
end
@inline function linearize!!(tl::TrialLinearization{Nothing}, data, ls, fdf!::FDF) where FDF
    data, ls, cost = linearizeat!!(data, ls, fdf!, data.variables)
    return tl, data, ls, cost
end
@inline function linearize!!(tl::TrialLinearization, data, ls, fdf!::FDF) where FDF
    if !isset(tl.ready)
        data, ls, cost = linearizeat!!(data, ls, fdf!, data.variables)
        return tl, data, ls, cost
    end
    ls, trial = acceptedsystem(tl.trial, ls)
    return TrialLinearization(data.gradient, trial, tl.cost, WordFlag(false)), withfield(data, Val(:gradient), tl.gradient), ls, tl.cost
end
# The system the loop moves to when the trial point is accepted, and the new spare: exchanged, for storage to be reused; the
# same value for a value system, whose spare is only written, so that the old value is not copied; or as they are when there
# is no spare
@inline acceptedsystem(trial, ls) = acceptedsystem(fillsbyvalue(ls), trial, ls)
@inline acceptedsystem(::False, trial, ls) = (trial, ls)
@inline acceptedsystem(::True, trial, ls) = (trial, trial)
@inline acceptedsystem(::Nothing, ls) = (ls, nothing)

# The spare system, for whatever prepares a run's systems (`initlinearization!`), or nothing
trialsystem(itdata) = trialsystem(triallinearization(itdata))
trialsystem(::Nothing) = nothing
trialsystem(tl::TrialLinearization) = tl.trial
