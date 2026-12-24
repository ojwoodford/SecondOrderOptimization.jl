# The shared trial linearization (IteratorInterface): an iterator that expects its trial point to be accepted
# linearizes there, into a spare system, while it evaluates the cost; the next `linearize!!` swaps that system in
# instead of linearizing again. Built according to `callbackchangesstate`: a callback that may change the state may
# also change the point or the cost after the trial, so then the component holds no spare and always evaluates `f`.
# An immutable value: the spare system is a value (a static system) or a reference, and the swap is a rebinding.
struct TrialLinearization{L}
    trial::L          # the spare linear system, or nothing
    cost::Float64     # the cost at the trial point, when ready
    ready::WordFlag   # whether `trial` holds the linearization at the trial point the loop will move to
    TrialLinearization{L}(trial, cost, ready) where {L} = new{L}(trial, cost, ready)
end
TrialLinearization(trial::L, cost, ready) where {L} = TrialLinearization{L}(trial, cost, ready)
TrialLinearization(ls, ::True) = TrialLinearization{Nothing}(nothing, NaN, false)
TrialLinearization(ls, ::False) = TrialLinearization(copy_structure(ls), NaN, false)

reset!!(tl::TrialLinearization) = TrialLinearization(tl.trial, NaN, false)
discardtrial!!(tl::TrialLinearization) = TrialLinearization(tl.trial, tl.cost, false)

@inline function trialcost!!(tl::TrialLinearization{Nothing}, data::OptimizationInternal, f::F, fdf!::FDF, likely::Bool) where {F, FDF}
    data, cost = trialcost!!(data, f)
    return tl, data, cost
end
@inline function trialcost!!(tl::TrialLinearization, data::OptimizationInternal, f::F, fdf!::FDF, likely::Bool) where {F, FDF}
    if !likely
        data, cost = trialcost!!(data, f)
        return tl, data, cost
    end
    trial = trialtarget(fdf!, tl.trial, data.linsystem)
    cost = 0.0
    ns = @elapsed_ns_if collectsstats(data) ((trial, cost) = linearizesystem!!(fdf!, trial, data.varnext, data.scratch))
    return TrialLinearization(trial, cost, true), withfield(data, Val(:gradients), data.gradients + ns), cost
end

# The iterator's trial linearization, if it holds one
triallinearization(itdata) = nothing

# The linearization at the point the loop moved to: a ready trial linearization swapped in, otherwise one at the current
# point. `linearize!!(tl, data, fdf!)` is the trial linearization's part, from which an iterator that holds one builds
# its own `linearize!!`; the default, for an iterator that holds none, linearizes at the current point.
@inline function linearize!!(itdata, data, fdf!::FDF) where FDF
    data, cost = computelinearization!!(data, fdf!, data.variables)
    return itdata, data, cost
end
@inline function linearize!!(tl::TrialLinearization{Nothing}, data, fdf!::FDF) where FDF
    data, cost = computelinearization!!(data, fdf!, data.variables)
    return tl, data, cost
end
@inline function linearize!!(tl::TrialLinearization, data, fdf!::FDF) where FDF
    if !isset(tl.ready)
        data, cost = computelinearization!!(data, fdf!, data.variables)
        return tl, data, cost
    end
    trial = sharex(tl.trial, data.linsystem)
    return TrialLinearization(data.linsystem, tl.cost, false), withfield(data, Val(:linsystem), trial), tl.cost
end

# The spare system, for whatever prepares a run's systems (`initlinearization!`), or nothing
trialsystem(itdata) = trialsystem(triallinearization(itdata))
trialsystem(::Nothing) = nothing
trialsystem(tl::TrialLinearization) = tl.trial
