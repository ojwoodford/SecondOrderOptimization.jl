# The solver can be named in the options by a Symbol, a StaticSymbol or this enum; the options hold it
# as a StaticSymbol, which is what the linear systems are solved with
@enum OptimizationLinearSolver auto_solver cholesky_solver ldl_solver qr_solver
linsolver_symbol(s::Symbol) = s
linsolver_symbol(s::StaticSymbol) = dynamic(s)
function linsolver_symbol(s::OptimizationLinearSolver)
    s == auto_solver && return :auto
    s == cholesky_solver && return :cholesky
    s == ldl_solver && return :ldl
    return :qr
end

struct OptimizationOptions{S, L, B <: StaticBool, C <: StaticBool}
    reldcost::Float64           # Minimum relative change in cost (either direction) required to avoid termination
    absdcost::Float64           # Minimum absolute change in cost (either direction) required to avoid termination
    dstep::Float64              # Minimum L-infinity norm of the update vector required to avoid termination
    gtol::Float64               # Minimum L-infinity norm of the gradient required to avoid termination
    maxstall::Int               # Maximum number of consecutive iterations without a significant improvement in the best cost before termination
    stalltol::Float64           # Relative improvement in the best cost that counts as significant (0: any improvement, or no rise)
    stallrise::Float64          # sqrt(stalltol), set by the constructor: the largest relative rise a stalled stop may contain
    maxiters::Int               # Maximum number of outer iterations
    maxtime::UInt64             # Maximum optimization time allowed, in nanoseconds
    iterator::StaticSymbol{S}   # Static Symbol of the inner iterator (:newton, :levenbergmarquardt, :levenbergmarquardt_dtd, :dogleg, or a user-defined one)
    linsolver::StaticSymbol{L}  # Static Symbol of the linear solver (:auto, :cholesky, :ldl, :qr)
    callbackchangesstate::B     # True if callback can modify problem state/cost
    collectstats::C             # True to time the run and count its allocations (the counts of evaluations are always kept)

    function OptimizationOptions(reldcost, absdcost, dstep, gtol, maxstall, stalltol, maxiters, maxtime, iterator::StaticSymbol{S}, linsolver::StaticSymbol{L}, callbackchangesstate::B, collectstats::C = True()) where {S, L, B <: StaticBool, C <: StaticBool}
        # The rise bound is derived from stalltol here, once, so the two can never disagree
        return new{S, L, B, C}(reldcost, absdcost, dstep, gtol, maxstall, stalltol, sqrt(stalltol), maxiters, maxtime, iterator, linsolver, callbackchangesstate, collectstats)
    end
end

makestaticbool(x::Union{Bool, StaticBool}) = static(x)

# Termination bitmask constants
const TERMINATION_COST_INF          = 1 << 0
const TERMINATION_COST_NAN          = 1 << 1
const TERMINATION_REL_DCOST         = 1 << 2
const TERMINATION_ABS_DCOST         = 1 << 3
const TERMINATION_STEP_INF          = 1 << 4
const TERMINATION_STEP_NAN          = 1 << 5
const TERMINATION_STEP_SIZE         = 1 << 6
const TERMINATION_MAX_FAILS         = 1 << 7
const TERMINATION_MAX_ITERS         = 1 << 8
const TERMINATION_MAX_TIME          = 1 << 9
const TERMINATION_START_NOT_FINITE  = 1 << 10
const TERMINATION_GRAD_INF          = 1 << 11
const TERMINATION_GRAD_NAN          = 1 << 12
const TERMINATION_GRAD_TOL          = 1 << 13
const TERMINATION_LINSOLVER_FAILED  = 1 << 14
const TERMINATION_STALLED           = 1 << 15   # the last bit below the callback's flags (16 and up)

const SUCCESS_CONVERGENCE_MASK = TERMINATION_REL_DCOST | TERMINATION_ABS_DCOST | TERMINATION_STEP_SIZE | TERMINATION_GRAD_TOL | TERMINATION_STALLED
# Something non-finite: a failure whatever else is set
const NONFINITE_TERMINATION_MASK = TERMINATION_COST_INF | TERMINATION_COST_NAN | TERMINATION_STEP_INF | TERMINATION_STEP_NAN | TERMINATION_GRAD_INF | TERMINATION_GRAD_NAN | TERMINATION_START_NOT_FINITE
# The bits that make a run a failure even with a convergence bit set (see `isconverged`)
const FAILED_CONVERGENCE_MASK = NONFINITE_TERMINATION_MASK | TERMINATION_LINSOLVER_FAILED
# Every bit that is not a convergence criterion. No longer used by `isconverged` (a limit alongside
# a convergence bit is converged); kept for SmoothOptimizerBenchmark, which reads it until it moves
# to `isconverged`.
const FAILURE_TERMINATION_MASK = FAILED_CONVERGENCE_MASK | TERMINATION_MAX_FAILS | TERMINATION_MAX_ITERS | TERMINATION_MAX_TIME

# Each termination bit and the message `show` prints for it
const TERMINATION_REASONS = (
    (TERMINATION_COST_INF,         "Cost is infinite."),
    (TERMINATION_COST_NAN,         "Cost is NaN."),
    (TERMINATION_REL_DCOST,        "Relative change in cost below threshold."),
    (TERMINATION_ABS_DCOST,        "Absolute change in cost below threshold."),
    (TERMINATION_STEP_INF,         "Step contains an infinite value."),
    (TERMINATION_STEP_NAN,         "Step contains a NaN."),
    (TERMINATION_STEP_SIZE,        "Step size below threshold."),
    (TERMINATION_MAX_FAILS,        "Too many iterations without a significant improvement in cost, and the cost did not settle."),
    (TERMINATION_MAX_ITERS,        "Maximum number of outer iterations reached."),
    (TERMINATION_MAX_TIME,         "Maximum allowed computation time exceeded."),
    (TERMINATION_START_NOT_FINITE, "Cost or gradient not finite at the start point."),
    (TERMINATION_GRAD_INF,         "Gradient contains an infinite value."),
    (TERMINATION_GRAD_NAN,         "Gradient contains a NaN."),
    (TERMINATION_GRAD_TOL,         "Gradient norm below threshold."),
    (TERMINATION_LINSOLVER_FAILED, "Linear solver failed to solve the linear system."),
    (TERMINATION_STALLED,          "The best cost improved by less than the stall tolerance over the last iterations."),
)

const LINSOLVER_FAILED = reinterpret(Float64, 0x7ff8000000000001)
const NO_STEP = reinterpret(Float64, 0x7ff8000000000002)

function OptimizationOptions(;
    maxiters=100,
    reldcost=1e-12,
    absdcost=1.e-15,
    dstep=1.e-15,
    gtol=0.0,
    maxstall=3,
    stalltol=1.5e-8,
    maxtime=30.0,
    iterator=:levenbergmarquardt,
    linsolver=:auto,
    callback=nothing,
    iteratordata=nothing,
    callbackchangesstate=False(),
    collectstats=True()
)
    isnothing(callback) || throw(ArgumentError("Callbacks should be passed directly to optimize, not to the options struct."))
    isnothing(iteratordata) || throw(ArgumentError("Iteratordata should not be passed to the options struct."))
    iter_sym = Symbol(iterator)
    validateiterator(iter_sym) # validates iterator symbol
    linsolv_sym = linsolver_symbol(linsolver)
    checklinsolver(linsolv_sym) # validates linear solver symbol
    # Saturate: anything at or beyond the UInt64 nanosecond range means no time limit
    maxtime_s = max(Float64(maxtime), 0.0)
    maxtime_ns = maxtime_s * 1e9 < Float64(typemax(UInt64)) ? UInt64(round(maxtime_s * 1e9)) : typemax(UInt64)
    return OptimizationOptions(
        Float64(reldcost), Float64(absdcost), Float64(dstep), Float64(gtol),
        Int(maxstall), Float64(stalltol), Int(maxiters), maxtime_ns,
        static(iter_sym), static(linsolv_sym),
        makestaticbool(callbackchangesstate),
        makestaticbool(collectstats)
    )
end

struct OptimizationResult
    # Costs
    startcost::Float64                    # The function cost prior to minimization
    bestcost::Float64                     # The lowest function cost achieved
    # Times (nanoseconds)
    timetotal::UInt64                     # Total time taken to run the optimization
    timeinit::UInt64                      # Time to initialize the internal data structures
    timecost::UInt64                      # Time spent computing the cost
    timegradient::UInt64                  # Time spent computing gradients and Hessians
    timesolver::UInt64                    # Time spent solving the linear problems
    # Counts
    niterations::Int                      # Number of outer optimization iterations performed
    costcomputations::Int                 # Number of cost computations performed
    gradientcomputations::Int             # Number of gradient/Hessian computations performed
    linearsolves::Int                     # Number of linear solves performed
    # Termination reason
    termination::Int                      # Bitmask indicating which termination criteria were met
    # Iterator
    iterator::Symbol                      # The iterator that was used, as selected in the options (:dogleg, ...)
    # Allocations
    initallocations::Int                  # Number of separate allocations during initialization
    initallocated::Int                    # Total bytes allocated during initialization
    optimizeallocations::Int              # Number of separate allocations during optimization
    optimizeallocated::Int                # Total bytes allocated during optimization
end

OptimizationResult(data, termination, iterator::Symbol) = OptimizationResult(
    data.startcost,
    data.bestcost,
    data.optimize.time_ns - data.start.time_ns,
    data.init.time_ns - data.start.time_ns,
    data.costs.time_ns,
    data.gradients.time_ns,
    data.solves.time_ns,
    data.iternum,
    data.costs.count,
    data.gradients.count,
    data.solves.count,
    termination,
    iterator,
    data.init.num_allocs - data.start.num_allocs,
    data.init.bytes_allocd - data.start.bytes_allocd,
    data.optimize.num_allocs - data.init.num_allocs,
    data.optimize.bytes_allocd - data.init.bytes_allocd
)

Base.:+(a::OptimizationResult, b::OptimizationResult) = OptimizationResult(
    a.startcost + b.startcost,
    a.bestcost + b.bestcost,
    a.timetotal + b.timetotal,
    a.timeinit + b.timeinit,
    a.timecost + b.timecost,
    a.timegradient + b.timegradient,
    a.timesolver + b.timesolver,
    a.niterations + b.niterations,
    a.costcomputations + b.costcomputations,
    a.gradientcomputations + b.gradientcomputations,
    a.linearsolves + b.linearsolves,
    a.termination | b.termination,
    a.iterator,
    a.initallocations + b.initallocations,
    a.initallocated + b.initallocated,
    a.optimizeallocations + b.optimizeallocations,
    a.optimizeallocated + b.optimizeallocated
)

"""
    isconverged(x::OptimizationResult) -> Bool

Whether the optimization converged: it stopped on at least one convergence criterion, and nothing
went wrong that makes the point it returned untrustworthy.

- **Convergence criteria:** `TERMINATION_REL_DCOST` and `TERMINATION_ABS_DCOST` (an iteration
  changed the cost, in either direction, by less than `reldcost` or `absdcost`),
  `TERMINATION_STEP_SIZE` (the step was below `dstep`), `TERMINATION_GRAD_TOL` (the gradient
  was below `gtol`) and `TERMINATION_STALLED` (the best cost improved by less than `stalltol`
  relative for more than `maxstall` iterations, at least one of them stayed within that band,
  and none rose by more than `sqrt(stalltol)` relative).
  At least one must be set. A stalled run has stopped making progress at the best point it
  found; that is not proof of a minimum (see [`OptimizationOptions`](@ref)).
- **Failures, whatever else is set:** anything non-finite (`TERMINATION_COST_INF`,
  `TERMINATION_COST_NAN`, `TERMINATION_STEP_INF`, `TERMINATION_STEP_NAN`,
  `TERMINATION_GRAD_INF`, `TERMINATION_GRAD_NAN`, `TERMINATION_START_NOT_FINITE`), and
  `TERMINATION_LINSOLVER_FAILED`. So a small step to a point whose cost is not finite is not
  converged, nor is a small gradient at a start point whose cost is not finite.
- **Neither:** a limit (`TERMINATION_MAX_FAILS`, `TERMINATION_MAX_ITERS`, `TERMINATION_MAX_TIME`).
  Alone it is not convergence, but with a convergence criterion the run is converged: one that
  meets a criterion on its last allowed iteration, or whose cost bounces at the minimum until
  `maxstall` is reached, has converged.

To ask why a run stopped, test the exported bit masks against `result.termination`, for example
`result.termination & TERMINATION_MAX_FAILS != 0`. A callback that asked to stop leaves its flags
in `result.termination >> 16`. `show(result)` prints a message for every bit set.
"""
isconverged(x::OptimizationResult) = isconverged_bits(x.termination)
isconverged_bits(t::Integer) = (t & SUCCESS_CONVERGENCE_MASK) != 0 && (t & FAILED_CONVERGENCE_MASK) == 0

# A percentage of a time, 0 when the total is 0 (a run too short to time)
percentof(part, total) = total == 0 ? 0.0 : 100.0 * part / total

function Base.show(io::IO, x::OptimizationResult)
    optimtime = x.timetotal - x.timeinit
    timedoptim = max(x.timecost + x.timegradient + x.timesolver, optimtime)
    cost_change_pct = (x.startcost != 0.0 && isfinite(x.startcost) && isfinite(x.bestcost)) ?
        100.0 * (x.startcost - x.bestcost) / abs(x.startcost) : 0.0
    @printf(io, "SecondOrderOptimization optimization using %s took %s and %d iterations to change the cost from %e to %e (%.2f%% change), requiring:\n",
        iteratorname(x.iterator),
        timestring(x.timetotal), x.niterations, x.startcost, x.bestcost, cost_change_pct)
    @printf(io, "   %s for initialization (%.2f%% of total time, with %d allocations totalling %s), and\n",
        timestring(x.timeinit), percentof(x.timeinit, x.timetotal), x.initallocations, bytesstring(x.initallocated))
    @printf(io, "   %s for optimization (%.2f%% of total time, with %d allocations totalling %s), of which:\n",
        timestring(optimtime), percentof(optimtime, x.timetotal), x.optimizeallocations, bytesstring(x.optimizeallocated))
    @printf(io, "        %d cost computations accounted for %.2f%% of the time,\n",
        x.costcomputations, percentof(x.timecost, timedoptim))
    @printf(io, "        %d gradient computations accounted for %.2f%%, and\n",
        x.gradientcomputations, percentof(x.timegradient, timedoptim))
    @printf(io, "        %d linear solver computations accounted for %.2f%%.\n",
        x.linearsolves, percentof(x.timesolver, timedoptim))
    if 0 != x.termination;            println(io, "Reason(s) for termination:"); end
    for (bit, message) in TERMINATION_REASONS
        0 != x.termination & bit && println(io, "   ", message)
    end
    userflags = x.termination >> 16
    if 0 != userflags; println(io, "   Terminated by user-defined callback, with flags: ", string(userflags, base=2)); end
    statscollected(x) || println(io, "Statistics were not collected (collectstats = false): the times and allocations above are zero.")
end

# Whether the run collected statistics: a run that did has a positive total time, as two readings of the clock around
# any work differ, and one that did not has every time and allocation field zero
statscollected(x::OptimizationResult) = !(x.timetotal == 0 && x.timeinit == 0 && x.timecost == 0 && x.timegradient == 0 &&
    x.timesolver == 0 && x.initallocations == 0 && x.initallocated == 0 && x.optimizeallocations == 0 && x.optimizeallocated == 0)

# The loop's state: an immutable value (improvements.md item 19, stage 3). A function that changes it returns a new one
# (`withfield`), and every caller uses what is returned. The gradient and the step are values (with a static system) or
# references (arrays, changed in place); so are the variables. The linear system is not in the state: it is large, and a
# state that held a static one would copy it at each change. The loop hands it to the iterator beside the state.
struct OptimizationInternal{G, VarType, C <: StaticBool, S}
    # Costs
    startcost::Float64
    bestcost::Float64
    # Times (nanoseconds)
    start::Stats
    init::Stats
    optimize::Stats
    # Stats for key computations
    costs::TimeCounter
    gradients::TimeCounter
    solves::TimeCounter
    iternum::Int
    gradient::G
    step::G
    variables::VarType
    varnext::VarType
    varbest::VarType
    varbestvalid::WordFlag
    # Storage the adapter fills when an in-place `fdf!` meets a value system (iteratorinterface.jl), or nothing: owned
    # by the state, so that a linearization allocates nothing whether or not `fdf!` is inlined
    scratch::S
end
# `collectstats` from the options: whether the run is timed and its allocations counted; `lin`, the linearization the
# run calls, decides the adapter's storage
function OptimizationInternal(ls, x0::VarType, startstats=Stats(), ::C=True(), lin=nothing) where {VarType, C <: StaticBool}
    gradient, step = zerovector(ls), zerovector(ls)
    scratch = adapterscratch(fillsbyvalue(ls), lin, ls)
    return OptimizationInternal{typeof(gradient), VarType, C, typeof(scratch)}(0.0, 0.0, startstats, Stats(0), Stats(0), TimeCounter(), TimeCounter(),
                                                                              TimeCounter(), 0, gradient, step, x0, copyvars(x0), x0, false, scratch)
end

# `x` with its field `F` replaced by `v`: a new value of the same type (the loop's state, an iterator's data)
@generated function withfield(x::T, ::Val{F}, v) where {T, F}
    args = [f === F ? :v : :(getfield(x, $(QuoteNode(f)))) for f in fieldnames(T)]
    return Expr(:block, Expr(:meta, :inline), :($T($(args...))))
end

# Whether the run collects statistics (the options' `collectstats`)
collectsstats(::OptimizationInternal{G, V, C}) where {G, V, C} = C()
# The snapshot of the time and the allocation counters at a point of the run, or, without statistics, the start's (so
# that every difference is zero)
snapshot(data::OptimizationInternal) = dynamic(collectsstats(data)) ? Stats() : data.start
# The start's snapshot: without statistics the clock alone (for `storecostscallback`'s times), and no allocation counts
startsnapshot(::True) = Stats()
startsnapshot(::False) = Stats(0, 0, Base.time_ns())

# The state at the start of a run on `x0`, from a state built for the same structure: the counters cleared, and the
# variable buffers chosen so that none of them is `x0`
function reset!!(data::OptimizationInternal{G, V, C, S}, x0, startstats) where {G, V, C, S}
    variables, varnext, varbest = data.variables, data.varnext, data.varbest
    if x0 === varnext
        variables, varnext = varnext, variables
    elseif isset(data.varbestvalid) && x0 === varbest
        variables, varbest = varbest, variables
    else
        variables = x0
    end
    varnext = syncvars!(varnext, x0)
    varbest = isset(data.varbestvalid) ? syncvars!(varbest, x0) : x0
    return OptimizationInternal{G, V, C, S}(0.0, 0.0, startstats, Stats(0), Stats(0), TimeCounter(), TimeCounter(), TimeCounter(), 0,
                                            data.gradient, data.step, variables, varnext, varbest, data.varbestvalid, data.scratch)
end
