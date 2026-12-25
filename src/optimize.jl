const AnyObjective = Union{HessianObjective, JacobianObjective}

function optimize!(
    x0,
    obj::AnyObjective,
    options::OptimizationOptions = OptimizationOptions();
    callback::CB = nullcallback,
    workspace::WS = nothing,
    startstats::Union{Stats, Nothing} = nothing
) where {CB, WS}
    ismutablevar(x0) || throw(ArgumentError("optimize! updates x0 in place, but a $(typeof(x0)) cannot be updated in place. Use `x, result = optimize(x0, obj, options)` instead."))
    _, result = optimize_internal!(x0, obj, options, callback, workspace, startstats)
    return result
end

function optimize(
    x0,
    obj::AnyObjective,
    options::OptimizationOptions = OptimizationOptions();
    callback::CB = nullcallback,
    workspace::WS = nothing,
    startstats::Union{Stats, Nothing} = nothing
) where {CB, WS}
    return optimize_internal!(copyvars(x0), obj, options, callback, workspace, startstats)
end

# What differs between the objective kinds: the checks at entry, the checks before a linear
# system is built, the linear system, the structure the workspace is keyed on, and the function
# the iterators call to linearize, `fdf!(g, A, x)`
# LSMR works on a Jacobian. On the normal equations it would work with HᵀH, squaring the
# condition number a second time (M10), so a HessianObjective rejects it.
function checkentry(x, obj::HessianObjective, options::OptimizationOptions)
    dynamic(options.linsolver) === :lsmr && throw(ArgumentError("linsolver = :lsmr is only for a JacobianObjective: it solves the least-squares problem in J. On the normal equations of a HessianObjective it would square their condition number again; use :cg or :minres there."))
    return nothing
end
checkentry(x, obj::JacobianObjective, options::OptimizationOptions) = checkobjective(x, obj, options)
function checkbuild(x, obj::HessianObjective)
    checkhessian(obj.H, dynamic(nvars(x)))
    checkstatic(x, obj)
    return nothing
end
# A value linearization needs a static system: H = nothing with a static x0 (the optimizer's static rule), or a static
# prototype. A constant Hessian needs one of this package's systems, whose solves leave `A` as it is: not another
# package's prototype.
hasstaticsystem(x, obj::HessianObjective) = isnothing(obj.H) ? usesstaticsystem(x) : obj.H isa StaticMatrix
function checkstatic(x, obj::HessianObjective)
    !dynamic(obj.constanthessian) || obj.H isa Union{Nothing, AbstractMatrix} || throw(ArgumentError("constanthessian = static(true) " *
        "needs a static, dense or sparse Hessian: H = nothing or a matrix, not a $(typeof(obj.H)); leave the Hessian undeclared instead."))
    return nothing
end
function checkstatic(x, obj::HessianObjective{<:Any, <:ValueLinearization})
    hasstaticsystem(x, obj) || throw(ArgumentError("A ValueLinearization needs a static " *
        "linear system: x0 of static size with at most $MAX_STATIC_SYSTEM variables and H = nothing, or a static Hessian prototype " *
        "(an SMatrix or MMatrix). Here x0 is a $(typeof(x)) and H a $(typeof(obj.H)); use an in-place fdf!(g, H, x) instead."))
    return nothing
end
checkbuild(x, obj::JacobianObjective) = nothing
# The linear system for the variables `x`: the optimizer decides its size and whether it is static
# (`systemsize`), and the prototype its storage
# and, for a constant Hessian, whether it keeps its factor, which the undamped solves of a run then share.
objective_linearsystem(x, obj::HessianObjective, linsolver) = hessian_linearsystem(x, obj.H, linsolver, obj.constanthessian)
objective_linearsystem(x, obj::JacobianObjective, linsolver) = makejacobiansystem(obj.J, systemsize(x), linsolver)
hessian_linearsystem(x, H, linsolver) = hessian_linearsystem(x, H, linsolver, False())
hessian_linearsystem(x, ::Nothing, linsolver, keepfactor) = makehessiansystem(systemsize(x), linsolver; keepfactor)
hessian_linearsystem(x, H, linsolver, keepfactor) = makehessiansystem(H, linsolver; keepfactor)
hessian_linearsystem(x, ::Nothing, linsolver, ::False) = makehessiansystem(systemsize(x), linsolver)
hessian_linearsystem(x, H, linsolver, ::False) = makehessiansystem(H, linsolver)
objective_structure(obj::HessianObjective) = hessian_structure(obj.constanthessian, obj.H)
hessian_structure(::False, H) = H
hessian_structure(::True, H) = ConstantHessianStructure(H)
objective_structure(obj::JacobianObjective) = jacobian_structure(obj.J)
jacobian_structure(J::Integer) = JacobianStructureKey(jacobian_nrows(J))
jacobian_structure(J::Matrix) = JacobianStructureKey(jacobian_nrows(J), eltype(J))
jacobian_structure(J::SparseMatrixCSC) = SparseJacobianPattern(J)
jacobian_structure(J) = JacobianPrototypeKey(structurekey(J))
linearizer(obj::HessianObjective) = hessian_linearizer(obj.constanthessian, obj.fdf!)
hessian_linearizer(::False, fdf!) = fdf!
hessian_linearizer(::True, fdf!) = ConstantHessian(fdf!)
linearizer(obj::JacobianObjective) = JacobianLinearize(obj.resjac!)

# How the iterators and the outer loop drive a Jacobian system unchanged: they call
# `fdf!(g, getA(ls), x)`, and this wrapper turns that into `resjac!(r, J, x)` on the storage's
# J and r, then has the storage form g = Jᵀr and invalidate what it computed from the old J and r
struct JacobianLinearize{RJ}
    resjac!::RJ
end
function (t::JacobianLinearize)(g::AbstractVector, A, x)
    cost = t.resjac!(getr(A), getJ(A), x)
    gradient!(g, A)
    markstale!(A)
    return cost
end

# What a run with a reused workspace must set up before it starts: for a JacobianObjective, the
# Jacobian storage (see `initjacobian!`)
initlinearization!(cached, obj::HessianObjective) = nothing
function initlinearization!(cached::RunCache, obj::JacobianObjective)
    initjacobian!(cached.ls, obj.J)
    initjacobian!(trialsystem(cached.itdata), obj.J)
    return nothing
end

# The start of a run with a reused workspace. Every J the run uses (the main system's, and the
# trial system's if the iterator has one) must start as the J a fresh run would: the prototype as
# handed, or zeros for an integer m. A cached J holds the previous run's entries, so it is set
# from the prototype (never written itself). r needs nothing: resjac! sets every entry.
initjacobian!(::Nothing, J) = nothing
initjacobian!(::Nothing, ::Integer) = nothing
function initjacobian!(ls, ::Integer)
    A = getA(ls)
    fill!(getJ(A), 0.0)
    markstale!(A)
    return ls
end
function initjacobian!(ls, P)
    A = getA(ls)
    J = getJ(A)
    J === P || copyprototype!(J, P)
    markstale!(A)
    return ls
end
# A reused workspace's J has the prototype's pattern (the workspace key checks it), so for a sparse J
# only the values are set
copyprototype!(J, P) = copyto!(J, P)
copyprototype!(J::SparseMatrixCSC, P::SparseMatrixCSC) = copyto!(nonzeros(J), nonzeros(P))

# The iterator's spare linear system, for reusing the trial linearization, or `nothing`, is `trialsystem`, read from
# the iterator's `triallinearization` (triallinearization.jl)
# The system a workspace caches. For a JacobianObjective it owns its Jacobian storage, a copy of the
# prototype: were it the prototype itself, a later run with another prototype would set this one's
# contents, and a run handed this prototype again would start from the other's.
workspace_linearsystem(x, obj::HessianObjective, linsolver) = objective_linearsystem(x, obj, linsolver)
workspace_linearsystem(x, obj::JacobianObjective, linsolver) = makejacobiansystem(workspace_prototype(obj.J), systemsize(x), linsolver)
workspace_prototype(J) = copy(J)
workspace_prototype(m::Integer) = m

# Runs on `x` (updated in place when it is mutable) and returns `(x, result)`
function optimize_internal!(x, obj::AnyObjective, options::OptimizationOptions, callback::CB, workspace::WS, givenstats::Union{Stats, Nothing}) where {CB, WS}
    # The snapshot at the start: the one given, or now's (without statistics, the clock alone)
    startstats = something(givenstats, startsnapshot(options.collectstats))
    checkentry(x, obj, options)
    structure = objective_structure(obj)
    if !isnothing(workspace) && workspacevalid(workspace, x, options, structure)
        cached = something(workspace.data)
        initlinearization!(cached, obj)
        return run_cached_optimize!(cached, x, obj.f, linearizer(obj), options, callback, startstats)
    else
        checkbuild(x, obj)
        ls = isnothing(workspace) ? objective_linearsystem(x, obj, options.linsolver) : workspace_linearsystem(x, obj, options.linsolver)
        return run_new(ls, x, obj, options, callback, workspace, structure, startstats)
    end
end
# The run on a new system. Where the system's type is decided at run time (a static Jacobian system's size, a Schur
# system's eliminated block), a direct call was inferred for an abstract system, compiling the whole loop for abstract
# types too (invalidated whenever a package adds a method to a function of Base). There the run goes through a barrier,
# placed before the state is built so that only the system and the arguments are boxed; where the system's type is
# inferred, the call is direct. Which applies is decided at compile time, from the inferred type of the system.
function run_new(ls, x, obj::AnyObjective, options::OptimizationOptions, callback::CB, workspace::WS, structure, startstats::Stats) where {CB, WS}
    if isconcretetype(new_systemtype(x, obj, options, workspace))
        return run_new!(ls, x, obj, options, callback, workspace, structure, startstats)
    end
    return Base.inferencebarrier(run_new!)(ls, x, obj, options, callback, workspace, structure, startstats)::Tuple{typeof(x), OptimizationResult}
end
new_systemtype(x, obj, options, ::Nothing) = Base.promote_op(objective_linearsystem, typeof(x), typeof(obj), typeof(options.linsolver))
new_systemtype(x, obj, options, workspace) = Base.promote_op(workspace_linearsystem, typeof(x), typeof(obj), typeof(options.linsolver))
# A new run's state, and the iterator's data
function newrun(ls, x, startstats, lin, options)
    data = OptimizationInternal(ls, x, startstats, options.collectstats, lin)
    return data, construct(options.iterator, iteratorsystem(lin, ls), options.callbackchangesstate)
end
function run_new!(ls, x, obj::AnyObjective, options::OptimizationOptions, callback::CB, workspace::WS, structure, startstats::Stats) where {CB, WS}
    data, iteratedata = newrun(ls, x, startstats, linearizer(obj), options)
    if !isnothing(workspace)
        cache = RunCache(data, iteratedata, ls)
        storeworkspace!(workspace, cachekey(x, options, structure), cache)
        workspace.data === cache && return run_first_cached!(cache, data, iteratedata, ls, x, obj.f, linearizer(obj), options, callback)
    end
    return run_optimize(data, iteratedata, ls, x, obj.f, linearizer(obj), options, callback)
end

# A run on a workspace: its state is built round what the workspace caches. Of what the run leaves, only the variable
# buffers are cached again (a best-point buffer allocated in the run is there for the next run); everything else that
# owns storage (a mutable system and its trial copy, the gradient, the step, the iterators' arrays) is among the objects
# the cache holds, and values (a static system, static variables) are rebuilt by `reset!!`, so they need not come back from the run
function run_cached_optimize!(cached::RunCache, x, f::F, fdf!::FDF, options::OptimizationOptions, callback::CB, startstats::Stats) where {F, FDF, CB}
    data = reset!!(cached.data, x, startstats)
    iteratedata = reset!!(cached.itdata)
    xr, result, buffers = run_optimize!(data, iteratedata, cached.ls, x, f, fdf!, options, callback)
    cachebuffers!(cached, buffers)
    return xr::typeof(x), result::OptimizationResult
end
# The first run on a new workspace, out of line, so that the entry point's common path (a reused workspace) stays small
@noinline function run_first_cached!(cache::RunCache, data, iteratedata, ls, x, f::F, fdf!::FDF, options::OptimizationOptions, callback::CB) where {F, FDF, CB}
    xr, result, buffers = run_optimize!(data, iteratedata, ls, x, f, fdf!, options, callback)
    cachebuffers!(cache, buffers)
    return xr::typeof(x), result::OptimizationResult
end
function run_optimize(data, iteratedata, ls, x, f::F, fdf!::FDF, options::OptimizationOptions, callback::CB) where {F, FDF, CB}
    xr, result, _ = run_optimize!(data, iteratedata, ls, x, f, fdf!, options, callback)
    return xr::typeof(x), result::OptimizationResult
end
# The variable buffers a run leaves, for the cache: nothing when the variables are values (nothing to keep), so that the
# run's final state need not outlive its loop
runbuffers(data::OptimizationInternal{G, V}) where {G, V} = isbitstype(V) ? nothing : (data.varnext, data.varbest, data.varbestvalid)
cachebuffers!(cached::RunCache, ::Nothing) = cached
function cachebuffers!(cached::RunCache, (varnext, varbest, varbestvalid))
    d = cached.data
    cached.data = withfield(withfield(withfield(d, Val(:varnext), varnext), Val(:varbest), varbest), Val(:varbestvalid), varbestvalid)
    return cached
end

# Runs the loop, writes the solution into `x` (rebuilt when immutable), and returns `(x, result, buffers)`: the variable
# buffers of the final state, chosen so that none of them is `x`, for a workspace to cache (`runbuffers`). Where the system's
# type is known only at run time (a static Jacobian system's size), the state's is too, so the callers assert the types
# of what they return: `x`'s own, and an `OptimizationResult`.
function run_optimize!(data::D, iteratedata::ID, ls::LS, x, f::F, fdf!::FDF, options::OptimizationOptions, callback::CB) where {D, ID, LS, F, FDF, CB}
    data = withfield(data, Val(:init), snapshot(data))
    data, iteratedata, converged = optimizeloop!!(data, iteratedata, ls, f, fdf!, options, callback)
    data = withfield(data, Val(:optimize), snapshot(data))
    if data.variables !== x
        x = syncvars!(x, data.variables)
        if data.varnext === x
            data = withfield(data, Val(:varnext), data.variables)
        end
        if isset(data.varbestvalid) && data.varbest === x
            data = withfield(data, Val(:varbest), data.variables)
        end
        data = withfield(data, Val(:variables), x)
    end
    return x, OptimizationResult(data, converged, dynamic(options.iterator)), runbuffers(data)
end

# A callback returned a cost other than the one it was given, which only a callback that changes the
# state may do. (Out of line, so that the loop does not build the message.)
@noinline callbackchangedcost(given, returned) = throw(ArgumentError("The callback changed the cost (from $given to $returned), but callbackchangesstate is false. A callback that changes the variables or the cost needs OptimizationOptions(callbackchangesstate = true)."))

# The loop. The state `data`, the iterator's data and the linear system (a value, or a reference to a mutable system) are
# passed and returned: the loop rebinds what each function returns, and returns the first two with the termination bits.
@inline function optimizeloop!!(data::D, iteratedata::ID, system::LS, f::F, lin::FDF, options::OptimizationOptions, callback::CB) where {D, ID, LS, F, FDF, CB}
    stoptime = typemax(UInt64) - options.maxtime <= Base.time_ns() ? typemax(UInt64) : Base.time_ns() + options.maxtime
    stalls = 0       # consecutive iterations without a significant improvement of the best cost
    rose = false    # whether the previous iteration raised the cost (for the best-point bookkeeping)

    data, ls, cost = @inline firstlinearization!!(data, system, lin, iteratedata, options.linsolver)
    fdf! = laterlinearization(lin)   # what every linearization of the run after the first calls
    data = withfield(withfield(data, Val(:startcost), cost), Val(:bestcost), cost)
    refcost = cost  # the best cost when `stalls` was last reset
    lowsince = Inf  # the lowest cost of the iterations since then (excluding the one that reset it)
    highsince = -Inf # and the highest

    converged = 0
    converged |= isinf(cost)                                         << 0
    converged |= isnan(cost)                                         << 1
    maxgrad = maximum(abs, getgradient(data))::Float64
    converged |= isinf(maxgrad)                                      << 11
    converged |= isnan(maxgrad)                                      << 12
    converged |= (converged != 0)                                    << 10
    converged |= (data.iternum >= options.maxiters)                  << 8
    converged |= (maxgrad < options.gtol)                            << 13

    while converged == 0
        data = withfield(data, Val(:iternum), data.iternum + 1)
        iteratedata, data, ls, cost_ = @inline iterate!!(iteratedata, data, ls, f, fdf!, options)
        # The sentinels are NaNs with their own bit patterns; any other NaN is a trial point's cost, handled below
        # (NO_STEP: no step to test and no trial point to move to or show the callback)
        if isnan(cost_)
            converged |= (cost_ === LINSOLVER_FAILED) << 14
            converged |= (cost_ === NO_STEP)          << 1
            if converged != 0
                break
            end
        end
        cost, terminate = callback(cost_, data.varnext, data, iteratedata)
        dynamic(options.callbackchangesstate) || isequal(cost, cost_) || callbackchangedcost(cost_, cost)

        dcost = data.bestcost - cost
        # An accepted step (the cost did not rise) that the iterator restricted is small because of
        # its safeguard, not because the run has converged: its size and relative cost change are not
        # tested. The absolute change still is: at the rounding floor of a minimum the step an
        # iterator takes is often restricted (a Cauchy step, a shifted solve, LM's damping), and
        # there the cost no longer changes
        unrestricted = !(dcost >= 0 && restrictedstep(iteratedata))
        if dcost >= 0
            data = withfield(data, Val(:bestcost), cost)
            rose = false
            # A significant improvement resets the stall counter. With stalltol = 0 every iteration
            # that does not raise the cost resets it (refcost then always equals bestcost), so
            # maxstall counts consecutive rises, as before stalltol existed.
            if cost <= refcost - options.stalltol * abs(refcost)
                refcost = cost
                lowsince = Inf
                highsince = -Inf
                stalls = 0
            else
                stalls += 1
                lowsince = min(lowsince, cost)
                highsince = max(highsince, cost)
            end
        else
            dcost = -dcost # Avoid bouncing around a local minimum
            stalls += 1
            lowsince = min(lowsince, cost)
            highsince = max(highsince, cost)
            if !rose     # the first rise since the best cost: keep the best point
                rose = true
                if !isset(data.varbestvalid)
                    data = withfield(withfield(data, Val(:varbest), copyvars(data.variables)), Val(:varbestvalid), true)
                else
                    data = swapvars(data, Val(:variables), Val(:varbest))
                end
            end
        end

        data = swapvars(data, Val(:variables), Val(:varnext))

        maxstep = maximum(abs, getstep(data))::Float64
        converged |= isinf(cost)                                         << 0
        converged |= isnan(cost)                                         << 1
        converged |= (unrestricted && dcost < abs(data.bestcost) * options.reldcost) << 2
        converged |= (dcost < options.absdcost)                          << 3
        converged |= isinf(maxstep)                                      << 4
        converged |= isnan(maxstep)                                      << 5
        converged |= (unrestricted && maxstep < options.dstep)           << 6
        if stalls > options.maxstall
            # Stalled (converged) if the cost has settled: some iteration since the last significant
            # improvement stayed within the stall band above refcost, and none rose by more than
            # stallrise = sqrt(stalltol). Otherwise too many rises (failure). The lowest such cost, not
            # the last, decides settling, so that a run bouncing at its minimum by about the band's
            # width is not classified by its last bounce; the highest keeps a run whose cost jumps
            # (divergence after one insignificant improvement) from being called converged. With
            # stalltol = 0 every iteration counted is a rise, so this is max_fails, as before.
            settled = lowsince <= (refcost + options.stalltol * abs(refcost)) && highsince <= (refcost + options.stallrise * abs(refcost))
            converged |= settled ? TERMINATION_STALLED : TERMINATION_MAX_FAILS
        end
        converged |= (data.iternum >= options.maxiters)                  << 8
        # No clock read when there is no time limit (value-passing-interface.md, decision 5): the read is a call, round
        # which whatever the loop holds in registers is spilled
        converged |= (stoptime != typemax(UInt64) && Base.time_ns() > stoptime) << 9
        converged |= terminate                                           << 16
        if converged != 0
            break
        end

        iteratedata, data, ls, _ = @inline linearize!!(iteratedata, data, ls, fdf!)
        maxgrad = maximum(abs, getgradient(data))::Float64
        converged |= isinf(maxgrad)                                      << 11
        converged |= isnan(maxgrad)                                      << 12
        converged |= (maxgrad < options.gtol)                            << 13
    end

    if !(data.bestcost >= cost)
        data = swapvars(data, Val(:variables), Val(:varbest))
    end
    return data, iteratedata, converged
end

# The state with two of its variable buffers exchanged
@inline swapvars(data, a::Val{A}, b::Val{B}) where {A, B} = withfield(withfield(data, a, getfield(data, B)), b, getfield(data, A))
