# The zero of a step entry, for a zero step
zerostep(_) = 0.0

# An iterator exists if it has a display name: each iterator defines `iteratorname` beside its
# `construct`, `reset!!` and `iterate!!`. The names accepted are found from those methods.
iteratorname(::StaticSymbol) = nothing
iteratorname(s::Symbol) = iteratorname(static(s))

function knowniterators()
    syms = Symbol[]
    for m in methods(iteratorname)
        T = Base.unwrap_unionall(m.sig).parameters[2]
        T isa DataType && T <: StaticSymbol && T.parameters[1] isa Symbol && push!(syms, T.parameters[1])
    end
    return sort!(syms)
end

function validateiterator(s::Symbol)
    isnothing(iteratorname(s)) || return nothing
    throw(ArgumentError("Unknown iterator: :$s. The iterators are " * join((":$x" for x in knowniterators()), ", ", " and ") * "."))
end

# The first retry when an undamped Newton solve fails: a shift of eps·max_diag, eps that of the system's element type
# (at least the solver's `dampingfloor`, at which a positive-definite matrix solves). It cures a failure that came
# from rounding alone in an ill-conditioned matrix that is positive definite, without the larger
# shift below making the step negligible. If it fails, the matrix is not positive definite, and the
# shifted retry below runs as before.
@inline function probe_shift!!(data, ls, options)
    md = maxdiagonal(ls)
    (isfinite(md) && md > 0) || return data, false
    return solvestep!!(data, ls, options, max(dampingfloor(ls), Float64(eps(systemeltype(ls)))) * md)
end

# First diagonal shift tried when an undamped Newton solve fails. `max_diag` is NaN if the
# diagonal holds a NaN, and a solve ignores a NaN shift, so fall back to a fixed value.
@inline function initial_shift(ls)
    md = maxdiagonal(ls)
    return isfinite(md) ? max(md * 1e-4, 1e-6) : 1e-6
end

# The Newton step, shared by Newton and dogleg: the undamped solve, and if it fails the probe and then up to
# `maxshifts` growing diagonal shifts (none for a non-finite matrix, which damping cannot repair).
# Returns the state, whether a solve succeeded and whether the undamped one failed.
@inline function newtonstep!!(data, ls, options, maxshifts::Int)
    data, ok = solvestep!!(data, ls, options)
    ok && return data, true, false
    return shiftednewtonstep!!(data, ls, options, maxshifts)
end
@inline function shiftednewtonstep!!(data, ls, options, maxshifts::Int)
    data, ok = probe_shift!!(data, ls, options)
    mu = initial_shift(ls)
    shifts = systemisfinite(ls) ? maxshifts : 0
    while !ok && shifts > 0
        shifts -= 1
        data, ok = solvestep!!(data, ls, options, mu)
        mu *= 4.0
    end
    return data, ok, true
end

# Whether the step the iterator last returned was restricted: shortened or damped by the
# iterator's safeguard rather than taken as its model's minimiser. The loop does not read a small
# step or a small change in cost after an accepted restricted step as convergence. Each iterator
# records it for the step it returns; an iterator that records nothing is never restricted.
restrictedstep(iteratedata) = false   # COV_EXCL_LINE: runs (test/edgepaths.jl), but a constant-result method is called without running its body, so coverage never counts it

# Whether the iterator makes undamped solves, for which a constant Hessian's factor is worth computing once and keeping
solvesundamped(iteratedata) = True()

# Newton optimization: a step is restricted when its solve needed a diagonal shift. With callbackchangesstate = false
# Newton always moves to its trial point, so it linearizes there at once (`linearizetrial!!`) and its `linearize!!`
# returns that cost; otherwise it evaluates the cost alone.
struct NewtonData{R <: StaticBool}
    cost::Float64         # the cost at the last trial point, when relinearizing
    restricted::WordFlag
    relinearize::R
    NewtonData(cost, restricted, relinearize::R) where {R <: StaticBool} = new{R}(cost, restricted, relinearize)
end
iteratorname(::StaticSymbol{:newton}) = "Newton"
construct(::StaticSymbol{:newton}, ls, callbackchangesstate::StaticBool) = NewtonData(0.0, false, !callbackchangesstate)
reset!!(nd::NewtonData) = NewtonData(nd.cost, false, nd.relinearize)
restrictedstep(nd::NewtonData) = isset(nd.restricted)

@inline function iterate!!(nd::NewtonData, data, ls, f::F, fdf!::FDF, options::OptimizationOptions) where {F, FDF}
    # `newtonstep!!`, with the retries out of line: they are rare, and their two solves slow a small system's common path
    # when inlined there (dogleg's is faster with them inlined)
    data, ok = solvestep!!(data, ls, options)
    restricted = !ok
    if !ok
        data, ok, _ = @noinline shiftednewtonstep!!(data, ls, options, 30)
    end
    ok || return NewtonData(nd.cost, restricted, nd.relinearize), data, ls, LINSOLVER_FAILED
    data = settrial!!(data)
    if dynamic(nd.relinearize)
        data, ls, cost = linearizetrial!!(data, ls, fdf!)
        return NewtonData(cost, restricted, nd.relinearize), data, ls, cost
    end
    data, cost = trialcost!!(data, f)
    return NewtonData(nd.cost, restricted, nd.relinearize), data, ls, cost
end

@inline linearize!!(nd::NewtonData{True}, data, ls, fdf!::FDF) where FDF = (nd, data, ls, nd.cost)

# Dogleg optimization
struct DoglegData{T, TL <: TrialLinearization}
    trustradius::Float64
    maxtrustradius::Float64
    cauchy::T
    newton::T
    tl::TL                      # the trial linearization, reused when the trial point is accepted
    restricted::WordFlag        # the step returned was not the full Newton point of an unshifted solve
    DoglegData(trustradius, maxtrustradius, cauchy::T, newton::T, tl::TL, restricted) where {T, TL} =
        new{T, TL}(trustradius, maxtrustradius, cauchy, newton, tl, restricted)
end

DoglegData(ls, maxtrustradius::Float64 = 1e10, callbackchangesstate::StaticBool = True()) =
    DoglegData(0.0, maxtrustradius, similarstep(ls), similarstep(ls), TrialLinearization(ls, callbackchangesstate), false)

iteratorname(::StaticSymbol{:dogleg}) = "Dogleg"
construct(::StaticSymbol{:dogleg}, ls, callbackchangesstate::StaticBool) = DoglegData(ls, 1e10, callbackchangesstate)
reset!!(dd::DoglegData) = DoglegData(0.0, dd.maxtrustradius, dd.cauchy, dd.newton, reset!!(dd.tl), false)
restrictedstep(dd::DoglegData) = isset(dd.restricted)
triallinearization(dd::DoglegData) = dd.tl

@inline function iterate!!(dd::DoglegData, data, ls, f::F, fdf!::FDF, options::OptimizationOptions) where {F, FDF}
    tl = discardtrial!!(dd.tl)
    trustradius, cauchy, newton = dd.trustradius, dd.cauchy, dd.newton
    # The data an iteration returns
    out(trustradius, cauchy, newton, tl, restricted) = DoglegData(trustradius, dd.maxtrustradius, cauchy, newton, tl, restricted)
    gradient = getgradient(data)

    gHg = curvature(ls, gradient)
    if !isfinite(gHg)
        return out(trustradius, cauchy, newton, tl, false), data, ls, NO_STEP
    end
    gnorm2 = sqnorm(gradient)
    if gnorm2 == 0
        # Stationary point: zero step (outer loop terminates on dstep/reldcost)
        data = setstep!!(zerostep, data, getstep(data))
        data = settrial!!(data)
        return out(trustradius, cauchy, newton, tl, false), data, ls, getbestcost(data)
    end
    gnorm = sqrt(gnorm2)

    # Cauchy point: exact model minimiser along -g, exists only for positive curvature
    cauchy_a = 0.0
    cauchy_norm = Inf
    if gHg > 0
        cauchy_a = gnorm2 / gHg
        cauchy_norm = cauchy_a * gnorm
        if isfinite(cauchy_norm)
            cauchy = let a = cauchy_a
                map!!(gi -> (-a) * gi, cauchy, gradient)
            end
        end
    end
    cauchy_ok = isfinite(cauchy_norm)

    # Newton step, with the same shifted-retry fallback as Newton
    newton_norm = Inf
    newton_pred = 0.0
    newton_valid = false
    data, ok, shifted = newtonstep!!(data, ls, options, 20)
    if ok
        newton = map!!(identity, newton, getstep(data))
        newton_norm = fast_norm(newton)
        newton_dot_g = fast_dot(gradient, newton)
        if isfinite(newton_norm) && newton_dot_g < 0
            # Validity = positive predicted model reduction under the true (undamped) H
            newton_pred = -predictedchange(data, ls, newton)
            newton_valid = isfinite(newton_pred) && newton_pred > 0
        end
    end

    # Scale-free initial radius
    if !(trustradius > 0) || !isfinite(trustradius)
        if newton_valid
            r = newton_norm
        elseif cauchy_ok
            r = cauchy_norm
        else
            md = maxdiagonal(ls)
            r = (isfinite(md) && md > 0) ? gnorm / md : 1.0
        end
        trustradius = min(r, dd.maxtrustradius)
    end

    cost_ = getbestcost(data)
    noise = 10 * eps(Float64) * abs(getbestcost(data))
    inner_iters = 0
    while true
        inner_iters += 1
        Δ = trustradius
        step_norm = Δ
        pred_red = NaN
        fullnewton = false

        if newton_valid && newton_norm <= Δ
            # Full Newton step inside the region
            fullnewton = true
            data = setstep!!(identity, data, newton)
            step_norm = newton_norm
            pred_red = newton_pred
        elseif !cauchy_ok || cauchy_norm >= Δ
            # Truncated gradient step (also covers negative curvature)
            s = Δ / gnorm
            data = let s = s
                setstep!!(gi -> (-s) * gi, data, gradient)   # (a `let`, so that the closure does not box `s`)
            end
            pred_red = s * (gnorm2 - 0.5 * s * gHg)
        elseif newton_valid
            # Dogleg: cauchy_norm < Δ < newton_norm
            data = setstep!!(-, data, newton, cauchy)
            x = getstep(data)
            aw = sqnorm(x)
            c0 = fast_dot(cauchy, x)
            trsq = Δ * Δ - cauchy_norm * cauchy_norm
            tau = 0.0
            if aw > 0 && isfinite(trsq) && trsq > 0
                disc = sqrt(c0 * c0 + aw * trsq)
                tau = c0 <= 0 ? (-c0 + disc) / aw : trsq / (c0 + disc)
                tau = clamp(tau, 0.0, 1.0)
            end
            # tau > 0, so the step ends on the boundary (step_norm = Δ): cauchy_norm < Δ ≤ maxtrustradius keeps trsq
            # finite and positive, and aw * trsq could only overflow for a Newton step some 1e144 long
            data = let tau = tau
                setstep!!((xi, ci) -> xi * tau + ci, data, x, cauchy)
            end
            pred_red = -predictedchange(data, ls, getstep(data))
        else
            # Newton unavailable: full Cauchy step
            data = setstep!!(identity, data, cauchy)
            step_norm = cauchy_norm
            pred_red = 0.5 * cauchy_a * gnorm2
        end

        x = getstep(data)
        step_sz = maximum(abs, x)::Float64   # finite: every step above is built from finite parts

        data = settrial!!(data, x)
        # On the first trial, linearize at the trial point too if the step is likely to be accepted
        likely = inner_iters == 1 && pred_red >= abs(getbestcost(data)) * options.reldcost
        tl, data, cost_ = trialcost!!(tl, data, f, fdf!, likely)

        # Noise-floored reduction ratio (Fletcher): stable when both reductions ~ eps*cost
        act_red = getbestcost(data) - cost_
        denom = pred_red + noise
        rho = (isfinite(act_red) && isfinite(denom) && denom > 0) ? (act_red + noise) / denom : -Inf

        if act_red >= 0 && rho > 1e-4
            if rho < 0.25
                trustradius = 0.25 * step_norm
            elseif rho > 0.75 && step_norm >= 0.9 * Δ
                trustradius = min(2.0 * Δ, dd.maxtrustradius)
            end
            return out(trustradius, cauchy, newton, tl, !(fullnewton && !shifted)), data, ls, cost_
        end

        # Rejected
        tl = discardtrial!!(tl)
        trustradius = 0.25 * step_norm
        if !(step_sz >= options.dstep) || !(trustradius >= floatmin(Float64)) || inner_iters > 100
            return out(trustradius, cauchy, newton, tl, false), data, ls, cost_
        end
    end
end

printoutcallback(cost, x_trial, data, iteratedata::DoglegData) = printoutcallback(cost, data, iteratedata.trustradius)

# Levenberg-Marquardt optimization
abstract type LevMarData end

struct LevenbergData{TL <: TrialLinearization} <: LevMarData
    lambda::Float64
    tl::TL
    restricted::WordFlag  # the damping term exceeded the curvature term along the accepted step
    LevenbergData(lambda, tl::TL, restricted) where {TL} = new{TL}(lambda, tl, restricted)
end
iteratorname(::StaticSymbol{:levenbergmarquardt}) = "Levenberg-Marquardt"
construct(::StaticSymbol{:levenbergmarquardt}, ls, callbackchangesstate::StaticBool) = LevenbergData(0.0, TrialLinearization(ls, callbackchangesstate), false)
reset!!(lmd::LevenbergData) = LevenbergData(0.0, reset!!(lmd.tl), false)

# The smallest damping applied, from the linear system's `dampingfloor`, relative to the
# diagonal. Levenberg's λ multiplies I, so the floor is scaled by the largest diagonal entry
# (falling back to the damping floor when that is not finite or is zero); Marquardt's λ multiplies the scaled
# diagonal already. Both are capped at the damping floor `eps(T)^(3/4)`, T the system's element type (1.8e-12 for
# Float64, where it was the constant 1e-12; 6.4e-6 for Float32; a starting value, rules.md 26): a higher floor (eps
# times a large diagonal) holds back the weak directions of an ill-conditioned problem even where Cholesky still
# resolves a smaller damping, and failed solves are caught by the retry loop.
@inline dampingcap(ls) = Float64(eps(systemeltype(ls)))^(3 / 4)
@inline function lambdafloor(::LevenbergData, ls)
    md = maxdiagonal(ls)
    cap = dampingcap(ls)
    return (isfinite(md) && md > 0) ? min(dampingfloor(ls) * md, cap) : cap
end

@inline function updatescaling!!(lmd::LevenbergData, ls)
    lmd.lambda == 0 || return lmd
    md = maxdiagonal(ls)
    return LevenbergData(isfinite(md) ? max(md * 1e-6, lambdafloor(lmd, ls)) : 1e-6, lmd.tl, lmd.restricted)
end

# The damped solve, at the damping λ
@inline dampedsolve!!(lmd::LevenbergData, λ, data, ls, options) = solvestep!!(data, ls, options, λ)
# The data with the damping, the trial linearization and the restricted flag of an iteration
@inline withlm(lmd::LevenbergData, λ, tl, restricted) = LevenbergData(λ, tl, restricted)

struct MarquardtData{T, TL <: TrialLinearization} <: LevMarData
    lambda::Float64
    scaling::T
    diag::T               # the undamped diagonal, returned by `getdiagonal!!` in `updatescaling!!`
    tl::TL
    restricted::WordFlag
    MarquardtData(lambda, scaling::T, diag::T, tl::TL, restricted) where {T, TL} = new{T, TL}(lambda, scaling, diag, tl, restricted)
end
iteratorname(::StaticSymbol{:levenbergmarquardt_dtd}) = "Levenberg-Marquardt (D'D scaling)"
construct(::StaticSymbol{:levenbergmarquardt_dtd}, ls, callbackchangesstate::StaticBool) =
    MarquardtData(0.0, zerovector!!(similarstep(ls)), similarstep(ls), TrialLinearization(ls, callbackchangesstate), false)
reset!!(lmd::MarquardtData) = MarquardtData(0.0, zerovector!!(lmd.scaling), lmd.diag, reset!!(lmd.tl), false)
@inline zerovector!!(v) = map!!(zerostep, v, v)

# Marquardt scaling from the undamped diagonal of A (the squared column norms of J for a Jacobian system), which
# the system writes (`getdiag!`): a running maximum of its absolute values, a non-finite entry counting as 1,
# then a floor of 1e-8 times the largest scale (and at least 1e-12). The scale is in the units of diag(A), as
# a solve's damping expects. The relative floor is about the precision of the matrix: 1e-8 for Float64, and
# eps(Float32)^(1/2) ≈ 3.5e-4 for Float32 (the rule of single-precision.md; a starting value).
@inline function updatescaling!!(lmd::MarquardtData, ls)
    lambda = lmd.lambda == 0 ? 1e-6 : lmd.lambda
    diag = getdiagonal!!(lmd.diag, ls)
    scaling = map!!(runningmax, lmd.scaling, lmd.scaling, diag)
    m = foldl(max, scaling; init = zero(eltype(scaling)))
    fl = max(m * scalingfloor(systemeltype(ls)), 1e-12)
    scaling = map!!(s -> max(s, fl), scaling, scaling)
    return MarquardtData(lambda, scaling, diag, lmd.tl, lmd.restricted)
end
# The scale's running maximum of the absolute diagonal, a non-finite entry counting as 1
@inline runningmax(s, d) = (val = abs(d); max(s, isfinite(val) ? val : 1.0))
scalingfloor(::Type{Float64}) = 1e-8
scalingfloor(::Type{T}) where T = Float64(eps(T))^(1 / 2)

@inline lambdafloor(::MarquardtData, ls) = min(dampingfloor(ls), dampingcap(ls))

@inline dampedsolve!!(lmd::MarquardtData, λ, data, ls, options) = solvestep!!(data, ls, options, λ, lmd.scaling)
@inline withlm(lmd::MarquardtData, λ, tl, restricted) = MarquardtData(λ, lmd.scaling, lmd.diag, tl, restricted)

@inline dampingnorm(::LevenbergData, x) = sqnorm(x)
@inline function dampingnorm(lmd::MarquardtData, x)
    total = 0.0
    scaling = lmd.scaling
    @inbounds @fastmath @simd for i in eachindex(x)
        total += scaling[i] * x[i] * x[i]
    end
    return total
end

restrictedstep(lmd::LevMarData) = isset(lmd.restricted)
triallinearization(lmd::LevMarData) = lmd.tl
solvesundamped(::LevMarData) = False()   # every solve is damped

# Whether the damping term exceeds the curvature term along an accepted step s, λ·sᵀDs > sᵀHs.
# sᵀHs = 2·(predicted − gᵀs), from the undamped predicted change already computed, so this costs
# one dot product. A non-positive sᵀHs with λ > 0 is restricted.
@inline lm_restricted(λ, lmd, data, step, predicted) = λ * dampingnorm(lmd, step) > 2 * (predicted - fast_dot(getgradient(data), step))

# Multiplier for the damping after an accepted step, from the actual and the predicted change
# in cost (Nielsen's update). The predicted change is not negative when the Hessian is
# indefinite, in which case the step is treated as low quality. The factor is clamped so a
# tiny or wrong-signed prediction can't make the damping explode.
@inline function lambda_update_factor(actual::Float64, predicted::Float64)
    predicted < 0 || return 2.0
    q = actual / predicted
    q >= 0.983 && return 0.1
    return clamp(1.0 - (2.0 * q - 1.0)^3, 0.1, 2.0)
end

# The reduction in cost the damped model predicts for its own step s, (λ·sᵀDs − gᵀs)/2
@inline lm_predicted(lmd, λ, gradient, step) = 0.5 * (λ * dampingnorm(lmd, step) - fast_dot(gradient, step))

# Whether a trial that raised the cost changes nothing by the loop's own tests: the rise and the reduction the model
# predicted are both below the cost-change tolerances (`reldcost`, `absdcost`), so the loop stops on this rise, keeping
# the best point. The iterator returns such a trial, instead of raising the damping again, once a retry has cost
# exactly what the trial before it did: the damping is not yet moving the trial point, and the sign of the change is
# rounding. At a converged minimum that happened in about three runs in ten, and the retries then spent a solve and a
# cost each, up to 11, until the step fell below `dstep`, where the loop stopped on the rise all the same. One retry is
# kept because on an ill-conditioned system the first, least damped solve can be inaccurate, with a small rise and a
# small prediction, and the next, more damped one makes real progress; its cost differs. No threshold of its own.
@inline function lm_nochange(lmd, λ, gradient, step, cost, best, options)
    tol = max(options.reldcost * abs(best), options.absdcost)
    return cost - best < tol && lm_predicted(lmd, λ, gradient, step) < tol
end

@inline function iterate!!(levmardata::LevMarData, data, ls, f::F, fdf!::FDF, options::OptimizationOptions) where {F, FDF}
    @assert levmardata.lambda >= 0.0
    gradient = getgradient(data)
    levmardata = updatescaling!!(levmardata, ls)
    λ = levmardata.lambda
    mu = 2.0
    tl = discardtrial!!(levmardata.tl)
    rejectedcost = NaN   # the cost of the trial last rejected
    firsttrial = true
    inner_iters = 0
    while true
        inner_iters += 1
        ok = false
        while true
            data, ok = dampedsolve!!(levmardata, λ, data, ls, options)
            ok && break
            tl = discardtrial!!(tl)
            λ *= mu
            mu *= 2.0
            # Damping cannot repair a non-finite matrix: give up at once
            if λ > 1e16 || !systemisfinite(ls)
                break
            end
        end
        if !ok
            return withlm(levmardata, λ, tl, false), data, ls, LINSOLVER_FAILED
        end
        step = getstep(data)
        step_sz = maximum(abs, step)::Float64   # finite: the solve succeeded
        data = settrial!!(data)
        # On the first trial, linearize at the trial point too if the step is likely to be accepted
        likely = firsttrial && lm_predicted(levmardata, λ, gradient, step) >= abs(getbestcost(data)) * options.reldcost
        tl, data, cost_ = trialcost!!(tl, data, f, fdf!, likely)
        firsttrial = false
        if cost_ <= getbestcost(data) || (cost_ === rejectedcost && lm_nochange(levmardata, λ, gradient, step, cost_, getbestcost(data), options)) ||
                !(step_sz >= options.dstep) || inner_iters > 100 || λ > 1e16
            restricted = false
            if cost_ <= getbestcost(data)
                predicted = predictedchange(data, ls, step)
                restricted = lm_restricted(λ, levmardata, data, step, predicted)
                λ = max(λ * lambda_update_factor(cost_ - getbestcost(data), predicted), lambdafloor(levmardata, ls))
            end
            return withlm(levmardata, λ, tl, restricted), data, ls, cost_
        end
        rejectedcost = cost_
        tl = discardtrial!!(tl)
        λ *= mu
        mu *= 2.0
    end
end

# The linearization at the point the loop moved to, through the trial linearization
@inline function linearize!!(itdata::Union{LevMarData, DoglegData}, data, ls, fdf!::FDF) where FDF
    tl, data, ls, cost = linearize!!(itdata.tl, data, ls, fdf!)
    return withtl(itdata, tl), data, ls, cost
end
@inline withtl(lmd::LevenbergData, tl) = LevenbergData(lmd.lambda, tl, lmd.restricted)
@inline withtl(lmd::MarquardtData, tl) = MarquardtData(lmd.lambda, lmd.scaling, lmd.diag, tl, lmd.restricted)
@inline withtl(dd::DoglegData, tl) = DoglegData(dd.trustradius, dd.maxtrustradius, dd.cauchy, dd.newton, tl, dd.restricted)

printoutcallback(cost, x_trial, data, iteratedata::LevMarData) = printoutcallback(cost, data, 1.0 / iteratedata.lambda)
