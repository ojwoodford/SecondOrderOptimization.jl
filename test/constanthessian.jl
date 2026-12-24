using SecondOrderOptimization, LinearAlgebra, SparseArrays, Static, StaticArrays, Test
using DampedLinearSolve: DampedLinearSolve, getA, getb, getx

# A Hessian declared constant (`HessianObjective`'s `constanthessian`). The problem is a residual with a fixed
# Jacobian J that is only close to its derivative, as in an inverse-compositional alignment: g = Jᵀr(x) and H = JᵀJ, so
# that the Hessian is constant and yet a run takes several iterations. The residual is zero at the solution, where the
# two gradients agree. The products are not inlined: they hold `muladd`s, which the compiler may round differently in
# the two linearizations (with the Hessian and without it) if it compiles them into their callers.
const CH_J = SMatrix{6, 3}([1.0 0.2 -0.3; 0.1 1.5 0.4; -0.6 0.3 2.0; 0.7 -0.2 0.1; 0.3 0.9 -0.8; -0.4 0.5 0.6])
const CH_SOLUTION = SVector(0.7, -0.4, 1.1)
ch_model(J, x) = (z = J * x; z .+ 0.15 .* sin.(z))
struct CHProblem{S}
    J::S                      # the Jacobian, scaled by a run's own factor (a workspace meets a new H)
    calls::Vector{Int}        # the numbers of calls of f, of the full linearization and of the gradient alone
end
CHProblem(scale = 1.0) = CHProblem(scale * CH_J, [0, 0, 0])
@noinline ch_residual(p, x) = ch_model(p.J, SVector{3}(x)) .- ch_model(p.J, CH_SOLUTION)
@noinline ch_cost(p, x) = (r = ch_residual(p, x); 0.5 * dot(r, r))
@noinline ch_gradient(p, x) = p.J' * ch_residual(p, x)
@noinline ch_hessian(p) = p.J' * p.J
ch_f(p) = x -> (p.calls[1] += 1; ch_cost(p, x))
# In place, and by value: the calls with `nothing` for the Hessian are the gradient alone
struct CHInPlace{P}
    p::P
end
@inline (o::CHInPlace)(g, H, x) = (o.p.calls[2] += 1; g .+= ch_gradient(o.p, x); H .+= ch_hessian(o.p); ch_cost(o.p, x))
@inline (o::CHInPlace)(g, ::Nothing, x) = (o.p.calls[3] += 1; @assert all(iszero, g); g .+= ch_gradient(o.p, x); ch_cost(o.p, x))
struct CHByValue{P}
    p::P
end
@inline (o::CHByValue)(x) = (o.p.calls[2] += 1; (ch_cost(o.p, x), ch_gradient(o.p, x), ch_hessian(o.p)))
@inline (o::CHByValue)(x, ::Nothing) = (o.p.calls[3] += 1; (ch_cost(o.p, x), ch_gradient(o.p, x)))
ch_linearization(form, p) = form === :value ? ValueLinearization(CHByValue(p)) : CHInPlace(p)
ch_objective(form, p, constant; H = nothing) = HessianObjective(ch_f(p), ch_linearization(form, p); H, constanthessian = static(constant))

# The trace of a run: every cost, trial point, gradient and Hessian the callback sees, and the result
function ch_run(x0, obj, opts; kw...)
    trace = Any[]
    cb = (cost, xt, data, itdata) -> (push!(trace, (cost, copy(xt), copy(getb(data.linsystem)), copy(getA(data.linsystem)), copy(getx(data.linsystem)))); (cost, 0))
    x, r = optimize(x0, obj, opts; callback = cb, kw...)
    return trace, x, (r.startcost, r.bestcost, r.niterations, r.costcomputations, r.gradientcomputations, r.linearsolves, r.termination)
end
const CH_ITERATORS = (:newton, :dogleg, :levenbergmarquardt, :levenbergmarquardt_dtd)
isconverged_ch((_, _, r)) = SecondOrderOptimization.isconverged_bits(r[end])
const CH_X0 = SVector(4.0, -3.0, 5.0)
ch_noallocs(x0, obj, opts, ws) = @allocated optimize(x0, obj, opts; workspace = ws)

@testset "constant Hessian: declared as undeclared, $form, :$it, :$ls, callbackchangesstate = $ccs, $T" for it in CH_ITERATORS,
        (form, ls, ccs, T) in ((:value, :auto, false, Float64), (:value, :cholesky, false, Float64), (:value, :ldl, false, Float64),
                               (:value, :qr, false, Float64), (:value, :auto, true, Float64), (:value, :auto, false, Float32),
                               (:inplace, :auto, false, Float64), (:inplace, :ldl, true, Float64), (:inplace, :qr, false, Float32))
    opts = OptimizationOptions(iterator = it, linsolver = ls, callbackchangesstate = ccs)
    H = T === Float64 ? nothing : zeros(MMatrix{3, 3, T})
    p, q = CHProblem(), CHProblem()
    undeclared = ch_run(CH_X0, ch_objective(form, p, false; H), opts)
    declared = ch_run(CH_X0, ch_objective(form, q, true; H), opts)
    same = isequal(declared, undeclared)
    @test same
    converged = undeclared[3][3] > 3 && isconverged_ch(undeclared)
    @test converged
    # One Hessian, and as many linearizations as without the declaration
    @test p.calls[3] == 0 && q.calls == [p.calls[1], 1, p.calls[2] - 1]
end

@testset "constant Hessian: a reused workspace, $form, :$it" for form in (:value, :inplace), it in CH_ITERATORS
    opts = OptimizationOptions(iterator = it)
    p1, p2 = CHProblem(), CHProblem(1.7)
    o1, o2 = ch_objective(form, p1, true), ch_objective(form, p2, true)
    ws = OptimizationWorkspace(CH_X0, o1, opts)
    # Each run forms its own Hessian, whatever the one before it left; stopped after an odd and an even number of steps
    for (o, p, n) in ((o1, p1, 3), (o2, p2, 1000), (o1, p1, 2), (o2, p2, 1000), (o1, p1, 1000))
        opts_ = OptimizationOptions(iterator = it, maxiters = n)
        before = p.calls[2]
        reused = ch_run(CH_X0, o, opts_; workspace = ws)
        @test p.calls[2] == before + 1
        same = isequal(reused, ch_run(CH_X0, ch_objective(form, CHProblem(p.J, [0, 0, 0]), false), opts_))
        @test same
    end
    ch_noallocs(CH_X0, o1, opts, ws)
    @test ch_noallocs(CH_X0, o1, opts, ws) == 0
end

@testset "constant Hessian: the workspace key" begin
    opts = OptimizationOptions()
    p = CHProblem()
    for (a, b) in ((true, false), (false, true))
        ws = OptimizationWorkspace()
        optimize(CH_X0, ch_objective(:value, p, a), opts; workspace = ws)
        cached = ws.data
        optimize(CH_X0, ch_objective(:value, p, a), opts; workspace = ws)
        @test ws.data === cached
        @test isequal(ch_run(CH_X0, ch_objective(:value, p, b), opts; workspace = ws), ch_run(CH_X0, ch_objective(:value, p, b), opts))
        @test ws.data !== cached
    end
end

# A callback that moves the trial point: the property holds at every point, so nothing is special
@testset "constant Hessian: a callback that changes the point, :$it" for it in CH_ITERATORS
    opts = OptimizationOptions(iterator = it, callbackchangesstate = true, maxiters = 20)
    x0 = MVector(CH_X0)
    function moved(constant)
        p = CHProblem()
        cb = (cost, xt, data, itdata) -> (data.iternum == 2 && (xt[1] += 0.01; cost = ch_cost(p, xt)); (cost, 0))
        x, r = optimize(copy(x0), ch_objective(:inplace, p, constant), opts; callback = cb)
        return x, r.bestcost, r.niterations, r.termination
    end
    @test isequal(moved(true), moved(false))
end

@testset "constant Hessian: the objective" begin
    p = CHProblem()
    f, fdf! = ch_f(p), CHInPlace(p)
    @test HessianObjective(f, fdf!).constanthessian === False() && HessianObjective(f, fdf!, nothing) === HessianObjective(f, fdf!)
    @test HessianObjective(f, fdf!; constanthessian = true) === HessianObjective(f, fdf!; constanthessian = static(true))
    # An undeclared objective is as it was: the same size, and the user's function is what the loop calls
    @test sizeof(HessianObjective(f, fdf!)) == sizeof((f, fdf!))
    @test SecondOrderOptimization.linearizer(HessianObjective(f, fdf!)) === fdf!
    # A system that is not static is refused before anything is evaluated
    for (x0, H) in ((zeros(3), nothing), (zeros(3), zeros(3, 3)), (CH_X0, zeros(3, 3)), (zeros(3), sparse(1.0I, 3, 3)), (zeros(SVector{40}), nothing))
        obj = HessianObjective(f, fdf!; H, constanthessian = static(true))
        @test_throws ArgumentError optimize(x0, obj)
        @test_throws ArgumentError OptimizationWorkspace(x0, obj)
    end
    @test p.calls == [0, 0, 0]
end

# The kept factor: an iterator that is another, counting the iterations that start without a factor of their Hessian.
# (An undamped solve factorizes only then, as DampedLinearSolve's tests show.)
const CH_UNFACTORED = Ref(0)
for (name, it) in ((:ch_newton, :newton), (:ch_dogleg, :dogleg))
    @eval begin
        SecondOrderOptimization.iteratorname(::StaticSymbol{$(QuoteNode(name))}) = $(string(name))
        SecondOrderOptimization.construct(::StaticSymbol{$(QuoteNode(name))}, ls, ccs::StaticBool) =
            CHCounting(SecondOrderOptimization.construct(static($(QuoteNode(it))), ls, ccs))
    end
end
struct CHCounting{I}
    it::I
end
SecondOrderOptimization.reset!!(c::CHCounting) = CHCounting(SecondOrderOptimization.reset!!(c.it))
SecondOrderOptimization.restrictedstep(c::CHCounting) = SecondOrderOptimization.restrictedstep(c.it)
SecondOrderOptimization.triallinearization(c::CHCounting) = SecondOrderOptimization.triallinearization(c.it)
function SecondOrderOptimization.iterate!!(c::CHCounting, data, f, fdf!, options)
    CH_UNFACTORED[] += !DampedLinearSolve.isset(data.linsystem.factor.valid)
    it, data, cost = SecondOrderOptimization.iterate!!(c.it, data, f, fdf!, options)
    return CHCounting(it), data, cost
end
function SecondOrderOptimization.linearize!!(c::CHCounting, data, fdf!)
    it, data, cost = SecondOrderOptimization.linearize!!(c.it, data, fdf!)
    return CHCounting(it), data, cost
end
@testset "constant Hessian: one factorization per run, :$it, callbackchangesstate = $ccs" for it in (:ch_newton, :ch_dogleg), ccs in (false, true)
    opts = OptimizationOptions(iterator = it, callbackchangesstate = ccs)
    ws = OptimizationWorkspace()
    for p in (CHProblem(), CHProblem(1.7), CHProblem())
        CH_UNFACTORED[] = 0
        _, r = optimize(CH_X0, ch_objective(:value, p, true), opts; workspace = ws)
        @test r.niterations > 3 && CH_UNFACTORED[] == 1
    end
end
