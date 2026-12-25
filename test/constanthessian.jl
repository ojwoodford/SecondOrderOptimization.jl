using SecondOrderOptimization, LinearAlgebra, SparseArrays, Static, StaticArrays, Test
using DampedLinearSolve: DampedLinearSolve, getA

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
@inline ch_addhessian!(H, p) = (H .+= ch_hessian(p); nothing)
ch_f(p) = x -> (p.calls[1] += 1; ch_cost(p, x))
# In place, and by value: the calls with `nothing` for the Hessian are the gradient alone
struct CHInPlace{P}
    p::P
end
@inline (o::CHInPlace)(g, H, x) = (o.p.calls[2] += 1; @assert all(iszero, H); g .+= ch_gradient(o.p, x); ch_addhessian!(H, o.p); ch_cost(o.p, x))
@inline (o::CHInPlace)(g, ::Nothing, x) = (o.p.calls[3] += 1; @assert all(iszero, g); g .+= ch_gradient(o.p, x); ch_cost(o.p, x))
struct CHByValue{P}
    p::P
end
@inline (o::CHByValue)(x) = (o.p.calls[2] += 1; (ch_cost(o.p, x), ch_gradient(o.p, x), ch_hessian(o.p)))
@inline (o::CHByValue)(x, ::Nothing) = (o.p.calls[3] += 1; (ch_cost(o.p, x), ch_gradient(o.p, x)))
ch_linearization(form, p) = form === :value ? ValueLinearization(CHByValue(p)) : CHInPlace(p)
ch_objective(form, p, constant; H = nothing) = HessianObjective(ch_f(p), ch_linearization(form, p); H, constanthessian = static(constant))

# The trace of a run: every cost, trial point, gradient and step the callback sees, and the result
function ch_run(x0, obj, opts; kw...)
    trace = Any[]
    cb = (cost, xt, data, itdata) -> (push!(trace, (cost, copy(xt), copy(data.gradient), copy(data.step))); (cost, 0))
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
        fresh(constant) = ch_run(CH_X0, ch_objective(form, CHProblem(p.J, [0, 0, 0]), constant), opts_)
        same = isequal(reused, fresh(true))
        @test same
        # Undeclared to rounding only: a solve with the kept factor may be compiled to round differently
        _, x, r = fresh(false)
        @test reused[2] ≈ x && reused[3][3:end] == r[3:end]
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
    # Another package's prototype is refused before anything is evaluated
    obj = HessianObjective(f, fdf!; H = Ref(0), constanthessian = static(true))
    @test_throws ArgumentError optimize(zeros(3), obj)
    @test_throws ArgumentError OptimizationWorkspace(zeros(3), obj)
    @test p.calls == [0, 0, 0]
end

# Dense and sparse systems: a larger problem of the same kind, J banded with a full last column, `scale` its size, and a
# varying Hessian for the tests that need one. H's stored entries are JᵀJ's, both triangles.
struct CHLarge
    J::Matrix{Float64}
    solution::Vector{Float64}
    calls::Vector{Int}
end
function CHLarge(n = 12, scale = 1.0)
    J = [abs(i - 2j) <= 2 || j == n ? scale * (cos(1.1i * j) + 3 * (i == 2j)) : 0.0 for i in 1:2n, j in 1:n]
    return CHLarge(J, [sin(2.0j) for j in 1:n], [0, 0, 0])
end
CHLarge(p::CHLarge) = CHLarge(p.J, p.solution, [0, 0, 0])
@noinline ch_residual(p::CHLarge, x) = ch_model(p.J, x) .- ch_model(p.J, p.solution)
@noinline function ch_addhessian!(H, p::CHLarge)
    A = p.J' * p.J
    if H isa SparseMatrixCSC
        for j in axes(H, 2), k in nzrange(H, j)
            nonzeros(H)[k] += A[rowvals(H)[k], j]
        end
    else
        H .+= A
    end
end
ch_x0(p::CHLarge) = p.solution .+ [3.0 * cos(5.0j) for j in eachindex(p.solution)]
ch_prototype(p, storage, T) = storage === :dense ? (T === Float64 ? nothing : zeros(T, length(p.solution), length(p.solution))) :
    SparseMatrixCSC{T, Int}(sparse(p.J' * p.J .!= 0))
ch_large(p, storage, constant, T = Float64) = ch_objective(:inplace, p, constant; H = ch_prototype(p, storage, T))

@testset "constant Hessian: declared as undeclared, $storage, :$it, :$ls, callbackchangesstate = $ccs, $T" for storage in (:dense, :sparse), it in CH_ITERATORS,
        (ls, ccs, T) in ((:auto, false, Float64), (:cholesky, true, Float64), (:ldl, false, Float64), (:qr, false, Float64), (:auto, false, Float32))
    opts = OptimizationOptions(iterator = it, linsolver = ls, callbackchangesstate = ccs)
    p, q = CHLarge(), CHLarge()
    undeclared = ch_run(ch_x0(p), ch_large(p, storage, false, T), opts)
    declared = ch_run(ch_x0(q), ch_large(q, storage, true, T), opts)
    same = isequal(declared, undeclared)
    @test same
    converged = undeclared[3][3] > 3 && isconverged_ch(undeclared)
    @test converged
    @test p.calls[3] == 0 && q.calls == [p.calls[1], 1, p.calls[2] - 1]
end

# One workspace, runs with different Hessians, stopped after odd and even numbers of accepted steps: a run that used
# anything kept from the one before it (the factor, the conditioning scale, the spare system's Hessian) would differ
@testset "constant Hessian: a reused workspace, $storage, :$it, :$ls" for storage in (:dense, :sparse), it in CH_ITERATORS, ls in (:auto, :ldl)
    opts = OptimizationOptions(iterator = it, linsolver = ls)
    p1, p2 = CHLarge(), CHLarge(12, 300.0)
    o1, o2 = ch_large(p1, storage, true), ch_large(p2, storage, true)
    ws = OptimizationWorkspace(ch_x0(p1), o1, opts)
    for (o, p, n) in ((o1, p1, 1), (o2, p2, 1000), (o1, p1, 3), (o2, p2, 1000), (o1, p1, 2), (o2, p2, 1), (o1, p1, 1000))
        opts_ = OptimizationOptions(iterator = it, linsolver = ls, maxiters = n)
        before = p.calls[2]
        reused = ch_run(ch_x0(p), o, opts_; workspace = ws)
        @test p.calls[2] == before + 1
        same = isequal(reused, ch_run(ch_x0(p), ch_large(CHLarge(p), storage, false), opts_))
        @test same
    end
end

# The problem by functions that allocate nothing
struct CHQuiet{P, H}
    p::P
    A::H
    r::Vector{Float64}
    z::Vector{Float64}
end
function (o::CHQuiet)(x)
    mul!(o.z, o.p.J, x)
    mul!(o.r, o.p.J, o.p.solution)
    c = 0.0
    @inbounds for i in eachindex(o.r)
        o.r[i] = (o.z[i] + 0.15 * sin(o.z[i])) - (o.r[i] + 0.15 * sin(o.r[i]))
        c += 0.5 * o.r[i]^2
    end
    return c
end
(o::CHQuiet)(g, ::Nothing, x) = (c = o(x); mul!(g, o.p.J', o.r, 1.0, 1.0); c)
(o::CHQuiet)(g, H, x) = (H isa SparseMatrixCSC ? copyto!(nonzeros(H), nonzeros(o.A)) : copyto!(H, o.A); o(g, nothing, x))
function ch_quiet(p, storage, constant)
    H = ch_prototype(p, storage, Float64)
    A = p.J' * p.J
    o = CHQuiet(p, storage === :sparse ? sparse(A) : A, zeros(size(p.J, 1)), zeros(size(p.J, 1)))
    return HessianObjective(o, o; H, constanthessian = static(constant))
end

# A run allocates no more for being declared, and with a dense system nothing per iteration
ch_allocs(x, x0, obj, opts, ws) = (copyto!(x, x0); @allocated optimize!(x, obj, opts; workspace = ws))
@testset "constant Hessian: allocations, $storage, :$it" for storage in (:dense, :sparse), it in CH_ITERATORS
    storage === :sparse && VERSION < v"1.12-" && continue # CHOLMOD's solve allocates its result there
    allocs = map((false, true)) do constant
        p = CHLarge(); x0 = ch_x0(p); x = copy(x0)
        obj = ch_quiet(p, storage, constant)
        ws = OptimizationWorkspace(x, obj, OptimizationOptions(iterator = it))
        map((2, 5)) do n
            opts = OptimizationOptions(iterator = it, maxiters = n)
            ch_allocs(x, x0, obj, opts, ws); ch_allocs(x, x0, obj, opts, ws)
        end
    end
    @test all(allocs[2] .<= allocs[1])
    storage === :dense && @test allocs[2][1] == allocs[2][2] # CHOLMOD's calls allocate a little at each factorization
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
ch_isvalid(valid::Bool) = valid
ch_isvalid(valid) = DampedLinearSolve.isset(valid)
struct CHCounting{I}
    it::I
end
SecondOrderOptimization.reset!!(c::CHCounting) = CHCounting(SecondOrderOptimization.reset!!(c.it))
SecondOrderOptimization.restrictedstep(c::CHCounting) = SecondOrderOptimization.restrictedstep(c.it)
SecondOrderOptimization.triallinearization(c::CHCounting) = SecondOrderOptimization.triallinearization(c.it)
function SecondOrderOptimization.iterate!!(c::CHCounting, data, ls, f, fdf!, options)
    CH_UNFACTORED[] += !ch_isvalid(ls.factor.valid)
    it, data, ls, cost = SecondOrderOptimization.iterate!!(c.it, data, ls, f, fdf!, options)
    return CHCounting(it), data, ls, cost
end
function SecondOrderOptimization.linearize!!(c::CHCounting, data, ls, fdf!)
    it, data, ls, cost = SecondOrderOptimization.linearize!!(c.it, data, ls, fdf!)
    return CHCounting(it), data, ls, cost
end
@testset "constant Hessian: one factorization per run, :$it, callbackchangesstate = $ccs" for it in (:ch_newton, :ch_dogleg), ccs in (false, true)
    opts = OptimizationOptions(iterator = it, callbackchangesstate = ccs)
    ws = OptimizationWorkspace()
    for p in (CHProblem(), CHProblem(1.7), CHProblem())
        CH_UNFACTORED[] = 0
        _, r = optimize(CH_X0, ch_objective(:value, p, true), opts; workspace = ws)
        @test r.niterations > 3 && CH_UNFACTORED[] == 0   # a static system's is computed before the first iteration
    end
end
@testset "constant Hessian: one factorization per run, $storage, :$it, :$ls" for storage in (:dense, :sparse), it in (:ch_newton, :ch_dogleg), ls in (:auto, :ldl)
    opts = OptimizationOptions(iterator = it, linsolver = ls)
    ws = OptimizationWorkspace()
    for p in (CHLarge(), CHLarge(12, 300.0), CHLarge())
        CH_UNFACTORED[] = 0
        r = optimize!(ch_x0(p), ch_large(p, storage, true), opts; workspace = ws)
        @test r.niterations > 3 && CH_UNFACTORED[] == 1
    end
end

# What the state and the iterator's data hold: vectors alone, no matrix; the spare is a gradient; and nothing is allocated
@testset "constant Hessian: no matrix in the loop's state, :$it" for it in (CH_ITERATORS..., :ch_newton, :ch_dogleg)
    SOO = SecondOrderOptimization
    p = CHProblem()
    opts = OptimizationOptions(iterator = it)
    ws = OptimizationWorkspace(CH_X0, ch_objective(:value, p, true), opts)
    data, itdata = ws.data.data, ws.data.itdata
    @test data.gradient isa SVector{3, Float64} && data.step isa SVector{3, Float64} && data.scratch === nothing
    @test SOO.trialsystem(itdata) === nothing
    tl = SOO.triallinearization(itdata)
    @test isnothing(tl) || tl.gradient isa SVector{3, Float64}
    ch_noallocs(CH_X0, ch_objective(:value, p, true), opts, ws)
    @test ch_noallocs(CH_X0, ch_objective(:value, p, true), opts, ws) == 0
end
@testset "constant Hessian: solvesundamped" begin
    II = SecondOrderOptimization.IteratorInterface
    ls = DampedLinearSolve.makehessiansystem(static(3), static(:auto))
    for (it, undamped) in ((:newton, True()), (:dogleg, True()), (:levenbergmarquardt, False()), (:levenbergmarquardt_dtd, False()), (:ch_newton, True()))
        @test II.solvesundamped(II.construct(static(it), ls, False())) === undamped
    end
end
