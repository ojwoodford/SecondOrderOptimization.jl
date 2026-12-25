using SecondOrderOptimization, SparseArrays, LinearAlgebra, Static, StaticArrays, Test
using DampedLinearSolve: getA
const SOO = SecondOrderOptimization
const II = SecondOrderOptimization.IteratorInterface

# The shared trial linearization (src/triallinearization.jl), directly: with and without spares, ready and not
# ready, and the swap that `linearize!!(tl, data, ls, fdf!)` makes. A value: each function returns the new one.

tl_f(x) = 0.5 * ((x[1] - 1)^2 + 4 * (x[2] - x[1]^2)^2)
function tl_fdf!(g, H, x)
    g[1] = (x[1] - 1) - 8 * x[1] * (x[2] - x[1]^2)
    g[2] = 4 * (x[2] - x[1]^2)
    H .= [1 + 8 * (3 * x[1]^2 - x[2]) -8x[1]; -8x[1] 4.0]
    return tl_f(x)
end
# An iterator's data that holds a trial linearization, with the linearize!! an iterator that holds one defines
struct TLData{T}
    tl::T
end
II.triallinearization(d::TLData) = d.tl
function II.linearize!!(d::TLData, data, ls, fdf!)
    tl, data, ls, cost = II.linearize!!(d.tl, data, ls, fdf!)
    return TLData(tl), data, ls, cost
end

# A dense and a static system
tl_system(x0::Vector) = SOO.makehessiansystem(zeros(2, 2), :auto)
tl_system(x0::SVector) = SOO.makehessiansystem(static(2), :auto)
function tl_state(x0)
    ls = tl_system(x0)
    data = SOO.OptimizationInternal(ls, x0, SOO.Stats(), True(), tl_fdf!)
    data, ls, cost = SOO.linearizeat!!(data, ls, tl_fdf!, data.variables)
    return SOO.withfield(data, Val(:bestcost), cost), ls
end

@testset "TrialLinearization: without a spare (callbackchangesstate = true), $(typeof(x0))" for x0 in ([0.5, 0.5], SVector(0.5, 0.5))
    data, ls = tl_state(x0)
    tl = II.TrialLinearization(ls, True())
    @test tl.trial === nothing && tl.gradient === nothing && SOO.trialsystem(tl) === nothing && !SOO.isset(tl.ready)
    data = II.settrial!!(data, [0.1, 0.2])
    nc, ng = data.costs.count, data.gradients.count
    for likely in (false, true)
        tl, data, c = II.trialcost!!(tl, data, tl_f, tl_fdf!, likely)
        @test c === tl_f([0.6, 0.7])
        @test !SOO.isset(tl.ready)
    end
    @test data.costs.count == nc + 2 && data.gradients.count == ng
    # linearize!! linearizes at the current point, for the trial linearization and for data that holds one
    g0, A0 = copy(data.gradient), copy(getA(ls))
    d, data, ls1, c = II.linearize!!(TLData(tl), data, ls, tl_fdf!)
    @test c === tl_f([0.5, 0.5])
    @test ls1 === ls && getA(ls) == A0 && data.gradient == g0 && data.gradients.count == ng + 1
end

@testset "TrialLinearization: with spares (callbackchangesstate = false), $(typeof(x0)), constant Hessian = $constant" for x0 in ([0.5, 0.5], SVector(0.5, 0.5)), constant in (false, true)
    byvalue = x0 isa SVector
    data, ls = tl_state(x0)
    # With a constant Hessian the later linearizations set the gradient alone, and there is no spare system
    fdf! = constant ? SOO.GradientOnly((g, ::Nothing, x) -> tl_fdf!(g, zeros(2, 2), x)) : tl_fdf!
    tl = II.TrialLinearization(constant ? SOO.ConstantHessianSystem(ls) : ls, False())
    spare, spareg = tl.trial, tl.gradient
    @test SOO.trialsystem(tl) === spare && !SOO.isset(tl.ready)
    @test constant ? spare === nothing : typeof(spare) === typeof(ls) && (byvalue || spare !== ls)
    @test typeof(spareg) === typeof(data.gradient) && (byvalue || spareg !== data.gradient)
    data = II.settrial!!(data, [0.1, 0.2])
    nc, ng = data.costs.count, data.gradients.count
    # Not likely: f, and not ready
    tl, data, c = II.trialcost!!(tl, data, tl_f, fdf!, false)
    @test c === tl_f([0.6, 0.7])
    @test !SOO.isset(tl.ready) && data.costs.count == nc + 1 && data.gradients.count == ng
    # Likely: fdf! into the spares, which are then ready
    g0, A0 = copy(data.gradient), copy(getA(ls))
    tl, data, c = II.trialcost!!(tl, data, tl_f, fdf!, true)
    @test c === tl_f([0.6, 0.7])
    @test SOO.isset(tl.ready) && tl.cost === tl_f([0.6, 0.7])
    @test data.costs.count == nc + 1 && data.gradients.count == ng + 1
    @test data.gradient == g0 && getA(ls) == A0          # the current linearization is untouched
    gtrial = copy(tl.gradient)
    # discardtrial!! makes it not ready: linearize!! then linearizes at the current point
    tl = II.discardtrial!!(tl)
    @test !SOO.isset(tl.ready)
    d, data, ls1, c = II.linearize!!(TLData(tl), data, ls, fdf!)
    tl = d.tl
    @test c === tl_f([0.5, 0.5])
    @test ls1 === ls && data.gradient == g0 && data.gradients.count == ng + 2
    # Ready: linearize!! swaps the spares in, returns the stored cost, and evaluates nothing
    tl, data, _ = II.trialcost!!(tl, data, tl_f, fdf!, true)
    ng = data.gradients.count
    newsystem, oldgradient = tl.trial, data.gradient
    d, data, ls1, c = II.linearize!!(TLData(tl), data, ls, fdf!)
    tl = d.tl
    @test c === tl_f([0.6, 0.7])
    @test data.gradients.count == ng && !SOO.isset(tl.ready)
    # (the storage of a mutable system is exchanged; a value system's spare is only ever written, so the old value is dropped)
    @test constant ? (ls1 === ls && tl.trial === nothing) : (ls1 === newsystem && tl.trial === (byvalue ? newsystem : ls) && (byvalue || ls1 !== ls))
    @test data.gradient == gtrial && tl.gradient === oldgradient
    # reset!! clears the flag and the stored cost
    tl, data, _ = II.trialcost!!(tl, data, tl_f, fdf!, true)
    tl = II.reset!!(tl)
    @test !SOO.isset(tl.ready) && isnan(tl.cost)
end

@testset "triallinearization: the default is nothing, and the default linearize!! then linearizes" begin
    data, ls = tl_state([0.5, 0.5])
    @test II.triallinearization(:anything) === nothing
    @test SOO.trialsystem(:anything) === nothing
    ng = data.gradients.count
    it, data, _, c = II.linearize!!(:anything, data, ls, tl_fdf!)
    @test it === :anything && c === tl_f([0.5, 0.5])
    @test data.gradients.count == ng + 1
end
