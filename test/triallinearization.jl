using SecondOrderOptimization, SparseArrays, LinearAlgebra, Static, StaticArrays, Test
using DampedLinearSolve: getA, getb, getx, copy_structure
const SOO = SecondOrderOptimization
const II = SecondOrderOptimization.IteratorInterface

# The shared trial linearization (src/triallinearization.jl), directly: with and without a spare system, ready and
# not ready, and the swap that `linearize!!(tl, data, fdf!)` makes. A value: each function returns the new one.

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
function II.linearize!!(d::TLData, data, fdf!)
    tl, data, cost = II.linearize!!(d.tl, data, fdf!)
    return TLData(tl), data, cost
end

# A dense and a static system
tl_system(x0::Vector) = SOO.makehessiansystem(zeros(2, 2), :auto)
tl_system(x0::SVector) = SOO.makehessiansystem(static(2), :auto)
function tl_state(x0)
    data = SOO.OptimizationInternal(tl_system(x0), x0)
    data, cost = SOO.computelinearization!!(data, tl_fdf!, data.variables)
    return SOO.withfield(data, Val(:bestcost), cost)
end

@testset "TrialLinearization: without a spare (callbackchangesstate = true), $(typeof(x0))" for x0 in ([0.5, 0.5], SVector(0.5, 0.5))
    data = tl_state(x0)
    ls = data.linsystem
    tl = II.TrialLinearization(ls, True())
    @test tl.trial === nothing && SOO.trialsystem(tl) === nothing && !SOO.isset(tl.ready)
    data = II.settrial!!(data, [0.1, 0.2])
    nc, ng = data.costs.count, data.gradients.count
    for likely in (false, true)
        tl, data, c = II.trialcost!!(tl, data, tl_f, tl_fdf!, likely)
        @test c === tl_f([0.6, 0.7])
        @test !SOO.isset(tl.ready)
    end
    @test data.costs.count == nc + 2 && data.gradients.count == ng
    # linearize!! linearizes at the current point, for the trial linearization and for data that holds one
    g0 = copy(getb(ls))
    d, data, c = II.linearize!!(TLData(tl), data, tl_fdf!)
    @test c === tl_f([0.5, 0.5])
    @test data.linsystem === ls && getb(ls) == g0 && data.gradients.count == ng + 1
end

@testset "TrialLinearization: with a spare (callbackchangesstate = false), $(typeof(x0))" for x0 in ([0.5, 0.5], SVector(0.5, 0.5))
    byvalue = x0 isa SVector
    data = tl_state(x0)
    ls = data.linsystem
    tl = II.TrialLinearization(ls, False())
    spare = tl.trial
    @test typeof(spare) === typeof(ls) && (byvalue || spare !== ls) && SOO.trialsystem(tl) === spare && !SOO.isset(tl.ready)
    data = II.settrial!!(data, [0.1, 0.2])
    nc, ng = data.costs.count, data.gradients.count
    # Not likely: f, and not ready
    tl, data, c = II.trialcost!!(tl, data, tl_f, tl_fdf!, false)
    @test c === tl_f([0.6, 0.7])
    @test !SOO.isset(tl.ready) && data.costs.count == nc + 1 && data.gradients.count == ng
    # Likely: fdf! into the spare, which shares the step with the current system, and is ready
    g0 = copy(getb(ls))
    tl, data, c = II.trialcost!!(tl, data, tl_f, tl_fdf!, true)
    @test c === tl_f([0.6, 0.7])
    @test SOO.isset(tl.ready) && tl.cost === tl_f([0.6, 0.7])
    @test data.costs.count == nc + 1 && data.gradients.count == ng + 1
    @test getb(data.linsystem) == g0           # the current system is untouched
    @test getx(tl.trial) === getx(ls)          # sharex: one step storage (for a value system, the same value)
    gtrial = copy(getb(tl.trial))
    # discardtrial!! makes it not ready: linearize!! then linearizes at the current point
    tl = II.discardtrial!!(tl)
    @test !SOO.isset(tl.ready)
    d, data, c = II.linearize!!(TLData(tl), data, tl_fdf!)
    tl = d.tl
    @test c === tl_f([0.5, 0.5])
    @test (byvalue || data.linsystem === ls) && data.gradients.count == ng + 2
    # Ready: linearize!! swaps the spare in, returns the stored cost, and evaluates nothing
    tl, data, _ = II.trialcost!!(tl, data, tl_f, tl_fdf!, true)
    ng = data.gradients.count
    old = data.linsystem
    d, data, c = II.linearize!!(TLData(tl), data, tl_fdf!)
    tl = d.tl
    @test c === tl_f([0.6, 0.7])
    @test data.gradients.count == ng && !SOO.isset(tl.ready)
    @test (byvalue || data.linsystem !== old) && tl.trial === old
    @test getb(data.linsystem) == gtrial
    @test II.getstep(data) === getx(tl.trial)  # the step storage stays shared after the swap
    # reset!! clears the flag and the stored cost
    tl, data, _ = II.trialcost!!(tl, data, tl_f, tl_fdf!, true)
    tl = II.reset!!(tl)
    @test !SOO.isset(tl.ready) && isnan(tl.cost)
end

@testset "triallinearization: the default is nothing, and the default linearize!! then linearizes" begin
    data = tl_state([0.5, 0.5])
    @test II.triallinearization(:anything) === nothing
    @test SOO.trialsystem(:anything) === nothing
    ng = data.gradients.count
    it, data, c = II.linearize!!(:anything, data, tl_fdf!)
    @test it === :anything && c === tl_f([0.5, 0.5])
    @test data.gradients.count == ng + 1
end
