using SecondOrderOptimization, Static, LinearAlgebra, Test
include("fixtures/load.jl"); loadfixtures("gradientdescent.jl")   # :gradientdescent, the tutorial's user-defined iterator
const II = SecondOrderOptimization.IteratorInterface

# check_iterator (src/iteratorconformance.jl): the built-in iterators and the tutorial's conform; and for each
# requirement it checks, an iterator broken in that one way makes it throw that requirement's message

@testset "check_iterator: the built-in iterators and the tutorial's conform" begin
    for it in (:newton, :levenbergmarquardt, :levenbergmarquardt_dtd, :dogleg, :gradientdescent)
        @test II.check_iterator(it) === true
    end
    @test_throws ArgumentError II.check_iterator(:not_an_iterator)
end

# Gradient descent (the tutorial's), broken in one way for each K: the requirement it breaks, with a second letter
# where a requirement has a second way to fail
mutable struct BrokenIterator{K}
    stepsize::Float64
    calls::Int           # the calls to iterate!! since construct or reset!!
    g::Vector{Float64}   # storage of its own, for calling fdf! behind the loop's back (K = :7b)
    H::Matrix{Float64}
end
const BROKEN = (Symbol("1a"), Symbol("1b"), Symbol("2"), Symbol("3"), Symbol("4"), Symbol("5"), Symbol("6a"), Symbol("6b"), Symbol("7a"), Symbol("7b"))
for K in BROKEN
    s = QuoteNode(Symbol(:broken, K))
    @eval II.iteratorname(::StaticSymbol{$s}) = $("broken $K")
    @eval II.construct(::StaticSymbol{$s}, ls, ::StaticBool) =
        (n = length(II.similarstep(ls)); BrokenIterator{$(QuoteNode(K))}(1.0, 0, zeros(n), zeros(n, n)))
end
II.reset!!(d::BrokenIterator) = (d.stepsize = 1.0; d.calls = 0; d)
II.reset!!(d::BrokenIterator{Symbol("6a")}) = (d.stepsize = 1.0; d)   # 6: forgets the count, so a second run differs
II.restrictedstep(d::BrokenIterator{Symbol("3")}) = 0                 # 3: not a Bool

# The hooks, each a no-op but for its K
before!(d, data, ls, f, fdf!) = nothing
before!(d::BrokenIterator{Symbol("6a")}, data, ls, f, fdf!) = (d.calls += 1; d.calls > 20 && (d.stepsize *= 0.3); nothing)
before!(d::BrokenIterator{Symbol("4")}, data, ls, f, fdf!) = II.systemisfinite(ls) || error("a non-finite Hessian")   # 4: throws
before!(d::BrokenIterator{Symbol("6b")}, data, ls, f, fdf!) = (d.g = copy(II.getgradient(data)); nothing)              # 6: allocates
before!(d::BrokenIterator{Symbol("7a")}, data, ls, f, fdf!) = (f(II.getstep(data)); nothing)                           # 7: an uncounted f
before!(d::BrokenIterator{Symbol("7b")}, data, ls, f, fdf!) = (fdf!(d.g, d.H, II.getstep(data)); nothing)              # 7: an uncounted fdf!
# (the state and the cost)
after(d, (data, cost)) = (data, cost)
after(d::BrokenIterator{Symbol("1a")}, (data, cost)) = (data, Float32(cost))                                        # 1: not a Float64
after(d::BrokenIterator{Symbol("1b")}, (data, cost)) = (data, cost + 1)                                             # 1: not f at the trial point
after(d::BrokenIterator{Symbol("2")}, (data, cost)) = (II.setstep!!(x -> x * 2, data, II.getstep(data)), cost)     # 2: the step is not the trial's
after(d::BrokenIterator{Symbol("5")}, (data, cost)) = isnan(cost) ? error("a NaN cost") : (data, cost)              # 5: throws

function II.iterate!!(d::BrokenIterator, data, ls, f::F, fdf!::FDF, options) where {F, FDF}
    before!(d, data, ls, f, fdf!)
    gradient = II.getgradient(data)
    data = II.setstep!!(Base.Fix2(*, -d.stepsize), data, gradient)
    data = II.settrial!!(data)
    data, cost = after(d, II.trialcost!!(data, f))
    inner = 0
    while !(cost <= II.getbestcost(data)) && inner < 100 && d.stepsize >= floatmin(Float64)
        inner += 1
        d.stepsize *= 0.5
        data = II.setstep!!(Base.Fix2(*, -d.stepsize), data, gradient)
        data = II.settrial!!(data)
        data, cost = after(d, II.trialcost!!(data, f))
    end
    d.stepsize *= 2.0
    return d, data, ls, cost
end

@testset "check_iterator: an iterator broken in one way breaks that requirement" begin
    for (K, k, where_) in ((Symbol("1a"), 1, "at iteration 1: returned a Float32"),
                           (Symbol("1b"), 1, "at iteration 1: returned"),
                           (Symbol("2"), 2, "at iteration 1"),
                           (Symbol("3"), 3, "at iteration 1: it is a Int64"),
                           (Symbol("4"), 4, ": the run threw"),
                           (Symbol("5"), 5, ": the run threw"),
                           (Symbol("6a"), 6, "on the second run: its costs differ"),
                           (Symbol("6b"), 6, "on the second run: it allocated"),
                           (Symbol("7a"), 7, "at the end of the run: "),
                           (Symbol("7b"), 7, "gradient computations counted"))
        @testset "requirement $k ($K)" begin
            err = try II.check_iterator(Symbol(:broken, K)); nothing catch e; e end
            @test err isa ErrorException
            msg = sprint(showerror, err)
            @test occursin("check_iterator(:broken$K): requirement $k (", msg)
            @test occursin(where_, msg)
            # it names the problem
            @test occursin(r" is violated on (the |Rosenbrock)", msg)
        end
    end
end
