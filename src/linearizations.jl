# The linearizations: how `fdf!` fills the gradient and the linear system, by the filling the system's type states, and
# the linearization of an objective whose Hessian is constant.

# The one linearization: `g, ls, cost = linearizesystem!!(lin, g, ls, x, scratch)`. In place: the system and the gradient
# zeroed, then `fdf!(g, getA(ls), x)`. By value: `ValueLinearization`'s `(cost, g, H)`, then `sethessian`. An in-place
# `fdf!` meeting a value system writes into static arrays, zeroed, whose values are handed on (the adapter): the state's
# `scratch`, built with the state, so that nothing is allocated whether or not `fdf!` is inlined (local arrays that a
# call does not inline are allocated on the heap).
@inline linearizesystem!!(lin::L, g, ls, x, scratch) where L = linearizesystem!!(fillsbyvalue(ls), lin, g, ls, x, scratch)
@inline function linearizesystem!!(::False, fdf!::F, g, ls, x, scratch) where F
    ls = zero!!(ls)
    cost = @inline fdf!(fill!(g, 0.0), getA(ls), x)
    return g, ls, cost
end
@inline function linearizesystem!!(::True, lin::ValueLinearization, g, ls, x, scratch)
    cost, gx, H = @inline lin.fdf(x)
    return typeof(g)(gx), sethessian(ls, H), cost
end
@inline function linearizesystem!!(::True, fdf!::F, g, ls, x, (gx, H)) where F
    cost = @inline fdf!(fill!(gx, 0.0), fill!(H, zero(eltype(H))), x)
    return typeof(g)(gx), sethessian(ls, H), cost
end

# A constant Hessian (`HessianObjective`'s `constanthessian`). The run's linearization is `ConstantHessian(fdf!)`, of
# which the loop calls `fdf!` itself once, at the start (`firstlinearization!!`); it hands the iterators
# `GradientOnly(fdf!)`, which sets the cost and the gradient and leaves the system as it is, its factor included.
struct ConstantHessian{FDF}
    fdf!::FDF
end
struct GradientOnly{FDF}
    fdf!::FDF
end
@inline firstfdf(lin) = lin
@inline firstfdf(lin::ConstantHessian) = lin.fdf!
@inline laterlinearization(lin) = lin
@inline laterlinearization(lin::ConstantHessian) = GradientOnly(lin.fdf!)
@inline function linearizesystem!!(lin::GradientOnly, g, ls, x, scratch)
    g, cost = newgradient!!(lin.fdf!, g, x, scratch)
    return g, ls, cost
end
@inline function newgradient!!(lin::ValueLinearization, g::SVector, x, ::Nothing)
    cost, gx = @inline lin.fdf(x, nothing)
    return typeof(g)(gx), cost
end
@inline function newgradient!!(fdf!::F, g::SVector, x, (gx, _)::Tuple) where F
    cost = @inline fdf!(fill!(gx, 0.0), nothing, x)
    return typeof(g)(gx), cost
end
@inline function newgradient!!(fdf!::F, g, x, scratch) where F
    cost = @inline fdf!(fill!(g, 0.0), nothing, x)
    return g, cost
end

# The state's storage for the adapter, for an in-place linearization of a value system only: what it hands an in-place
# `fdf!` is an MVector in Float64 and an MMatrix in the system's element type
adapterscratch(::False, lin, ls) = nothing
adapterscratch(::True, ::Union{Nothing, ValueLinearization}, ls) = nothing
adapterscratch(b::True, lin::ConstantHessian, ls) = adapterscratch(b, lin.fdf!, ls)
adapterscratch(::True, lin, ls) = adapterbuffers(zerovector(ls), systemeltype(ls))
adapterbuffers(::StaticVector{N}, ::Type{T}) where {N, T} = zero(MVector{N, Float64}), zero(MMatrix{N, N, T})

# The run's linearizations at `x`, timed and counted: `data, ls, cost`
@inline function linearizeat!!(data, ls, fdf!::FDF, x) where FDF
    g, cost = data.gradient, 0.0
    ns = @elapsed_ns_if collectsstats(data) ((g, ls, cost) = linearizesystem!!(fdf!, g, ls, x, data.scratch))
    return withfield(withfield(data, Val(:gradients), data.gradients + ns), Val(:gradient), g), ls, cost
end
# The first, at the start of the run. A constant Hessian is formed here, and factorized for an iterator that solves
# undamped: the system the loop carries from then on may be of another type than the one the run was given
@inline function firstlinearization!!(data, ls, lin, itdata, linsolver)
    data, ls, cost = linearizeat!!(data, ls, firstfdf(lin), data.variables)
    return data, factorizeconstant!!(lin, solvesundamped(itdata), ls, linsolver), cost
end
@inline factorizeconstant!!(lin, undamped, ls, linsolver) = ls
@inline factorizeconstant!!(::ConstantHessian, ::True, ls, linsolver) = factorize!!(ls, linsolver)

# What an iterator's `construct` is given for a constant Hessian: a system with no spare (`sparesystem`), so that a trial
# linearization holds a spare gradient alone. It is not solved.
struct ConstantHessianSystem{LS} <: AbstractLinearSystem
    ls::LS
end
@inline iteratorsystem(lin, ls) = ls
@inline iteratorsystem(::ConstantHessian, ls) = ConstantHessianSystem(ls)
for f in (:getA, :zerovector, :fillsbyvalue, :systemeltype, :dampingfloor)
    @eval DampedLinearSolve.$f(s::ConstantHessianSystem) = $f(s.ls)
end
# The spare system for a trial point
sparesystem(ls) = copy_structure(ls)
sparesystem(::ConstantHessianSystem) = nothing
