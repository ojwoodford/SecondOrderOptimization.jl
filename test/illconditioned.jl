using SecondOrderOptimization, SparseArrays, LinearAlgebra, Test
include("fixtures/load.jl"); loadfixtures("problem.jl")
using DampedLinearSolve: makehessiansystem, solve!, max_diag, Success

# Iterators on problems whose Hessian spans more than the solver resolves

# The Bratu ODE boundary-value problem, -u'' = exp(u) on N interior points, as a sparse
# HessianObjective with H = JᵀJ. J is (N+1)²·tridiag(−1, 2, −1) − diag(exp(u)), so at N = 32768
# cond(JᵀJ) is past 1/eps.
function odebvp_objective(n)
    c = Float64(n + 1)^2
    r = zeros(n)
    function res!(r, u)
        r[1] = (2u[1] - u[2]) * c - exp(u[1])
        @inbounds for i in 2:n-1
            r[i] = (-u[i-1] + 2u[i] - u[i+1]) * c - exp(u[i])
        end
        r[n] = (-u[n-1] + 2u[n]) * c - exp(u[n])
        return r
    end
    jac(u) = spdiagm(-1 => fill(-c, n - 1), 0 => 2c .- exp.(u), 1 => fill(-c, n - 1))
    J0 = jac(zeros(n))
    f(u) = 0.5 * sum(abs2, res!(r, u))
    function fdf!(g, H, u)
        res!(r, u)
        J = jac(u)
        mul!(g, J', r)
        copyto!(nonzeros(H), nonzeros(sparse(J' * J)))   # the same pattern for every u
        return 0.5 * sum(abs2, r)
    end
    return HessianObjective(f, fdf!; H = sparse(J0' * J0))
end

@testset "illconditioned.jl" begin
    # IC1: at N = 32768 the undamped LDLᵀ of the stored JᵀJ is indefinite from rounding alone at
    # iteration 2 (the exact JᵀJ is positive definite, its smallest eigenvalue about 79). A first shift
    # of 1e-4·max_diag (6.9e14) gave a step of norm 3e-12, which ended the run as converged at a
    # cost of 4.7. A shift of eps·max_diag (about 1.5e3), which any positive-definite matrix solves
    # at, is tried first. This run is the one the failure was found on, with LDLᵀ (sparse `:auto` before DampedLinearSolve
    # 0.2.1). Whether undamped Newton then reaches 1e-5 depends on the rounding path: with CHOLMOD its first steps are
    # better, but from a cost of 0.037 the normal equations' step (cond(JᵀJ) past 1/eps, relative residual about 0.7%)
    # raises the cost, and Newton stops on its failure limit. IC1b exercises the retry with both solvers.
    @testset "IC1: a failure from rounding is retried at eps times the diagonal first" begin
        obj = odebvp_objective(32768)
        for iter in (:dogleg, :newton)
            opts = OptimizationOptions(iterator = iter, reldcost = 1e-8, dstep = 1e-8, gtol = 1e-8, maxiters = 500, linsolver = :ldl)
            _, r = optimize(zeros(32768), obj, opts)
            @test r.niterations > 3
            @test r.bestcost < 1e-5
        end
    end

    # IC1b: at u = 0.1 the undamped factorization of the same problem's JᵀJ fails from rounding for both sparse direct
    # solvers, LDLᵀ (Indefinite) and CHOLMOD (NotPositiveDefinite), and succeeds at the eps·max_diag shift. So the first
    # step of Newton and of dogleg is the probe's: a full step (norm about 7) that cuts the cost from 1.2e16 to about
    # 1.5e3, where the old first shift of 1e-4·max_diag gave a negligible step.
    @testset "IC1b: the eps retry, with LDLᵀ and with CHOLMOD" begin
        n = 32768
        obj = odebvp_objective(n)
        x0 = fill(0.1, n)
        H = copy(obj.H); g = zeros(n)
        f0 = obj.fdf!(g, H, x0)
        for s in (:ldl, :cholesky)
            ls = Problem(makehessiansystem(copy(H), s), g)
            damp!(ls, 0.0)
            @test solve!(ls, s) != Success
            damp!(ls, eps() * max_diag(ls))
            @test solve!(ls, s) == Success
            for iter in (:newton, :dogleg)
                x, r = optimize(copy(x0), obj, OptimizationOptions(iterator = iter, maxiters = 1, linsolver = s))
                @test r.niterations == 1
                @test r.bestcost < 1e-10 * f0
                @test norm(x - x0) > 1
            end
        end
    end

    @testset "RS1 on the ODE BVP" begin
        # At N = 32768 LM's damping stays above the smallest curvature for many iterations; it stopped
        # on a small damped step at a cost of 1.6e-8
        _, r = optimize(zeros(32768), odebvp_objective(32768), OptimizationOptions(iterator = :levenbergmarquardt, reldcost = 1e-8, dstep = 1e-8, gtol = 1e-8, maxiters = 500))
        @test r.bestcost < 1e-8
        # At N = 65536 dogleg gets past the first iterations (it stopped at iteration 2 before IC1)
        _, r = optimize(zeros(65536), odebvp_objective(65536), OptimizationOptions(iterator = :dogleg, reldcost = 1e-8, dstep = 1e-8, gtol = 1e-8, maxiters = 500))
        @test r.niterations > 1 && r.bestcost < r.startcost
    end
end
