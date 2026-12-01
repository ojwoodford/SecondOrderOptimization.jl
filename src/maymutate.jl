# The may-mutate vector kernel of the iterators (value-passing-interface.md, decision 3): `map!!(f, dst, srcs...)` returns
# `f` applied elementwise to `srcs`, written into `dst` when `dst` is an array (and `dst` returned), or as a new value
# when it is a static vector. One kernel, two methods: every vector operation of the built-in iterators (negating the
# solution, the Cauchy and dogleg points, Marquardt's scaling) is one call of it, so an iterator's work vectors are
# arrays for a dynamic system and values for a static one with one code path. `dst` may be one of `srcs`.
@inline function map!!(f::F, dst::AbstractArray, srcs::Vararg{Any, K}) where {F, K}
    @inbounds for i in eachindex(dst)
        dst[i] = f(map(s -> s[i], srcs)...)
    end
    return dst
end
@inline map!!(f::F, ::SVector{N, T}, srcs::Vararg{Any, K}) where {F, N, T, K} =
    SVector{N, T}(ntuple(i -> @inbounds(f(map(s -> s[i], srcs)...)), Val(N)))
