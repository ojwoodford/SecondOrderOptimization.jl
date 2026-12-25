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
@inline function map!!(f::F, ::SVector{N, T}, srcs::Vararg{Any, K}) where {F, N, T, K}
    vs = map(readonce, srcs)
    return SVector{N, T}(ntuple(i -> @inbounds(f(map(s -> s[i], vs)...)), Val(N)))
end

# A static vector rebuilt from its elements, its tuple read once; anything else as it is. For a vector that the loop carries
# or a branch chose. Each `v[i]` reads the tuple and then the element, and for such a `v` Julia's optimizer carries one copy
# of the whole tuple through the loop for every one of those reads. LLVM cannot remove the copies, whose unused parts feed
# each other round the loop: at 12 variables they were some 1600 block copies in the code, and most of a small solve's time.
# Read once, only the elements are carried.
@inline readonce(v) = v
@inline function readonce(v::SVector{N, T}) where {N, T}
    t = getfield(v, :data)
    return SVector{N, T}(ntuple(i -> @inbounds(t[i]), Val(N)))
end
