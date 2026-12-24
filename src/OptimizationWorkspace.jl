# What a workspace caches of a run: the loop's state and the iterator's data, as the last run left them. They hold what
# owns storage (a mutable system and its trial copy, the iterator's arrays, the variable buffers), which the next run's
# state is built round; for a static system they are values.
mutable struct RunCache{D, ID}
    data::D
    itdata::ID
end

mutable struct OptimizationWorkspace{K, D}
    key::Union{Nothing, K}
    data::Union{Nothing, D}
    OptimizationWorkspace{K, D}(key, data) where {K, D} = new{K, D}(key, data)
end
OptimizationWorkspace() = OptimizationWorkspace{Any, Any}(nothing, nothing)

Base.empty!(ws::OptimizationWorkspace) = (ws.key = nothing; ws.data = nothing; ws)
Base.isempty(ws::OptimizationWorkspace) = isnothing(ws.data)

function storeworkspace!(ws::OptimizationWorkspace{K, D}, key, data) where {K, D}
    if key isa K && data isa D
        ws.key = key
        ws.data = data
    else
        @warn "OptimizationWorkspace{$K, $D} can't hold the data for this problem, so it was emptied and every call with it pays the full setup cost. Use `OptimizationWorkspace()` for a workspace that adapts to any problem." maxlog=1
        empty!(ws)
    end
    return ws
end

h_structure_key(::Nothing) = nothing

# The structure of a JacobianObjective's system: the number of residuals. It equals no Hessian
# key, so a workspace built for one objective kind is never reused for the other.
struct JacobianStructureKey
    m::Int
    eltype::DataType   # of a Matrix prototype (Float64 for a number of residuals): a workspace is not reused for another
end
JacobianStructureKey(m::Integer) = JacobianStructureKey(m, Float64)
h_structure_key(k::JacobianStructureKey) = k
# Any other prototype: the system's own structure key (for a matrix, its type and size)
h_structure_key(H) = structurekey(H)

# The structure of a sparse Hessian. It keeps the arrays it was built from so that a later call
# passing the same `H` (or one sharing its `colptr` and `rowval`) matches without rehashing the
# O(nnz) pattern; any other matrix is compared by hashes.
struct SparseStructureKey{M <: SparseMatrixCSC, Ti}
    size::Tuple{Int, Int}
    colptr::Vector{Ti}
    rowval::Vector{Ti}
    hcolptr::UInt
    hrowval::UInt
    nnz::Int
end
h_structure_key(H::SparseMatrixCSC{Tv, Ti}) where {Tv, Ti} =
    SparseStructureKey{typeof(H), Ti}(size(H), H.colptr, H.rowval, hash(H.colptr), hash(H.rowval), length(H.nzval))

function Base.:(==)(a::SparseStructureKey, b::SparseStructureKey)
    return typeof(a) === typeof(b) && a.size == b.size && a.nnz == b.nnz && a.hcolptr == b.hcolptr && a.hrowval == b.hrowval
end
Base.hash(k::SparseStructureKey, h::UInt) = hash((typeof(k), k.size, k.nnz, k.hcolptr, k.hrowval), h)

hkeyvalid(key, H) = key == h_structure_key(H)
function hkeyvalid(key::SparseStructureKey{M}, H::M) where M <: SparseMatrixCSC
    (key.size == size(H) && key.nnz == length(H.nzval)) || return false
    # Same arrays: the pattern is the one that was hashed. Inserting or removing stored entries
    # in place changes the entry count, which was checked above.
    key.colptr === H.colptr && key.rowval === H.rowval && return true
    return key.hcolptr == hash(H.colptr) && key.hrowval == hash(H.rowval)
end

# The structure of a sparse Jacobian prototype: its residual count and its pattern. The
# JacobianStructureKey keeps a sparse Jacobian's key distinct from a sparse Hessian's of the same
# pattern, and from a dense Jacobian's.
struct SparseJacobianPattern{M <: SparseMatrixCSC}
    J::M
end
h_structure_key(p::SparseJacobianPattern) = (JacobianStructureKey(size(p.J, 1)), h_structure_key(p.J))
hkeyvalid(key::Tuple{JacobianStructureKey, SparseStructureKey}, p::SparseJacobianPattern) =
    key[1] == JacobianStructureKey(size(p.J, 1)) && hkeyvalid(key[2], p.J)

# The structure of a Jacobian prototype of another kind (not a matrix or a number of residuals): its
# system's structure key, wrapped so that it never equals the key of a Hessian prototype
struct JacobianPrototypeKey{K}
    key::K
end
Base.:(==)(a::JacobianPrototypeKey, b::JacobianPrototypeKey) = a.key == b.key
Base.hash(k::JacobianPrototypeKey, h::UInt) = hash((JacobianPrototypeKey, k.key), h)
h_structure_key(k::JacobianPrototypeKey) = k

# The structure of a Hessian declared constant: its prototype's, wrapped so that a workspace built for a declared
# objective is never reused for an undeclared one, nor the reverse
struct ConstantHessianStructure{HM}
    H::HM
end
struct ConstantHessianKey{K}
    key::K
end
Base.:(==)(a::ConstantHessianKey, b::ConstantHessianKey) = a.key == b.key
Base.hash(k::ConstantHessianKey, h::UInt) = hash((ConstantHessianKey, k.key), h)
h_structure_key(s::ConstantHessianStructure) = ConstantHessianKey(h_structure_key(s.H))
hkeyvalid(key::ConstantHessianKey, s::ConstantHessianStructure) = hkeyvalid(key.key, s.H)

# A `Vector` of variable blocks of one type and total dimension can still differ in the number
# and sizes of its blocks (e.g. two 3-vectors versus three 2-vectors), so key on those too.
blocklayout_key(x0) = nothing
blocklayout_key(x0::Vector{<:Number}) = nothing
function blocklayout_key(x0::Vector)
    h = hash(length(x0))
    for xi in x0
        h = hash(dynamic(nvars(xi)), h)
    end
    return (length(x0), h)
end

function cachekey(x0, options::OptimizationOptions, H)
    return (typeof(x0), dynamic(nvars(x0)), blocklayout_key(x0), typeof(options), h_structure_key(H))
end

workspacevalid(ws::OptimizationWorkspace, x0, options::OptimizationOptions, H) = keyvalid(ws.key, x0, options, H)
keyvalid(key, x0, options::OptimizationOptions, H) = false   # COV_EXCL_LINE: runs (test/edgepaths.jl), but a constant-result method is called without running its body, so coverage never counts it
function keyvalid(key::Tuple, x0, options::OptimizationOptions, H)
    key[1] === typeof(x0) || return false
    key[2] == dynamic(nvars(x0)) || return false
    key[3] == blocklayout_key(x0) || return false
    key[4] === typeof(options) || return false
    return hkeyvalid(key[5], H)
end

function OptimizationWorkspace(x0, obj::Union{HessianObjective, JacobianObjective}, options::OptimizationOptions=OptimizationOptions(); startstats::Stats=Stats())
    checkentry(x0, obj, options)
    checkbuild(x0, obj)
    ls = workspace_linearsystem(x0, obj, options.linsolver)
    data = OptimizationInternal(ls, x0, startstats, options.collectstats, linearizer(obj))
    iteratedata = construct(options.iterator, ls, options.callbackchangesstate)
    key = cachekey(x0, options, objective_structure(obj))
    cache = RunCache(data, iteratedata)
    return OptimizationWorkspace{typeof(key), typeof(cache)}(key, cache)
end
