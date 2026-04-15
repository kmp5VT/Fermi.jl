function compute!(I::IntegralHelper{<:AbstractFloat,<:AbstractERI,AtomicOrbitals}, entry::String)

    if entry == "S" 
        compute_S!(I)
    elseif entry == "T" 
        compute_T!(I)
    elseif entry == "V" 
        compute_V!(I)
    elseif entry == "ERI" 
        compute_ERI!(I)
    elseif entry == "THC"
        compute_THC_ERI!(I)
    else
        throw(FermiException("Invalid key for IntegralHelper: $(entry)."))
    end
end

function compute_S!(I::IntegralHelper{T, E, AtomicOrbitals}) where {T<:AbstractFloat, E<:AbstractERI}
    bs = I.orbitals.basisset
    I.cache["S"] = T.(overlap(bs))
end

function compute_T!(I::IntegralHelper{T, E, AtomicOrbitals}) where {T<:AbstractFloat, E<:AbstractERI}
    bs = I.orbitals.basisset
    I.cache["T"] = T.(kinetic(bs))
end

function compute_V!(I::IntegralHelper{T, E, AtomicOrbitals}) where {T<:AbstractFloat, E<:AbstractERI}
    bs = I.orbitals.basisset
    I.cache["V"] = T.(nuclear(bs))
end

function compute_ERI!(I::IntegralHelper{T, E, AtomicOrbitals}) where {T<:AbstractFloat, E<:AbstractDFERI}

    bs = I.orbitals.basisset
    auxbs = I.eri_type.basisset
    J = T.(ERI_2e2c(auxbs))
    Pqp = T.(ERI_2e3c(bs, auxbs))
    Jh = similar(J)
    Jh .= Array(real(J^(-1/2)))
    @tensor b[Q,p,q] := Pqp[p,q,P]*Jh[P,Q]
    I.cache["ERI"] = b
end

function compute_ERI!(I::IntegralHelper{T, Chonky, AtomicOrbitals}) where T<:AbstractFloat
    bs = I.orbitals.basisset
    I.cache["ERI"] = T.(ERI_2e4c(bs))
end

function compute_ERI!(I::IntegralHelper{T, SparseERI, AtomicOrbitals}) where T<:AbstractFloat
    bs = I.orbitals.basisset
    ### WONT WORK FOR SINGLE PRECISION
    I.cache["ERI"] = Fermi.FermiSparse(sparseERI_2e4c(bs)...)
end



function compute_THC_ERI!(I::IntegralHelper{T, E, AtomicOrbitals}) where {T<:AbstractFloat, E<:AbstractDFERI}
    bs = I.orbitals.basisset
    auxbs = I.eri_type.basisset
    J = T.(ERI_2e2c(auxbs))
    Pqp = T.(ERI_2e3c(bs, auxbs))

    nao, _, naux = size(Pqp)
    μ, ν, X = Index.((nao, nao, naux), ("μ", "ν", "aux"))

    b = reshape(sqrt(Symmetric(J))\ reshape(Pqp, (nao*nao, naux))', (naux, nao, nao))
    Pit = itensor(permutedims(b, (2,3,1)), μ, ν, X)
    cpd = decompose_3c_eri(Pit, nao, naux)
    
    I.cache["CPD"] = deepcopy(cpd)

    core = cpd[3] * prime(cpd[3], tags="rank")
    pop!(cpd.factors)
    push!(cpd.factors, core)

    I.cache["THC"] = cpd
end

function decompose_3c_eri(Pit, nao, naux)
    r = Index(Int(floor(3.5 * naux)), "rank")
    nsamples = 50 * naux

    cpd = ITensorCPD.random_CPD(Pit, r; rng=RandomDevice())
    
    alg = ITensorCPD.KSEQRCSPivProjected(1, nsamples, (1,2,3), 50)
    als = ITensorCPD.compute_als(Pit, cpd; alg, check=ITensorCPD.CPAngleCheck(1e-5, 100),
     normal=true,
     trunc_tol=1e-6,
     injective=true, 
     guess_num_levs=Int(floor(5 * naux)),
     prelim_sample_size=10 * naux, 
     prelim_niter=10,)

    cpd = ITensorCPD.optimize(cpd, als; verbose=true);

    als.additional_items[:permute_symm_inds] =[1,1,3]
    cpd = ITensorCPD.optimize(cpd, als; verbose=true);
    
    cpd[3] .= ITensorCPD.had_contract(cpd[3], cpd[], r)
    cpd.λ .= itensor(ones(ITensorCPD.ITensors.dim(r)), r)
    return cpd 
end