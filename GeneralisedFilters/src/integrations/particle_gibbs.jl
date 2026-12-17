using ADTypes: ADTypes
import DifferentiationInterface as DI

export ParticleGibbs, ParticleGibbsModel

## TYPES #####################################################################################

"""
    ParticleGibbs{CS, PS, ADT} <: AbstractMCMC.AbstractSampler

Particle Gibbs sampler that alternates between a parameter update (e.g., NUTS) and a
trajectory update (conditional SMC).

# Fields
- `csmc::CS`: Conditional SMC sampler for trajectory updates (e.g., `ConditionalSMC(RBPF(BF(200), KF()), AncestorSampling())`)
- `param::PS`: Parameter sampler (e.g., `AdvancedHMC.NUTS(0.8)`)
- `adtype::ADT`: AD backend (`ADTypes.AbstractADType`). `nothing` uses AdvancedHMC's default
  (ForwardDiff). Both regular and hierarchical models support ForwardDiff and Mooncake.
  Load the package corresponding to the selected AD backend.

# Examples
```julia

# Regular SSM
ParticleGibbs(ConditionalSMC(BF(100), NoRefreshment()), NUTS(0.8))

# Hierarchical SSM with reverse-mode AD
ParticleGibbs(ConditionalSMC(RBPF(BF(200), KF()), AncestorSampling()), NUTS(0.8); adtype=AutoMooncake())
```
"""
struct ParticleGibbs{CS<:ConditionalSMC,PS,ADT<:Union{Nothing,ADTypes.AbstractADType}} <:
       AbstractMCMC.AbstractSampler
    csmc::CS
    param::PS
    adtype::ADT
end

function ParticleGibbs(csmc::ConditionalSMC, param; adtype=nothing)
    return ParticleGibbs(csmc, param, adtype)
end

"""
    ParticleGibbsModel{PT, MT} <: AbstractMCMC.AbstractModel

Model for particle Gibbs inference, combining a prior on parameters with a parameterised SSM.

# Fields
- `prior::PT`: Multivariate prior distribution on the parameter vector θ
- `param_model::MT`: A `ParameterisedSSM` mapping θ to a concrete SSM

# Examples
```julia
pssm = ParameterisedSSM(θ -> build_model(θ, fixed), observations)
model = ParticleGibbsModel(MvNormal(zeros(d), 4.0*I), pssm)
```
"""
struct ParticleGibbsModel{PT,MT<:ParameterisedSSM} <: AbstractMCMC.AbstractModel
    prior::PT
    param_model::MT
end

"""
    ParticleGibbsState{VT, TT, PS}

Internal state of the particle Gibbs sampler.

# Fields
- `θ`: Current parameter vector
- `trajectory`: Current reference trajectory ([`ReferenceTrajectory`](@ref))
- `param_state`: Parameter sampler state (e.g., `AdvancedHMC.HMCState`)
"""
struct ParticleGibbsState{VT,TT,PS}
    θ::VT
    trajectory::TT
    param_state::PS
end

"""
    ParticleGibbsTransition{VT, NT}

A single transition of the particle Gibbs sampler, containing the parameter values and
diagnostics from the parameter sampler.
"""
struct ParticleGibbsTransition{VT,NT<:NamedTuple}
    θ::VT
    stat::NT
end

## INNER FILTER EXTRACTION ####################################################################

_get_inner_filter(::AbstractParticleFilter) = nothing
_get_inner_filter(pf::RBPF) = pf.af
_get_inner_filter(pf::AuxiliaryParticleFilter) = _get_inner_filter(pf.pf)

## LOG-DENSITY MODEL CONSTRUCTION #############################################################

# Preparation belongs to one fixed conditional target. Rebuild it when CSMC changes x.
struct DifferentiatedParameterDensity{L,F,A,P}
    target::L
    objective::F
    adtype::A
    preparation::P
end
function LogDensityProblems.capabilities(::Type{<:DifferentiatedParameterDensity})
    return LogDensityProblems.LogDensityOrder{1}()
end
function LogDensityProblems.dimension(ld::DifferentiatedParameterDensity)
    return LogDensityProblems.dimension(ld.target)
end
LogDensityProblems.logdensity(ld::DifferentiatedParameterDensity, θ) = ld.objective(θ)
function LogDensityProblems.logdensity_and_gradient(ld::DifferentiatedParameterDensity, θ)
    return DI.value_and_gradient(ld.objective, ld.preparation, ld.adtype, θ)
end

# Build one CPU conditional target per parameter update, outside all repeated
# likelihood/gradient evaluations. Keep the device trajectory in sampler state.
_parameter_inputs(::AbstractExecution, param_model, trajectory) = (param_model, trajectory)
function _parameter_inputs(ex::GPUExecution, param_model, trajectory)
    host_model = ParameterisedSSM(
        param_model.build, _path_values(ex, param_model.observations)
    )
    return host_model, _path_values(ex, trajectory)
end

function _create_log_density_model(
    model::ParticleGibbsModel,
    af,
    trajectory,
    adtype;
    initial_params=mean(model.prior),
    execution::AbstractExecution=SerialExecution(),
)
    param_model, path = _parameter_inputs(execution, model.param_model, trajectory)
    ld = SSMParameterLogDensity(model.prior, param_model, af, path)
    adtype === nothing && return AbstractMCMC.LogDensityModel(ld)
    objective = θ -> LogDensityProblems.logdensity(ld, θ)
    prep = DI.prepare_gradient(objective, adtype, initial_params)
    return AbstractMCMC.LogDensityModel(
        DifferentiatedParameterDensity(ld, objective, adtype, prep)
    )
end

## ABSTRACTMCMC INTERFACE #####################################################################

function AbstractMCMC.step(
    rng::AbstractRNG,
    model::ParticleGibbsModel,
    pg::ParticleGibbs;
    initial_params=nothing,
    kwargs...,
)
    # Sample initial θ
    θ = if isnothing(initial_params)
        Vector(rand(rng, model.prior))
    else
        Vector(initial_params)
    end

    # Build SSM and run unconditional CSMC for initial trajectory
    ssm = model.param_model.build(θ)
    af = _get_inner_filter(pg.csmc.pf)
    trajectory, _ = _csmc_sample(rng, ssm, pg.csmc, model.param_model.observations, nothing)

    # Create log-density model (uses outer-only trajectory for hierarchical models)
    outer_traj = trajectory
    ld_model = _create_log_density_model(
        model, af, outer_traj, pg.adtype; initial_params=θ, execution=execution(pg.csmc.pf)
    )

    # Run initial parameter step
    _, param_state = AbstractMCMC.step(rng, ld_model, pg.param; initial_params=θ, kwargs...)

    # Extract new θ and run CSMC
    θ_new = AbstractMCMC.getparams(param_state)
    ssm_new = model.param_model.build(θ_new)
    trajectory_new, _ = _csmc_sample(
        rng, ssm_new, pg.csmc, model.param_model.observations, trajectory
    )

    transition = ParticleGibbsTransition(θ_new, AbstractMCMC.getstats(param_state))
    state = ParticleGibbsState(θ_new, trajectory_new, param_state)

    return transition, state
end

function AbstractMCMC.step(
    rng::AbstractRNG,
    model::ParticleGibbsModel,
    pg::ParticleGibbs,
    state::ParticleGibbsState;
    kwargs...,
)
    # Create fresh log-density model with current trajectory
    af = _get_inner_filter(pg.csmc.pf)
    outer_traj = state.trajectory
    ld_model = _create_log_density_model(
        model,
        af,
        outer_traj,
        pg.adtype;
        initial_params=state.θ,
        execution=execution(pg.csmc.pf),
    )

    # Refresh cached target density/gradient after the trajectory changes, preserving adaptation.
    _, param_state = AbstractMCMC.step(
        rng,
        ld_model,
        pg.param,
        AbstractMCMC.setparams!!(ld_model, state.param_state, state.θ);
        kwargs...,
    )

    # Extract new θ and run CSMC (pass full trajectory for conditioning)
    θ_new = AbstractMCMC.getparams(param_state)
    ssm_new = model.param_model.build(θ_new)
    trajectory_new, _ = _csmc_sample(
        rng, ssm_new, pg.csmc, model.param_model.observations, state.trajectory
    )

    transition = ParticleGibbsTransition(θ_new, AbstractMCMC.getstats(param_state))
    new_state = ParticleGibbsState(θ_new, trajectory_new, param_state)

    return transition, new_state
end

## CHAIN OUTPUT ###############################################################################

function AbstractMCMC.bundle_samples(
    ts::Vector{<:ParticleGibbsTransition},
    model::ParticleGibbsModel,
    sampler::ParticleGibbs,
    state,
    ::Type{C};
    param_names=nothing,
    kwargs...,
) where {C<:AbstractMCMC.SamplingOutput}
    names = if isnothing(param_names)
        [Symbol("θ[$i]") for i in eachindex(first(ts).θ)]
    else
        vec(Symbol[Symbol(n) for n in param_names])
    end
    draws = map(ts) do t
        length(names) == length(t.θ) || throw(
            ArgumentError("expected $(length(t.θ)) parameter names, got $(length(names))"),
        )
        return (params=t.θ, param_names=names, stats=t.stat)
    end
    return AbstractMCMC.bundle_samples(draws, model, sampler, state, C; kwargs...)
end
