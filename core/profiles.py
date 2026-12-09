"""Explicit statistical and topology profiles for audited BaMFA references.

Profiles describe rules. They do not silently resolve priors or construct a
PyMC model; the compiler introduced in a later milestone will do that.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PriorRule:
    stock_distribution: str = "normal"
    flow_distribution: str = "truncated_normal"
    default_stock_location: float | None = None
    default_flow_location: float | None = None
    default_stock_location_source: str = "constant"
    default_flow_location_source: str = "constant"
    default_flow_fallback: float | None = None
    default_variance_multiplier: float = 100.0
    explicit_variance_multiplier: float = 40.0
    missing_quantity_variance_multiplier: float | None = None
    minimum_variance: float = 0.01
    explicit_location_transform: str = "identity"
    observation_seeded: bool = False
    zero_flow_location: float | None = None
    zero_flow_variance: float | None = None
    missing_quantity_policy: str = "error"
    priorvar_is_variance: bool = False
    priorvar_precedence: str = "highest"
    aggregate_prior_policy: str = "requires_explicit_allocation_rule"


@dataclass(frozen=True)
class NoiseRule:
    """Rule for resolving SDs from observations or fixed balance settings."""

    mode: str = "user_defined"  # user_defined, fixed, hierarchical
    relative_sd: float | None = None
    minimum_sd: float | None = None
    fixed_sd: float | None = None
    distribution: str = "inverse_gamma"  # fixed or inverse_gamma
    alpha: float | None = None
    beta_multiplier: float | None = None
    scope: str = "per_observation"  # per_observation, shared, fixed
    random_quantity: str = "standard_deviation"


@dataclass(frozen=True)
class LikelihoodRule:
    stock_observation: str = "normal"
    flow_observation: str = "truncated_normal"
    ratio_observation: str = "normal"
    physical_constraint: str = "normal"
    flow_lower_bound: float = 0.0


@dataclass(frozen=True)
class TopologyRule:
    mass_balance_scope: str = "selected_processes"  # selected_processes, all_child_processes
    aggregate_observation_policy: str = "expand_to_atomic_variables"
    ratio_topology_policy: str = "does_not_create_variables"
    preserve_zero_balance_rows: bool = True
    overlapping_groups: bool = True
    self_loop_policy: str = "signed_incidence_sum"


@dataclass(frozen=True)
class ModelProfile:
    id: str
    version: str
    name: str
    description: str
    provenance_status: str
    prior_rule: PriorRule
    likelihood_rule: LikelihoodRule
    observation_noise: NoiseRule
    ratio_noise: NoiseRule
    balance_noise: NoiseRule
    topology_rule: TopologyRule
    ratio_likelihood_enabled: bool
    notes: tuple[str, ...] = ()
    # Notebook execution default, distinct from supported hierarchical rules.
    reference_noise_mode: str | None = None


NATIVE_BAMFA = ModelProfile(
    id="native-bamfa",
    version="1.0.0",
    name="Standard BaMFA",
    description="User-defined BaMFA model; no case-specific prior or noise values are assumed.",
    provenance_status="native",
    prior_rule=PriorRule(
        default_stock_location=None,
        default_flow_location=None,
        default_variance_multiplier=0.0,
        explicit_variance_multiplier=0.0,
        minimum_variance=0.0,
        explicit_location_transform="identity",
        observation_seeded=False,
        missing_quantity_policy="error",
        aggregate_prior_policy="requires_explicit_allocation_rule",
    ),
    likelihood_rule=LikelihoodRule(),
    observation_noise=NoiseRule(mode="user_defined"),
    ratio_noise=NoiseRule(mode="user_defined"),
    balance_noise=NoiseRule(mode="user_defined"),
    topology_rule=TopologyRule(),
    ratio_likelihood_enabled=False,
    notes=("A latent variable must receive an explicit prior before inference.",),
)


ALUMINIUM_WANG_ARCHIVE = ModelProfile(
    id="aluminium-wang-archive",
    version="1.0.0",
    name="Aluminium — Wang et al. reference implementation",
    description="Archived profile reconstructed from the supplied original Aluminium repository snapshot.",
    provenance_status="source_snapshot",
    prior_rule=PriorRule(
        default_stock_location=1.0,
        default_flow_location=1.0,
        default_variance_multiplier=100.0,
        explicit_variance_multiplier=40.0,
        minimum_variance=0.01,
        explicit_location_transform="power_of_ten_rounding",
        observation_seeded=True,
        zero_flow_location=0.01,
        zero_flow_variance=0.01,
        missing_quantity_policy="error",
        priorvar_is_variance=False,
        aggregate_prior_policy="legacy_child_rows_only",
    ),
    likelihood_rule=LikelihoodRule(),
    observation_noise=NoiseRule(
        mode="hierarchical", relative_sd=0.1, minimum_sd=0.1,
        distribution="inverse_gamma", alpha=4.0, beta_multiplier=3.0,
        scope="per_observation",
    ),
    ratio_noise=NoiseRule(
        mode="hierarchical", relative_sd=0.1, minimum_sd=0.01,
        distribution="inverse_gamma", alpha=4.0, beta_multiplier=3.0,
        scope="per_observation",
    ),
    balance_noise=NoiseRule(
        mode="hierarchical", fixed_sd=0.05, distribution="inverse_gamma",
        alpha=4.0, beta_multiplier=3.0, scope="shared",
    ),
    topology_rule=TopologyRule(
        mass_balance_scope="all_child_processes",
        aggregate_observation_policy="expand_to_atomic_variables",
        ratio_topology_policy="legacy_expand_candidates",
        preserve_zero_balance_rows=True,
        overlapping_groups=True,
    ),
    ratio_likelihood_enabled=False,
    reference_noise_mode="fixed",
    notes=(
        "The original notebook uses fixed noise; hierarchical noise is an alternative.",
        "The original notebook defaults to ratio_likelihood_enabled=False; the ratio arrays are still constructed.",
        "Direct non-zero observations seed prior parameters before explicit prior rows overwrite them.",
        "The zero-flow prior adjustment is 0.01 in the supplied original source snapshot.",
        "Hierarchical balance noise is one shared InverseGamma-distributed standard deviation.",
    ),
)


ALUMINIUM_ELEMENTTRACKER_ARCHIVE = ModelProfile(
    id="aluminium-elementtracker-archive",
    version="1.0.0",
    name="Aluminium — ElementTracker snapshot",
    description="ElementTracker Aluminium snapshot; prior rules match the supplied original code, with ratio likelihood enabled in its run notebook.",
    provenance_status="source_snapshot",
    prior_rule=ALUMINIUM_WANG_ARCHIVE.prior_rule,
    likelihood_rule=ALUMINIUM_WANG_ARCHIVE.likelihood_rule,
    observation_noise=ALUMINIUM_WANG_ARCHIVE.observation_noise,
    ratio_noise=ALUMINIUM_WANG_ARCHIVE.ratio_noise,
    balance_noise=ALUMINIUM_WANG_ARCHIVE.balance_noise,
    topology_rule=ALUMINIUM_WANG_ARCHIVE.topology_rule,
    ratio_likelihood_enabled=True,
    reference_noise_mode="fixed",
    notes=("This profile differs from the original notebook profile in the default ratio likelihood switch.",),
)


WOOD_ELEMENTTRACKER_ARCHIVE = ModelProfile(
    id="wood-elementtracker-archive",
    version="1.0.0",
    name="Global Wood — ElementTracker snapshot",
    description="Archived profile reconstructed from the supplied ElementTracker Wood code and workbook snapshot.",
    provenance_status="source_snapshot_publication_commit_unverified",
    prior_rule=PriorRule(
        default_stock_location=0.0,
        default_flow_location=None,
        default_stock_location_source="constant",
        default_flow_location_source="mean_eligible_flow_prior",
        default_flow_fallback=1.0,
        default_variance_multiplier=100.0,
        explicit_variance_multiplier=42.0,
        missing_quantity_variance_multiplier=42.0,
        minimum_variance=0.01,
        explicit_location_transform="identity",
        observation_seeded=False,
        zero_flow_location=0.001,
        zero_flow_variance=0.001,
        missing_quantity_policy="use_default",
        priorvar_is_variance=True,
        priorvar_precedence="highest",
        aggregate_prior_policy="child_rows_only_no_automatic_allocation",
    ),
    likelihood_rule=LikelihoodRule(),
    observation_noise=NoiseRule(
        mode="hierarchical", relative_sd=0.1, minimum_sd=0.1,
        distribution="inverse_gamma", alpha=4.0, beta_multiplier=3.0,
        scope="per_observation",
    ),
    ratio_noise=NoiseRule(
        mode="hierarchical", relative_sd=0.1, minimum_sd=0.01,
        distribution="inverse_gamma", alpha=4.0, beta_multiplier=3.0,
        scope="per_observation",
    ),
    balance_noise=NoiseRule(mode="fixed", fixed_sd=0.5, distribution="fixed", scope="fixed"),
    topology_rule=TopologyRule(
        mass_balance_scope="all_child_processes",
        aggregate_observation_policy="expand_to_atomic_variables",
        ratio_topology_policy="legacy_expand_candidates",
        preserve_zero_balance_rows=True,
        overlapping_groups=True,
    ),
    ratio_likelihood_enabled=True,
    reference_noise_mode="fixed",
    notes=(
        "The supplied notebook uses fixed noise; hierarchical noise is an alternative.",
        "The default flow location is the mean of eligible child-to-child flow prior quantities; fallback is 1.0 if invalid or non-positive.",
        "The default stock location is zero; no observation-seeded prior is used.",
        "An input priorvar is interpreted as a variance and overrides the rule-derived variance.",
        "Hierarchical noise applies to stock, flow and ratio observations; mass balance SD remains fixed at 0.5.",
        "The supplied repository snapshot is not yet tied to a verified publication commit.",
    ),
)


CONSTRUCTION_AGGREGATES_2019 = ModelProfile(
    id="construction-aggregates-england-2019",
    version="1.0.0",
    name="Construction Aggregates — England 2019",
    description="Archived profile reconstructed from the active England 2019 Construction Aggregates notebook and preprocessing code.",
    provenance_status="source_snapshot",
    prior_rule=PriorRule(
        default_stock_location=1000.0,
        default_flow_location=1000.0,
        default_variance_multiplier=10.0,
        explicit_variance_multiplier=4.0,
        minimum_variance=0.01,
        explicit_location_transform="identity",
        observation_seeded=False,
        zero_flow_location=0.1,
        zero_flow_variance=0.01,
        missing_quantity_policy="error",
        priorvar_is_variance=False,
        aggregate_prior_policy="notebook_parent_allocation_then_child_override",
    ),
    likelihood_rule=LikelihoodRule(
        stock_observation="normal",
        flow_observation="truncated_normal",
        ratio_observation="normal",
        physical_constraint="normal",
        flow_lower_bound=0.0,
    ),
    observation_noise=NoiseRule(
        mode="fixed", relative_sd=0.1, minimum_sd=0.3,
        distribution="fixed", scope="fixed",
    ),
    ratio_noise=NoiseRule(
        mode="fixed", relative_sd=0.3, minimum_sd=0.01,
        distribution="fixed", scope="fixed",
    ),
    balance_noise=NoiseRule(
        mode="fixed", fixed_sd=300.0, distribution="fixed", scope="fixed",
    ),
    topology_rule=TopologyRule(
        mass_balance_scope="selected_processes",
        aggregate_observation_policy="expand_to_atomic_variables",
        ratio_topology_policy="legacy_expand_candidates",
        preserve_zero_balance_rows=True,
        overlapping_groups=True,
    ),
    ratio_likelihood_enabled=True,
    reference_noise_mode="fixed",
    notes=(
        "The active runaggregatemodel.ipynb notebook uses scale=1.0 and fixed observation noise.",
        "The call to prior.definepriors is commented out; the active prior rules are the inline notebook allocation loops.",
        "Parent stock and flow priors are distributed over child variables; child-level priors overwrite those allocations.",
        "The notebook selects mass balances only for child process numbers 2 through 41.",
        "The main inference notebook does not read Aggregate_Other_Flow_Simple_V8.txt; it is retained as auxiliary source data only.",
        "The hierarchical option uses InverseGamma(alpha=4, beta=3 times nominal SD) for stock, flow and ratio observation noise; balance SD remains fixed.",
    ),
)


WOOD_ARCHIVED_PRIOR = ModelProfile(
    id="wood-archived-prior",
    version="1.0.0",
    name="Global Wood — archived prior implementation",
    description="Prior-only comparison reconstructed from archived prior.py files; likelihood settings are placeholders and publication provenance is unverified.",
    provenance_status="prior_rule_only_unverified",
    prior_rule=PriorRule(
        default_stock_location=None,
        default_flow_location=None,
        default_stock_location_source="mean_eligible_flow_prior",
        default_flow_location_source="mean_eligible_flow_prior",
        default_variance_multiplier=100.0,
        explicit_variance_multiplier=42.0,
        minimum_variance=0.01,
        explicit_location_transform="identity",
        observation_seeded=False,
        zero_flow_location=0.001,
        zero_flow_variance=0.001,
        missing_quantity_policy="error",
        priorvar_is_variance=False,
        aggregate_prior_policy="child_rows_only_no_automatic_allocation",
    ),
    likelihood_rule=WOOD_ELEMENTTRACKER_ARCHIVE.likelihood_rule,
    observation_noise=WOOD_ELEMENTTRACKER_ARCHIVE.observation_noise,
    ratio_noise=WOOD_ELEMENTTRACKER_ARCHIVE.ratio_noise,
    balance_noise=WOOD_ELEMENTTRACKER_ARCHIVE.balance_noise,
    topology_rule=WOOD_ELEMENTTRACKER_ARCHIVE.topology_rule,
    ratio_likelihood_enabled=True,
    notes=(
        "Default stock and flow locations both use the eligible flow-prior mean.",
        "Only the prior rule is reconstructed; inherited likelihood and noise settings are placeholders, not verified archived settings.",
        "This is an archived code comparison, not a certified published profile.",
    ),
)


_PROFILES = {
    profile.id: profile
    for profile in (
        NATIVE_BAMFA,
        ALUMINIUM_WANG_ARCHIVE,
        ALUMINIUM_ELEMENTTRACKER_ARCHIVE,
        WOOD_ELEMENTTRACKER_ARCHIVE,
        WOOD_ARCHIVED_PRIOR,
        CONSTRUCTION_AGGREGATES_2019,
    )
}


def get_profile(profile_id: str) -> ModelProfile:
    try:
        return _PROFILES[profile_id]
    except KeyError as exc:
        raise KeyError(f"Unknown ModelProfile {profile_id!r}.") from exc


def list_profiles() -> tuple[ModelProfile, ...]:
    return tuple(_PROFILES.values())
