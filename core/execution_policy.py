"""Server-controlled execution limits. Project uploads cannot enable research mode."""
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Limits:
    research: bool
    latent: int
    rows: int
    chains: int
    cores: int
    iterations: int
    timeout: int


def execution_limits():
    # Only the explicit local launcher sets this environment variable. Never
    # derive execution mode from a project, widget or sampling metadata.
    if os.environ.get('BAMFA_EXECUTION_MODE') == 'local-research':
        return Limits(True, 512, 1500, 4, min(4, os.cpu_count() or 1), 10000, 7200)
    return Limits(False, 80, 300, 4, 1, 1000, 300)


def worker_timeout(config, limits):
    if not limits.research:
        return limits.timeout
    value = config.metadata.get('worker_timeout_seconds', 1800)
    if type(value) is not int or not 300 <= value <= limits.timeout:
        raise ValueError('Local worker timeout must be an integer from 300 to 7200 seconds.')
    return value


def estimated_array_bytes(plan, config):
    # Conservative planning estimate: latent prior blocks + theta, noise,
    # predictions, row scales, predictive samples and sampler statistics.
    # This is not an RSS bound, and archive limits still apply independently.
    return 8 * config.chains * config.draws_per_chain * (2*len(plan.variable_ids) + 4*len(plan.enabled_rows) + 64)


LOCAL_ARRAY_BUDGET = 64 * 1024 * 1024
