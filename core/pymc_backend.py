"""D05B: build the resolved mass-only model, without sampling on import.

PyMC and NumPy are loaded lazily. Audit graphs use physical coordinates;
production graphs use PyMC's default transforms. Never infer with an audit graph.
"""
from dataclasses import dataclass
from collections import defaultdict
from math import isfinite
from .compiler import compile_model
from .schema import NoiseDistribution, SupportKind


@dataclass(frozen=True)
class FactorBlock:
    name: str
    kind: str  # prior, noise, likelihood, domain
    ids: tuple[str, ...]


@dataclass(frozen=True)
class BuiltModel:
    model: object
    plan: object
    factors: tuple[FactorBlock, ...]
    transformed: bool

    def physical_point(self, values, noise_values):
        """Pack a physical point into the audit graph's named value variables."""
        import numpy as np
        if self.transformed:
            raise ValueError('Use an untransformed audit graph for physical log-density checks.')
        expected_vars = set(self.plan.variable_ids)
        expected_noise = {i for b in self.factors if b.kind == 'noise' for i in b.ids}
        if set(values) != expected_vars or set(noise_values) != expected_noise:
            raise ValueError('Point must contain exactly the active variable and random SD IDs.')
        point = {}
        for b in self.factors:
            if b.kind in ('prior', 'noise'):
                source = values if b.kind == 'prior' else noise_values
                rv = self.model[b.name]
                point[self.model.rvs_to_values[rv].name] = np.asarray([source[i] for i in b.ids], dtype=float)
        return point

    def sampling_point(self, values, noise_values):
        """Pack an interior physical point into the default sampling transforms.

        This is an audit helper for the two supported prior families, not an
        initializer. Boundary points are rejected instead of clipped.
        """
        import numpy as np
        if not self.transformed:
            return self.physical_point(values, noise_values)
        expected_noise = {i for b in self.factors if b.kind == 'noise' for i in b.ids}
        if set(values) != set(self.plan.variable_ids) or set(noise_values) != expected_noise:
            raise ValueError('Point must contain exactly the active variable and random SD IDs.')
        priors = {p.variable_id:p for p in self.plan.priors}
        point = {}
        for b in self.factors:
            if b.kind not in ('prior','noise'): continue
            encoded=[]
            for i in b.ids:
                x=float(noise_values[i] if b.kind=='noise' else values[i])
                if not isfinite(x): raise ValueError(f'{i}: point must be finite.')
                if b.kind=='noise':
                    if x<=0: raise ValueError(f'{i}: SD must be positive.')
                    x=np.log(x)
                else:
                    p=priors[i]
                    if p.distribution=='truncated_normal':
                        lo,hi=p.lower_bound,p.upper_bound
                        if x<=lo or (hi is not None and x>=hi):
                            raise ValueError(f'{i}: point must be strictly inside the truncation bounds.')
                        x=np.log(x-lo) if hi is None else np.log(x-lo)-np.log(hi-x)
                encoded.append(x)
            point[self.model.rvs_to_values[self.model[b.name]].name]=np.asarray(encoded,dtype=float)
        return point

    def compile_physical_logp(self):
        """Return elementwise log-density factors, with stable IDs, no Jacobian."""
        if self.transformed:
            raise ValueError('Build with transformed=False for audit log probability.')
        import numpy as np
        fn = self.model.compile_logp(vars=[self.model[b.name] for b in self.factors], jacobian=False, sum=False)
        def evaluate(values, noise_values):
            results = fn(self.physical_point(values, noise_values))
            out = {}
            for block, raw in zip(self.factors, results, strict=True):
                arr = np.asarray(raw).reshape(-1)
                if len(arr) != len(block.ids):
                    raise RuntimeError(f'Unexpected logp shape for {block.name}.')
                for i, v in zip(block.ids, arr, strict=True):
                    out[(block.kind, i)] = float(v)
            return out
        return evaluate


def _check_supported(project, plan):
    if not plan.variable_ids:
        raise ValueError('No latent variables: a sampling model is unnecessary.')
    variables = {v.id: v for v in project.variables}
    for p in plan.priors:
        s = variables[p.variable_id].support
        # D05B implements the two audited prior families. Lognormal parameter
        # semantics must be specified explicitly before enabling that family.
        if p.distribution not in ('normal', 'truncated_normal'):
            raise NotImplementedError(f'Prior {p.id}: {p.distribution} is not implemented in D05B.')
        if p.distribution == 'normal' and (p.lower_bound is not None or p.upper_bound is not None):
            raise ValueError(f'Prior {p.id}: use a truncated Normal to apply bounds.')
        lo = p.lower_bound if p.distribution == 'truncated_normal' else None
        hi = p.upper_bound if p.distribution == 'truncated_normal' else None
        lower = s.lower_bound
        if s.kind in (SupportKind.NONNEGATIVE, SupportKind.POSITIVE):
            lower = max(0., lower if lower is not None else 0.)
        if lower is not None and (lo is None or lo < lower):
            raise ValueError(f'Prior {p.id}: lower bound does not respect variable support.')
        if s.upper_bound is not None and (hi is None or hi > s.upper_bound):
            raise ValueError(f'Prior {p.id}: upper bound does not respect variable support.')
    noises = {n.id: n for n in plan.noises}
    row_ids = [r.id for r in plan.enabled_rows]
    if len(set(row_ids)) != len(row_ids):
        raise ValueError('Enabled observation and constraint IDs must be distinct.')
    for r in plan.enabled_rows:
        if r.noise_id not in noises:
            raise ValueError(f'Row {r.id}: unresolved SD.')
        if r.distribution not in ('normal', 'truncated_normal'):
            raise NotImplementedError(f'Row {r.id}: unsupported likelihood {r.distribution}.')
        if r.distribution == 'truncated_normal' and r.observed < 0:
            raise ValueError(f'Row {r.id}: negative observation under a non-negative likelihood.')


def build_pymc_model(project, *, transformed=True):
    """Construct a model with vectorised factors and labelled outputs.

    The plan, not a case name, determines every distribution and SD. One
    inverse-gamma variable is created per *used* noise ID, including shared SDs.
    Disabled observations do not create likelihoods or random noise parameters.
    """
    plan = compile_model(project)
    _check_supported(project, plan)
    import numpy as np
    import pymc as pm
    import pytensor.tensor as pt
    rows = plan.enabled_rows
    noises = {n.id: n for n in plan.noises}
    used = tuple(dict.fromkeys(r.noise_id for r in rows))
    random_ids = tuple(i for i in used if noises[i].distribution == NoiseDistribution.INVERSE_GAMMA)
    factors = []
    coords = {'variable_id': list(plan.variable_ids)}
    if rows:
        coords['row_id'] = [r.id for r in rows]
    # Avoid mixed finite/infinite upper-bound interval transforms.
    groups = defaultdict(list)
    for j,p in enumerate(plan.priors):
        groups[(p.distribution,p.upper_bound is not None)].append(j)
    opts = {} if transformed else {'transform': None}
    with pm.Model(coords=coords) as model:
        pieces = {}
        for k,((dist, finite_upper), indices) in enumerate(groups.items()):
            ps = [plan.priors[j] for j in indices]
            ids = tuple(p.variable_id for p in ps)
            name = f'prior_{k}'
            dim = f'{name}_id'
            model.add_coord(dim, list(ids))
            kwargs = dict(mu=np.array([p.location for p in ps]), sigma=np.array([p.scale for p in ps]), dims=dim, **opts)
            if dist == 'normal':
                rv = pm.Normal(name, **kwargs)
            else:
                rv = pm.TruncatedNormal(name, lower=np.array([p.lower_bound for p in ps]), upper=np.array([p.upper_bound for p in ps]) if finite_upper else np.inf, **kwargs)
            for j,i in enumerate(indices):
                pieces[i] = rv[j]
            factors.append(FactorBlock(name,'prior',ids))
        theta = pm.Deterministic('theta', pt.stack([pieces[j] for j in range(len(pieces))]), dims='variable_id')
        noise_map = {}
        if random_ids:
            model.add_coord('noise_id', list(random_ids))
            sd = pm.InverseGamma('random_sd', alpha=np.array([noises[i].alpha for i in random_ids]), beta=np.array([noises[i].beta for i in random_ids]), dims='noise_id', **opts)
            noise_map.update({i:sd[j] for j,i in enumerate(random_ids)})
            factors.append(FactorBlock('random_sd','noise',random_ids))
        noise_map.update({i:pt.as_tensor_variable(float(noises[i].fixed_sd)) for i in used if i not in noise_map})
        # One matrix product for all affine numerators and one for ratio denominators.
        if rows:
            num = pt.dot(np.asarray([r.numerator.coefficients for r in rows]), theta) + np.asarray([r.numerator.constant for r in rows])
            ratio_indices = [j for j,r in enumerate(rows) if r.denominator is not None]
            predicted = num
            if ratio_indices:
                den_rows = [rows[j].denominator for j in ratio_indices]
                den = pt.dot(np.asarray([r.coefficients for r in den_rows]), theta) + np.asarray([r.constant for r in den_rows])
                valid = pt.neq(den, 0.)
                # A placeholder of 1 is used ONLY on invalid points, which
                # receive -inf density. No epsilon or altered valid quotient.
                quotient = num[ratio_indices] / pt.switch(valid, den, 1.)
                predicted = pt.set_subtensor(num[ratio_indices], quotient)
                pm.Potential('ratio_domain', pt.sum(pt.switch(valid, 0., -np.inf)))
            predicted = pm.Deterministic('predicted_rows', predicted, dims='row_id')
            sigmas = pt.stack([noise_map[r.noise_id] for r in rows])
            pm.Deterministic('row_sd', sigmas, dims='row_id')
            likelihood_groups = defaultdict(list)
            for j,r in enumerate(rows):
                likelihood_groups[(r.kind,r.distribution)].append(j)
            for k,((kind,dist),indices) in enumerate(likelihood_groups.items()):
                name=f'likelihood_{k}'
                ids=tuple(rows[j].id for j in indices)
                dim=f'{name}_id'; model.add_coord(dim,list(ids))
                kw=dict(mu=predicted[indices], sigma=sigmas[indices], observed=np.asarray([rows[j].observed for j in indices]), dims=dim)
                if dist=='normal': pm.Normal(name,**kw)
                else: pm.TruncatedNormal(name,lower=0.,**kw)
                factors.append(FactorBlock(name,'likelihood',ids))
            if ratio_indices:
                factors.append(FactorBlock('ratio_domain','domain',('ratio_domain',)))
    return BuiltModel(model,plan,tuple(factors),transformed)


def sample_model(built, config, *, progressbar=True, callback=None):
    """Run NUTS explicitly; return backend-native InferenceData (no UI/archive)."""
    if not built.transformed:
        raise ValueError('Audit graphs are not sampling models.')
    if config.backend != 'pymc' or config.sampler.lower() != 'nuts':
        raise ValueError('D05B supports PyMC NUTS only.')
    for name,minimum in [('chains',1),('draws_per_chain',1),('tune_per_chain',0)]:
        v=getattr(config,name)
        if type(v) is not int or v<minimum: raise ValueError(f'Invalid {name}.')
    if not isfinite(config.target_accept) or not 0 < config.target_accept < 1:
        raise ValueError('target_accept must lie between 0 and 1.')
    if config.cores is not None and (type(config.cores) is not int or not 1<=config.cores<=config.chains):
        raise ValueError('cores must be between 1 and chains.')
    if config.max_treedepth is not None and (type(config.max_treedepth) is not int or config.max_treedepth<1):
        raise ValueError('Invalid max_treedepth.')
    import pymc as pm
    if config.backend_version is not None and config.backend_version != pm.__version__:
        raise ValueError('SamplingConfig backend version does not match installed PyMC.')
    with built.model:
        kwargs={'target_accept':config.target_accept}
        if config.max_treedepth is not None: kwargs['max_treedepth']=config.max_treedepth
        step=pm.NUTS(**kwargs)
        return pm.sample(draws=config.draws_per_chain,tune=config.tune_per_chain,chains=config.chains,
                         cores=config.cores or 1,random_seed=config.seed,step=step,
                         return_inferencedata=True,progressbar=progressbar, **({'callback':callback} if callback is not None else {}))
