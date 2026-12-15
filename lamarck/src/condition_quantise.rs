//! Per-run quantisation of new or changed IF conditions (issue #320).
//!
//! The factor list, the `grid-v1` scheme, factor validation, grid rounding,
//! condition terms and the normalised form are neat-core's shared convention
//! (`neat_core::condition_quantise`, since v0.44.1; NEAT-AI-Forests keeps the
//! same list and scheme). Lamarck keeps only policy: the seeded draw and its
//! salt, the changed-condition decision, snapping and neighbour moves, the
//! frozen skip and the tags.
//!
//! Each run draws one **factor** from [`FACTORS`], or takes an explicit
//! override. A new or changed IF condition is snapped onto the zero-anchored
//! grid `k * factor` after being put in its canonical positively normalised
//! form. Each term's effective coefficient is its weight, times the bias for a
//! constant neuron (a zero-bias constant activates to 0, so its term is 0 and
//! its weight is left alone). The scale is the largest absolute coefficient of
//! the non-constant terms; constant (threshold) terms are divided by it but
//! stay on the absolute grid `k * factor` at any size, so `x > 3.75` is on the
//! 0.05 grid. Only a condition with no non-constant term takes its scale from
//! the constants. Dividing by a positive scale never flips the predicate's
//! sign, so the result is the same predicate at a representable resolution.
//! Positive rescaling alone is not a change.
//!
//! A mutation smaller than half a grid step would round straight back to the
//! incumbent condition and be sterilised, so when the rounded candidate equals
//! the rounded incumbent each moved term except the scale term steps one grid
//! value in the direction of its change (a neighbour move). The scale term
//! stays exactly ±1 and other non-constant terms never pass magnitude 1, so a
//! factor whose reciprocal is not an integer still yields an on-grid condition.
//!
//! Nothing is frozen: quantisation constrains the resolution of a proposed
//! condition, not its ability to evolve. A condition with any frozen condition
//! synapse is left exactly as it is, preserving the frozen contract. A frozen
//! IF neuron alone does not block it: weights of unfrozen synapses are not
//! frozen values.
//! Terms that round to zero get weight `0.0`; the finaliser's zero-weight
//! compaction prunes them later. A term on frozen structure (a synapse into or
//! out of a frozen neuron) is never zeroed, because compaction would then
//! remove a frozen synapse and the candidate would be refused: it keeps the
//! smallest non-zero grid value of its sign instead.
//!
//! Provenance is a neuron tag [`QUANTISE_TAG`] with value
//! `factor=..,scheme=grid-v1,source=drawn|set,seed=..,[unquantised=true,]corpus=..,
//! originCorpus=..,mutation=..,experiment=..,origin=..`. `unquantised=true`
//! marks an accepted changed condition that was left as built (a frozen
//! condition synapse) and so is not on the factor's grid. The Forests tag
//! [`FORESTS_QUANTISE_TAG`] is never modified; it is recorded in `origin`.

use crate::neutral_prune::FrozenEdges;
use crate::tags::CreatureMeta;
use neat_core::{CreatureExport, NeuronExport, SynapseExport};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

// neat-core's shared quantisation convention (issue #326).
pub use neat_core::{
    CONDITION_QUANTISE_FACTORS as FACTORS, CONDITION_QUANTISE_SCHEME as SCHEME, condition_terms,
    normalised_condition, on_condition_grid as on_grid, round_to_condition_grid as round_to_grid,
    validate_condition_factor as validate_factor,
};
/// Neuron tag written by Lamarck.
pub const QUANTISE_TAG: &str = "lamarck-quantise-factor";
/// Neuron tag written by NEAT-AI-Forests (never modified here).
pub const FORESTS_QUANTISE_TAG: &str = "forests-quantise-factor";

const SALT: u64 = 0x9E37_79B9_7F4A_7C15;
const REL_EPS: f64 = 1e-12;

/// Where the factor came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FactorSource {
    /// Drawn from [`FACTORS`] by the run seed.
    Drawn,
    /// Set explicitly by the operator.
    Set,
}

impl FactorSource {
    /// Tag label (`drawn` / `set`).
    pub fn label(self) -> &'static str {
        match self {
            Self::Drawn => "drawn",
            Self::Set => "set",
        }
    }
}

/// The run's quantisation factor and its source.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantisePolicy {
    /// Grid step.
    pub factor: f64,
    /// Drawn or set.
    pub source: FactorSource,
}

impl QuantisePolicy {
    /// An explicit factor (no validation; see [`validate_factor`]).
    pub fn set(factor: f64) -> Self {
        Self {
            factor,
            source: FactorSource::Set,
        }
    }

    /// Run-level tag value.
    pub fn run_tag(&self, seed: u64) -> String {
        format!(
            "factor={},scheme={SCHEME},source={},seed={seed}",
            self.factor,
            self.source.label()
        )
    }
}

/// Resolve the run policy. The draw is always taken so an override shifts nothing.
pub fn resolve(override_factor: Option<f64>, seed: u64) -> Result<QuantisePolicy, String> {
    let mut rng = StdRng::seed_from_u64(seed ^ SALT);
    let drawn = FACTORS[rng.random_range(0..FACTORS.len())];
    match override_factor {
        Some(f) => {
            validate_factor(f).map_err(|e| format!("--quantise-factor: {e}"))?;
            Ok(QuantisePolicy::set(f))
        }
        None => Ok(QuantisePolicy {
            factor: drawn,
            source: FactorSource::Drawn,
        }),
    }
}

/// True for an IF neuron.
pub fn is_if(n: &NeuronExport) -> bool {
    n.squash.as_deref() == Some("IF")
}

fn find<'a>(c: &'a CreatureExport, uuid: &str) -> Option<&'a NeuronExport> {
    c.neurons.iter().find(|n| n.uuid == uuid)
}

/// One pass over a creature: neurons by uuid and condition synapses grouped
/// by target, so per-condition lookups are not linear scans.
struct Index<'a> {
    neurons: HashMap<&'a str, &'a NeuronExport>,
    conditions: HashMap<&'a str, Vec<usize>>,
}

impl<'a> Index<'a> {
    fn new(c: &'a CreatureExport) -> Self {
        let neurons = c.neurons.iter().map(|n| (n.uuid.as_str(), n)).collect();
        let mut conditions: HashMap<&'a str, Vec<usize>> = HashMap::new();
        for (i, s) in c.synapses.iter().enumerate() {
            if s.synapse_type.as_deref() == Some("condition") {
                conditions.entry(s.to_uuid.as_str()).or_default().push(i);
            }
        }
        Self {
            neurons,
            conditions,
        }
    }

    /// The bias of a constant neuron whose term counts as `weight * bias`. It
    /// must match core's constant rule (a `constant` neuron with a finite bias).
    fn const_bias(&self, from: &str) -> Option<f64> {
        let n = self.neurons.get(from)?;
        (n.neuron_type == "constant" && n.bias.is_finite()).then_some(n.bias)
    }

    fn idx(&self, uuid: &str) -> &[usize] {
        self.conditions.get(uuid).map(Vec::as_slice).unwrap_or(&[])
    }

    /// A small creature holding only the IF neuron `uuid`, the neurons its
    /// condition synapses read from and those synapses. Core's helpers scan
    /// the whole creature they are given, so they get this view to stay linear
    /// in the condition's size.
    fn view(&self, c: &CreatureExport, uuid: &str) -> CreatureExport {
        let synapses: Vec<SynapseExport> = self
            .idx(uuid)
            .iter()
            .map(|&i| c.synapses[i].clone())
            .collect();
        let mut seen: HashSet<&str> = HashSet::new();
        let mut neurons = Vec::new();
        let wanted = std::iter::once(uuid).chain(synapses.iter().map(|s| s.from_uuid.as_str()));
        for u in wanted {
            if let Some(n) = self.neurons.get(u)
                && seen.insert(u)
            {
                neurons.push((*n).clone());
            }
        }
        CreatureExport {
            input: c.input,
            output: c.output,
            neurons,
            synapses,
            semantic_version: None,
            forward_only: c.forward_only,
            memetic: None,
        }
    }

    fn terms_of(&self, view: &CreatureExport, uuid: &str) -> Vec<Term> {
        neat_core::condition_terms(view, uuid)
            .into_iter()
            .map(|(from, coef)| Term {
                coef,
                bias: self.const_bias(&from),
            })
            .collect()
    }

    /// The terms and the normalised condition, from one view (`None` when not
    /// an IF or degenerate).
    fn condition(&self, c: &CreatureExport, uuid: &str) -> Option<Condition> {
        let view = self.view(c, uuid);
        let normalised = neat_core::normalised_condition(&view, uuid)?;
        Some((self.terms_of(&view, uuid), normalised))
    }

    fn normalised(&self, c: &CreatureExport, uuid: &str) -> Option<Vec<(String, f64)>> {
        neat_core::normalised_condition(&self.view(c, uuid), uuid)
    }
}

/// A condition's terms beside its normalised `(from, coefficient)` form.
type Condition = (Vec<Term>, Vec<(String, f64)>);

/// One condition term: its effective coefficient and, for a constant neuron, its bias.
struct Term {
    /// `weight * bias` for a constant neuron (0 for a zero bias), else the weight.
    coef: f64,
    bias: Option<f64>,
}

impl Term {
    fn is_const(&self) -> bool {
        self.bias.is_some()
    }

    /// A zero-bias constant: it adds nothing to the condition sum.
    fn is_dead(&self) -> bool {
        self.bias == Some(0.0)
    }
}

/// True when core took the scale from all terms because no non-constant term
/// has a non-zero finite coefficient (only then are threshold terms clamped
/// like the rest rather than kept on the absolute grid). Only meaningful when
/// `normalised_condition` returned `Some`.
fn thresholds_set_scale(terms: &[Term]) -> bool {
    !terms
        .iter()
        .any(|t| !t.is_const() && t.coef.is_finite() && t.coef != 0.0)
}

/// True when `v` (a normalised coefficient, so `|v| <= 1`) is a grid value:
/// a multiple of `factor` or exactly ±1 (the scale term).
fn grid_value(v: f64, factor: f64) -> bool {
    on_grid(v, factor) || (v.abs() - 1.0).abs() <= 1e-9
}

/// Nearest grid value to a normalised coefficient: multiples of `factor`
/// within `[-1, 1]` plus ±1, so a factor whose reciprocal is not an integer
/// never pushes a term past magnitude 1.
fn snap(v: f64, factor: f64) -> f64 {
    let mut r = round_to_grid(v, factor);
    if r.abs() > 1.0 + 1e-9 {
        r -= factor * r.signum();
    }
    if (1.0 - v.abs()) < (v.abs() - r.abs()).abs() {
        v.signum()
    } else {
        r
    }
}

/// The next grid value from `q` in direction `dir` (`None` past magnitude 1).
fn neighbour(q: f64, dir: f64, factor: f64) -> Option<f64> {
    if dir < 0.0 {
        return neighbour(-q, 1.0, factor).map(|v| -v);
    }
    if q >= 1.0 - 1e-9 {
        return None;
    }
    let next = ((q / factor + 1e-9).floor() + 1.0) * factor;
    Some(if next > 1.0 + 1e-9 {
        1.0
    } else {
        round_to_grid(next, factor)
    })
}

/// True when every normalised coefficient is a grid value: a multiple of
/// `factor` or ±1 for a clamped term, a multiple of `factor` for a threshold.
pub fn condition_on_grid(c: &CreatureExport, uuid: &str, factor: f64) -> bool {
    let index = Index::new(c);
    let Some((terms, cn)) = index.condition(c, uuid) else {
        return false;
    };
    let in_scale = thresholds_set_scale(&terms);
    terms.iter().zip(&cn).all(|(t, (_, v))| {
        let v = *v;
        if t.is_const() && !in_scale {
            on_grid(v, factor)
        } else {
            grid_value(v, factor)
        }
    })
}

/// Snap a threshold (constant) term: the absolute grid, no clamp.
fn snap_absolute(v: f64, factor: f64) -> f64 {
    round_to_grid(v, factor)
}

/// The next absolute grid value from `q` in direction `dir`.
fn neighbour_absolute(q: f64, dir: f64, factor: f64) -> f64 {
    round_to_grid(q + dir.signum() * factor, factor)
}

fn to_map(terms: &[(String, f64)]) -> BTreeMap<String, f64> {
    let mut m = BTreeMap::new();
    for (k, v) in terms {
        *m.entry(k.clone()).or_insert(0.0) += v;
    }
    m
}

fn maps_differ(a: &BTreeMap<String, f64>, b: &BTreeMap<String, f64>, tol: f64) -> bool {
    a.keys().chain(b.keys()).any(|k| {
        let (x, y) = (*a.get(k).unwrap_or(&0.0), *b.get(k).unwrap_or(&0.0));
        (x - y).abs() > tol * 1.0_f64.max(x.abs()).max(y.abs())
    })
}

/// The normalised conditions and raw condition weights of every IF neuron in
/// one creature. The finaliser builds this once for its incumbent.
#[derive(Debug, Clone, Default)]
pub struct IncumbentConditions {
    normalised: HashMap<String, BTreeMap<String, f64>>,
    raw: HashMap<String, Vec<(String, f64)>>,
}

impl IncumbentConditions {
    /// Index `c` once.
    pub fn new(c: &CreatureExport) -> Self {
        let index = Index::new(c);
        let mut out = Self::default();
        for n in c.neurons.iter().filter(|n| is_if(n)) {
            if let Some(t) = index.normalised(c, &n.uuid) {
                out.normalised.insert(n.uuid.clone(), to_map(&t));
                let raw = index
                    .idx(&n.uuid)
                    .iter()
                    .map(|&i| (c.synapses[i].from_uuid.clone(), c.synapses[i].weight))
                    .collect();
                out.raw.insert(n.uuid.clone(), raw);
            }
        }
        out
    }
}

fn changed_with(
    previous: &IncumbentConditions,
    current: &CreatureExport,
    index: &Index<'_>,
) -> Vec<String> {
    let mut out = Vec::new();
    for n in current.neurons.iter().filter(|n| is_if(n)) {
        let Some(now) = index.normalised(current, &n.uuid) else {
            continue;
        };
        let changed = match previous.normalised.get(&n.uuid) {
            None => true,
            Some(before) => maps_differ(&to_map(&now), before, REL_EPS),
        };
        if changed {
            out.push(n.uuid.clone());
        }
    }
    out
}

/// UUIDs of IF neurons in `current` whose normalised condition is new or differs from `previous`.
pub fn changed_conditions(previous: &CreatureExport, current: &CreatureExport) -> Vec<String> {
    changed_with(
        &IncumbentConditions::new(previous),
        current,
        &Index::new(current),
    )
}

/// A quantised creature and the neurons whose conditions were rewritten.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantiseOutcome {
    /// The rewritten creature.
    pub creature: CreatureExport,
    /// UUIDs of IF neurons whose condition weights changed.
    pub quantised: Vec<String>,
}

/// Snap new or changed conditions in `candidate` onto the grid (`None` when nothing changed).
pub fn quantise_conditions(
    incumbent: &CreatureExport,
    candidate: &CreatureExport,
    factor: f64,
    frozen: &FrozenEdges,
) -> Option<QuantiseOutcome> {
    quantise_against(
        &IncumbentConditions::new(incumbent),
        candidate,
        factor,
        frozen,
    )
}

/// [`quantise_conditions`] against a pre-indexed incumbent. Linear in the
/// candidate's size; a candidate with no changed condition is not cloned.
pub fn quantise_against(
    incumbent: &IncumbentConditions,
    candidate: &CreatureExport,
    factor: f64,
    frozen: &FrozenEdges,
) -> Option<QuantiseOutcome> {
    let index = Index::new(candidate);
    let changed = changed_with(incumbent, candidate, &index);
    if changed.is_empty() {
        return None;
    }
    let mut creature = candidate.clone();
    let mut quantised = Vec::new();
    for uuid in changed {
        let idx = index.idx(&uuid);
        if idx.iter().any(|&i| {
            let s = &candidate.synapses[i];
            frozen.is_frozen_synapse(&s.from_uuid, &s.to_uuid, &s.synapse_type)
        }) {
            continue;
        }
        let Some((terms, cn)) = index.condition(candidate, &uuid) else {
            continue;
        };
        let in_scale = thresholds_set_scale(&terms);
        // A threshold stays on the absolute grid; every other term is clamped.
        let absolute: Vec<bool> = terms.iter().map(|t| t.is_const() && !in_scale).collect();
        // The scale term is the first clamped term at magnitude 1; it stays exactly ±1.
        let scale_at = cn
            .iter()
            .enumerate()
            .position(|(j, (_, v))| !absolute[j] && (v.abs() - 1.0).abs() <= REL_EPS);
        let snap_term = |j: usize, v: f64| {
            if Some(j) == scale_at {
                v.signum()
            } else if absolute[j] {
                snap_absolute(v, factor)
            } else {
                snap(v, factor)
            }
        };
        let mut q: Vec<f64> = cn
            .iter()
            .enumerate()
            .map(|(j, (_, v))| snap_term(j, *v))
            .collect();
        let q_map = |q: &[f64]| {
            to_map(
                &cn.iter()
                    .zip(q)
                    .map(|((k, _), v)| (k.clone(), *v))
                    .collect::<Vec<_>>(),
            )
        };

        let mut keep_incumbent = false;
        if let Some(inc_map) = incumbent.normalised.get(&uuid) {
            // A key's incumbent term is snapped like its candidate term.
            let inc_q: BTreeMap<String, f64> = inc_map
                .iter()
                .map(|(k, v)| {
                    let abs = cn
                        .iter()
                        .position(|(ck, _)| ck == k)
                        .is_some_and(|j| absolute[j]);
                    (
                        k.clone(),
                        if abs {
                            snap_absolute(*v, factor)
                        } else {
                            snap(*v, factor)
                        },
                    )
                })
                .collect();
            if !maps_differ(&q_map(&q), &inc_q, 1e-9) {
                // A sub-step mutation rounded back: step each moved term
                // (except the scale term) one grid value its way.
                let cn_map = to_map(&cn);
                for (j, ((k, _), qv)) in cn.iter().zip(q.iter_mut()).enumerate() {
                    if Some(j) == scale_at {
                        continue;
                    }
                    let d = cn_map.get(k).unwrap_or(&0.0) - inc_map.get(k).unwrap_or(&0.0);
                    if d.abs() <= REL_EPS {
                        continue;
                    }
                    if absolute[j] {
                        *qv = neighbour_absolute(*qv, d, factor);
                    } else if let Some(next) = neighbour(*qv, d.signum(), factor) {
                        *qv = next;
                    }
                }
            }
            // Guard frozen structure against a new exact zero (see module docs).
            guard_zeros(&mut q, &cn, idx, candidate, frozen, factor, &terms);
            // Nothing moved off the incumbent's own condition: keep its exact
            // weights so a pure rescale is never emitted as a new candidate.
            keep_incumbent = !maps_differ(&q_map(&q), inc_map, 1e-9);
        } else {
            guard_zeros(&mut q, &cn, idx, candidate, frozen, factor, &terms);
        }

        let inc_raw: Option<HashMap<&str, f64>> = keep_incumbent
            .then(|| incumbent.raw.get(&uuid))
            .flatten()
            .map(|r| r.iter().map(|(k, w)| (k.as_str(), *w)).collect())
            .filter(|m: &HashMap<&str, f64>| {
                m.len() == idx.len()
                    && idx
                        .iter()
                        .all(|&i| m.contains_key(candidate.synapses[i].from_uuid.as_str()))
            });

        let mut any = false;
        for (j, (&i, qv)) in idx.iter().zip(&q).enumerate() {
            // A zero-bias constant takes no part in the predicate: leave its weight.
            if terms[j].is_dead() {
                continue;
            }
            let from = candidate.synapses[i].from_uuid.as_str();
            let w = if let Some(m) = &inc_raw {
                m[from]
            } else if *qv == 0.0 {
                0.0
            } else {
                match terms[j].bias {
                    Some(b) => qv / b,
                    None => *qv,
                }
            };
            if w != creature.synapses[i].weight {
                any = true;
                creature.synapses[i].weight = w;
            }
        }
        if any {
            quantised.push(uuid);
        }
    }
    (!quantised.is_empty()).then_some(QuantiseOutcome {
        creature,
        quantised,
    })
}

/// A term that rounded to zero but sits on frozen structure keeps the
/// smallest non-zero grid value of its sign: an exact zero would be compacted
/// away and the candidate refused for removing a frozen synapse.
fn guard_zeros(
    q: &mut [f64],
    cn: &[(String, f64)],
    idx: &[usize],
    candidate: &CreatureExport,
    frozen: &FrozenEdges,
    factor: f64,
    terms: &[Term],
) {
    for (j, qv) in q.iter_mut().enumerate() {
        let s = &candidate.synapses[idx[j]];
        if *qv == 0.0
            && cn[j].1 != 0.0
            && !terms[j].is_dead()
            && frozen.blocks(&s.from_uuid, &s.to_uuid, &s.synapse_type)
        {
            *qv = cn[j].1.signum() * factor;
        }
    }
}

/// Context for [`stamp_conditions`].
pub struct ConditionStamp<'a> {
    /// The run policy.
    pub policy: QuantisePolicy,
    /// The run seed.
    pub seed: u64,
    /// Corpus name.
    pub corpus: &'a str,
    /// Mutation description.
    pub mutation: &'a str,
    /// Experiment index.
    pub experiment: usize,
}

fn tag_value<'a>(meta: &'a CreatureMeta, uuid: &str, name: &str) -> Option<&'a str> {
    meta.neuron_tags
        .get(uuid)?
        .iter()
        .find(|t| t.name == name)
        .map(|t| t.value.as_str())
}

fn field<'a>(value: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("{key}=");
    if key == "origin" {
        return value
            .find(",origin=")
            .map(|i| &value[i + ",origin=".len()..]);
    }
    value.split(',').find_map(|p| p.strip_prefix(pat.as_str()))
}

/// Tag new or changed IF conditions with provenance and drop stale tags.
pub fn stamp_conditions(
    meta: &mut CreatureMeta,
    previous: &CreatureExport,
    current: &CreatureExport,
    stamp: &ConditionStamp<'_>,
) {
    let run = stamp.policy.run_tag(stamp.seed);
    let mutation = stamp.mutation.replace(',', ";");
    for uuid in changed_conditions(previous, current) {
        // A changed condition left as built (for example a frozen condition
        // synapse) is not on the run grid: its tag says so rather than
        // claiming the factor, and keeps the lineage.
        let unquantised = if condition_on_grid(current, &uuid, stamp.policy.factor) {
            ""
        } else {
            "unquantised=true,"
        };
        let (origin_corpus, origin) = match tag_value(meta, &uuid, QUANTISE_TAG) {
            Some(old) => (
                field(old, "originCorpus")
                    .unwrap_or(stamp.corpus)
                    .to_string(),
                field(old, "origin").unwrap_or("untagged").to_string(),
            ),
            None => {
                if let Some(f) = tag_value(meta, &uuid, FORESTS_QUANTISE_TAG) {
                    let c = field(f, "corpus").unwrap_or("unknown").replace(',', ";");
                    (c, format!("forests({})", f.replace(',', ";")))
                } else if find(previous, &uuid).is_none() {
                    (stamp.corpus.to_string(), "lamarck-new".to_string())
                } else {
                    ("unknown".to_string(), "untagged".to_string())
                }
            }
        };
        let value = format!(
            "{run},{unquantised}corpus={},originCorpus={origin_corpus},mutation={mutation},experiment={},origin={origin}",
            stamp.corpus, stamp.experiment
        );
        meta.upsert_neuron(&uuid, QUANTISE_TAG, value);
    }
    for n in current.neurons.iter().filter(|n| !is_if(n)) {
        if let Some(tags) = meta.neuron_tags.get_mut(&n.uuid) {
            tags.retain(|t| t.name != QUANTISE_TAG);
        }
    }
    meta.upsert(QUANTISE_TAG, run);
}

#[cfg(test)]
mod tests {
    use super::*;
    use neat_core::parse_creature_json;

    /// IF neuron `h` with condition terms on input-0 and constant `c1` (bias 1.0).
    fn fixture(w0: f64, wc: f64, pos: f64, h_bias: f64, h_squash: &str) -> CreatureExport {
        let text = format!(
            r#"{{"semanticVersion":"4.0.0","forwardOnly":true,"input":2,"output":1,
            "neurons":[
              {{"type":"constant","uuid":"c1","bias":1.0}},
              {{"type":"hidden","uuid":"h","bias":{h_bias},"squash":"{h_squash}"}},
              {{"type":"output","uuid":"o","bias":0.0,"squash":"IDENTITY"}}],
            "synapses":[
              {{"fromUUID":"input-0","toUUID":"h","weight":{w0},"type":"condition"}},
              {{"fromUUID":"c1","toUUID":"h","weight":{wc},"type":"condition"}},
              {{"fromUUID":"input-1","toUUID":"h","weight":{pos},"type":"positive"}},
              {{"fromUUID":"h","toUUID":"o","weight":1.0}}]}}"#
        );
        parse_creature_json(&text).unwrap()
    }

    /// IF neuron `h` with the given condition synapses (`(from, weight)`) and
    /// constant neurons (`(uuid, bias)`); no branch synapses.
    fn custom(conds: &[(&str, f64)], consts: &[(&str, f64)]) -> CreatureExport {
        let neurons: Vec<String> = consts
            .iter()
            .map(|(u, b)| format!(r#"{{"type":"constant","uuid":"{u}","bias":{b}}}"#))
            .chain([
                r#"{"type":"hidden","uuid":"h","bias":0.0,"squash":"IF"}"#.to_string(),
                r#"{"type":"output","uuid":"o","bias":0.0,"squash":"IDENTITY"}"#.to_string(),
            ])
            .collect();
        let synapses: Vec<String> = conds
            .iter()
            .map(|(f, w)| {
                format!(r#"{{"fromUUID":"{f}","toUUID":"h","weight":{w},"type":"condition"}}"#)
            })
            .chain([r#"{"fromUUID":"h","toUUID":"o","weight":1.0}"#.to_string()])
            .collect();
        parse_creature_json(&format!(
            r#"{{"semanticVersion":"4.0.0","forwardOnly":true,"input":3,"output":1,
            "neurons":[{}],"synapses":[{}]}}"#,
            neurons.join(","),
            synapses.join(",")
        ))
        .unwrap()
    }

    /// Two input terms and no constant (every coefficient is clamped to ±1).
    fn two(w0: f64, w1: f64) -> CreatureExport {
        custom(&[("input-0", w0), ("input-1", w1)], &[])
    }

    fn cond(w0: f64, wc: f64) -> CreatureExport {
        fixture(w0, wc, 0.5, 0.0, "IF")
    }

    fn w(c: &CreatureExport, from: &str) -> f64 {
        c.synapses
            .iter()
            .find(|s| {
                s.from_uuid == from
                    && s.to_uuid == "h"
                    && s.synapse_type.as_deref() == Some("condition")
            })
            .unwrap()
            .weight
    }

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn resolve_is_deterministic_and_covers_all_factors() {
        assert_eq!(resolve(None, 7).unwrap(), resolve(None, 7).unwrap());
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..200 {
            let p = resolve(None, seed).unwrap();
            assert!(FACTORS.contains(&p.factor));
            assert_eq!(p.source, FactorSource::Drawn);
            seen.insert((p.factor * 1000.0) as i64);
        }
        assert_eq!(seen.len(), 4);
        let p = resolve(Some(0.2), 7).unwrap();
        assert_eq!(p, QuantisePolicy::set(0.2));
        for bad in [0.0, -1.0, f64::NAN, 1.5] {
            assert!(validate_factor(bad).is_err());
            assert!(
                resolve(Some(bad), 1)
                    .unwrap_err()
                    .contains("--quantise-factor")
            );
        }
        assert_eq!(
            QuantisePolicy::set(0.05).run_tag(7),
            "factor=0.05,scheme=grid-v1,source=set,seed=7"
        );
    }

    // Pins seed -> drawn factor as shipped before the move to neat-core's helpers (issue #326).
    #[test]
    fn resolve_draws_pinned_factors_for_fixed_seeds() {
        const CASES: [(u64, f64); 8] = [
            (0, 0.025),
            (1, 0.025),
            (2, 0.01),
            (3, 0.1),
            (7, 0.01),
            (42, 0.01),
            (12345, 0.05),
            (u64::MAX, 0.025),
        ];
        for (seed, factor) in CASES {
            assert_eq!(
                resolve(None, seed).unwrap(),
                QuantisePolicy {
                    factor,
                    source: FactorSource::Drawn
                },
                "seed {seed}"
            );
        }
    }

    #[test]
    fn legacy_off_grid_condition_is_quantised() {
        let inc = cond(0.83, -0.30);
        let cand = cond(0.83, -0.3127);
        let out = quantise_conditions(&inc, &cand, 0.05, &FrozenEdges::default()).unwrap();
        assert_eq!(out.quantised, vec!["h".to_string()]);
        assert!(approx(w(&out.creature, "input-0"), 1.0));
        assert!(approx(w(&out.creature, "c1"), -0.4));
        assert!(condition_on_grid(&out.creature, "h", 0.05));
        // branch weight untouched
        assert_eq!(out.creature.synapses[2].weight, 0.5);
    }

    #[test]
    fn neighbour_move_and_other_factor() {
        let inc = cond(1.0, -0.35);
        let cand = cond(1.0, -0.36);
        let a = quantise_conditions(&inc, &cand, 0.05, &FrozenEdges::default()).unwrap();
        assert!(approx(w(&a.creature, "c1"), -0.40));
        assert!(approx(w(&a.creature, "input-0"), 1.0));
        // Under 0.01 the nudge is already on the grid: kept as -0.36, nothing rewritten.
        assert!(quantise_conditions(&inc, &cand, 0.01, &FrozenEdges::default()).is_none());
        assert!(condition_on_grid(&cand, "h", 0.01));
        assert!(approx(w(&cand, "c1"), -0.36));
    }

    #[test]
    fn predicate_untouched_changes_are_ignored() {
        let inc = cond(1.0, -0.35);
        let f = FrozenEdges::default();
        assert!(
            quantise_conditions(&inc, &fixture(1.0, -0.35, 0.77, 0.0, "IF"), 0.05, &f).is_none()
        );
        assert!(
            quantise_conditions(&inc, &fixture(1.0, -0.35, 0.5, 0.31, "IF"), 0.05, &f).is_none()
        );
        let inc2 = cond(0.83, -0.3127);
        let scaled = cond(1.66, -0.6254);
        assert!(changed_conditions(&inc2, &scaled).is_empty());
        assert!(quantise_conditions(&inc2, &scaled, 0.05, &f).is_none());
    }

    #[test]
    fn frozen_condition_synapse_is_left_alone() {
        let text = r#"{"neurons":[{"uuid":"h","frozen":false}],"synapses":[{"fromUUID":"c1","toUUID":"h","type":"condition","frozen":true}]}"#;
        let frozen = FrozenEdges::from_creature_json(text);
        let out = quantise_conditions(&cond(0.83, -0.30), &cond(0.83, -0.3127), 0.05, &frozen);
        assert!(out.is_none());
    }

    #[test]
    fn frozen_neuron_alone_does_not_block_quantisation() {
        let fz = FrozenEdges::from_creature_json(r#"{"neurons":[{"uuid":"h","frozen":true}]}"#);
        let out = quantise_conditions(&cond(0.83, -0.30), &cond(0.83, -0.3127), 0.05, &fz).unwrap();
        assert!(approx(w(&out.creature, "c1"), -0.4));
    }

    #[test]
    fn nudge_never_pushes_a_coefficient_past_one() {
        let inc = two(1.0, 0.99);
        let cand = two(1.0, 0.995);
        let out = quantise_conditions(&inc, &cand, 0.05, &FrozenEdges::default()).unwrap();
        assert!(condition_on_grid(&out.creature, "h", 0.05));
        assert!(approx(w(&out.creature, "input-0"), 1.0));
        assert!(approx(w(&out.creature, "input-1"), 1.0));
        assert!(out.creature.synapses.iter().all(|s| s.weight.abs() <= 1.0));
    }

    #[test]
    fn existing_quantised_condition_can_evolve_to_a_different_factor() {
        let inc = cond(1.0, -0.35);
        assert!(condition_on_grid(&inc, "h", 0.05));
        let cand = cond(1.0, -0.333);
        let out = quantise_conditions(&inc, &cand, 0.025, &FrozenEdges::default()).unwrap();
        assert!(approx(w(&out.creature, "input-0"), 1.0));
        assert!(approx(w(&out.creature, "c1"), -0.325));
        assert!(condition_on_grid(&out.creature, "h", 0.025));
        assert!(!condition_on_grid(&out.creature, "h", 0.05));
    }

    #[test]
    fn predicate_parity_away_from_boundary() {
        let inc = cond(0.83, -0.30);
        let cand = cond(0.83, -0.3127);
        let q = quantise_conditions(&inc, &cand, 0.05, &FrozenEdges::default())
            .unwrap()
            .creature;
        let sum = |c: &CreatureExport, x: f64| w(c, "input-0") * x + w(c, "c1") * 1.0;
        // boundary near x = 0.377 (before) / 0.4 (after)
        for x in [0.0, 0.1, 0.2, 0.6, 1.0, 5.0] {
            assert_eq!(sum(&cand, x) > 0.0, sum(&q, x) > 0.0, "x={x}");
        }
    }

    #[test]
    fn term_rounding_to_zero_gets_zero_weight() {
        let cand = cond(1.0, 0.004);
        let inc = cond(1.0, 0.5);
        let out = quantise_conditions(&inc, &cand, 0.05, &FrozenEdges::default()).unwrap();
        assert_eq!(w(&out.creature, "c1"), 0.0);
        assert!(approx(w(&out.creature, "input-0"), 1.0));
    }

    fn stamp<'a>(factor: f64, corpus: &'a str) -> ConditionStamp<'a> {
        ConditionStamp {
            policy: QuantisePolicy::set(factor),
            seed: 7,
            corpus,
            mutation: "a,b",
            experiment: 3,
        }
    }

    #[test]
    fn stamping_preserves_origin_and_cleans_up() {
        let prev = cond(1.0, -0.35);
        let cur = cond(1.0, -0.40);
        let mut meta = CreatureMeta::default();
        meta.upsert_neuron("h", FORESTS_QUANTISE_TAG, "factor=0.05,x=1");
        stamp_conditions(&mut meta, &prev, &cur, &stamp(0.05, "c1"));
        let v = tag_value(&meta, "h", QUANTISE_TAG).unwrap().to_string();
        assert_eq!(
            v,
            "factor=0.05,scheme=grid-v1,source=set,seed=7,corpus=c1,originCorpus=unknown,mutation=a;b,experiment=3,origin=forests(factor=0.05;x=1)"
        );
        assert_eq!(
            tag_value(&meta, "h", FORESTS_QUANTISE_TAG),
            Some("factor=0.05,x=1")
        );
        assert_eq!(tag_value(&meta, "h", QUANTISE_TAG), Some(v.as_str()));
        assert_eq!(
            meta.tags
                .iter()
                .find(|t| t.name == QUANTISE_TAG)
                .unwrap()
                .value,
            "factor=0.05,scheme=grid-v1,source=set,seed=7"
        );

        let cur2 = cond(1.0, -0.45);
        stamp_conditions(&mut meta, &cur, &cur2, &stamp(0.01, "c2"));
        let v2 = tag_value(&meta, "h", QUANTISE_TAG).unwrap();
        assert!(v2.starts_with("factor=0.01,"));
        assert!(v2.contains("corpus=c2,originCorpus=unknown,"));
        assert!(v2.ends_with("origin=forests(factor=0.05;x=1)"));

        // stops being IF: tag removed
        let plain = fixture(1.0, -0.45, 0.5, 0.0, "IDENTITY");
        stamp_conditions(&mut meta, &cur2, &plain, &stamp(0.01, "c2"));
        assert!(tag_value(&meta, "h", QUANTISE_TAG).is_none());
        assert!(tag_value(&meta, "h", FORESTS_QUANTISE_TAG).is_some());
    }

    #[test]
    fn untouched_neuron_gets_no_tag_and_new_is_lamarck_new() {
        let c = cond(1.0, -0.35);
        let mut meta = CreatureMeta::default();
        stamp_conditions(&mut meta, &c, &c, &stamp(0.05, "c1"));
        assert!(tag_value(&meta, "h", QUANTISE_TAG).is_none());
        assert!(meta.tags.iter().any(|t| t.name == QUANTISE_TAG));
        let mut empty = c.clone();
        empty.neurons.retain(|n| n.uuid != "h");
        stamp_conditions(&mut meta, &empty, &c, &stamp(0.05, "c1"));
        assert!(
            tag_value(&meta, "h", QUANTISE_TAG)
                .unwrap()
                .ends_with("origin=lamarck-new")
        );
    }

    #[test]
    fn frozen_condition_changed_neuron_is_tagged_unquantised() {
        let prev = cond(0.83, -0.30);
        let cur = cond(0.83, -0.3127); // off grid: left as built
        assert!(!condition_on_grid(&cur, "h", 0.05));
        let mut meta = CreatureMeta::default();
        meta.upsert_neuron("h", FORESTS_QUANTISE_TAG, "factor=0.05,corpus=fc");
        stamp_conditions(&mut meta, &prev, &cur, &stamp(0.05, "c1"));
        let v = tag_value(&meta, "h", QUANTISE_TAG).unwrap().to_string();
        assert_eq!(
            v,
            "factor=0.05,scheme=grid-v1,source=set,seed=7,unquantised=true,corpus=c1,originCorpus=fc,mutation=a;b,experiment=3,origin=forests(factor=0.05;corpus=fc)"
        );
        // A stale quantised tag is replaced, keeping its origin.
        let on = cond(1.0, -0.35);
        let mut meta = CreatureMeta::default();
        stamp_conditions(&mut meta, &prev, &on, &stamp(0.05, "c0"));
        assert!(
            !tag_value(&meta, "h", QUANTISE_TAG)
                .unwrap()
                .contains("unquantised")
        );
        stamp_conditions(&mut meta, &on, &cur, &stamp(0.05, "c1"));
        let v = tag_value(&meta, "h", QUANTISE_TAG).unwrap();
        assert!(
            v.contains("unquantised=true,corpus=c1,originCorpus=unknown,"),
            "{v}"
        );
        assert!(v.ends_with("origin=untagged"), "{v}");
    }

    #[test]
    fn untagged_origin_gets_unknown_origin_corpus() {
        let prev = cond(1.0, -0.35);
        let cur = cond(1.0, -0.40);
        let mut meta = CreatureMeta::default();
        stamp_conditions(&mut meta, &prev, &cur, &stamp(0.05, "c1"));
        let v = tag_value(&meta, "h", QUANTISE_TAG).unwrap();
        assert!(v.contains("corpus=c1,originCorpus=unknown,"), "{v}");
        assert!(v.ends_with("origin=untagged"));
    }

    #[test]
    fn forests_origin_uses_its_corpus_field() {
        let prev = cond(1.0, -0.35);
        let cur = cond(1.0, -0.40);
        let mut meta = CreatureMeta::default();
        meta.upsert_neuron("h", FORESTS_QUANTISE_TAG, "factor=0.05,corpus=fc");
        stamp_conditions(&mut meta, &prev, &cur, &stamp(0.05, "c1"));
        let v = tag_value(&meta, "h", QUANTISE_TAG).unwrap();
        assert!(v.contains("corpus=c1,originCorpus=fc,"), "{v}");
    }

    #[test]
    fn tie_at_one_sub_step_mutation_moves_to_a_neighbour() {
        let f = FrozenEdges::default();
        let inc = two(1.0, -1.0);
        for factor in FACTORS {
            // input-1 grows past the old scale: it becomes the scale term and
            // input-0 steps one grid value inward.
            let out = quantise_conditions(&inc, &two(1.0, -1.004), factor, &f).unwrap();
            assert!(
                approx(w(&out.creature, "input-0"), 1.0 - factor),
                "{factor}"
            );
            assert!(approx(w(&out.creature, "input-1"), -1.0), "{factor}");
            // input-0 grows: it is the scale, input-1 steps inward.
            let out = quantise_conditions(&inc, &two(1.004, -1.0), factor, &f).unwrap();
            assert!(approx(w(&out.creature, "input-0"), 1.0), "{factor}");
            assert!(
                approx(w(&out.creature, "input-1"), -1.0 + factor),
                "{factor}"
            );
        }
        // A threshold term steps one grid value either way, past magnitude 1.
        let inc = cond(1.0, -1.0);
        for factor in FACTORS {
            let out = quantise_conditions(&inc, &cond(1.0, -1.004), factor, &f).unwrap();
            assert!(approx(w(&out.creature, "input-0"), 1.0), "{factor}");
            assert!(approx(w(&out.creature, "c1"), -1.0 - factor), "{factor}");
            let out = quantise_conditions(&inc, &cond(1.0, -0.996), factor, &f).unwrap();
            assert!(approx(w(&out.creature, "input-0"), 1.0), "{factor}");
            assert!(approx(w(&out.creature, "c1"), -1.0 + factor), "{factor}");
        }
    }

    #[test]
    fn tie_at_two_never_emits_a_pure_rescale() {
        let f = FrozenEdges::default();
        for (cand, want) in [(cond(2.0, -2.008), 1.05), (cond(2.0, -1.992), 0.95)] {
            let out = quantise_conditions(&cond(2.0, -2.0), &cand, 0.05, &f).unwrap();
            let n = normalised_condition(&out.creature, "h").unwrap();
            // Not (1, -1), the incumbent's own normalised condition.
            assert!(n.iter().any(|(_, v)| approx(v.abs(), want)), "{n:?}");
        }
    }

    #[test]
    fn factor_not_dividing_one_stays_on_grid_and_is_tagged() {
        let f = FrozenEdges::default();
        for factor in [0.03, 0.07, 0.15, 0.3, 0.4] {
            let inc = two(1.0, -0.5);
            let cand = two(1.0, -0.56);
            // 0.07 leaves -0.56 on its grid already: nothing to rewrite.
            let out = quantise_conditions(&inc, &cand, factor, &f).map(|o| o.creature);
            let c = out.unwrap_or_else(|| cand.clone());
            assert!(approx(w(&c, "input-0"), 1.0), "{factor}");
            assert!(w(&c, "input-1").abs() <= 1.0, "{factor}");
            assert!(condition_on_grid(&c, "h", factor), "{factor}");
            let mut meta = CreatureMeta::default();
            stamp_conditions(&mut meta, &inc, &c, &stamp(factor, "c1"));
            assert!(tag_value(&meta, "h", QUANTISE_TAG).is_some(), "{factor}");
        }
        // A non-scale term near 1 snaps to ±1 rather than past it.
        let out = quantise_conditions(&two(1.0, 0.5), &two(1.0, 0.98), 0.3, &f).unwrap();
        assert!(approx(w(&out.creature, "input-1"), 1.0));
    }

    #[test]
    fn later_change_keeps_first_origin_and_origin_corpus() {
        let c = cond(1.0, -0.35);
        let mut empty = c.clone();
        empty.neurons.retain(|n| n.uuid != "h");
        let mut meta = CreatureMeta::default();
        stamp_conditions(&mut meta, &empty, &c, &stamp(0.05, "first"));
        let v1 = tag_value(&meta, "h", QUANTISE_TAG).unwrap().to_string();
        assert!(v1.contains("corpus=first,originCorpus=first,"), "{v1}");
        let c2 = cond(1.0, -0.40);
        stamp_conditions(&mut meta, &c, &c2, &stamp(0.01, "second"));
        let v2 = tag_value(&meta, "h", QUANTISE_TAG).unwrap();
        assert!(v2.starts_with("factor=0.01,"), "{v2}");
        assert!(v2.contains("corpus=second,originCorpus=first,"), "{v2}");
        assert!(v2.ends_with("origin=lamarck-new"), "{v2}");
    }

    #[test]
    fn squash_change_to_if_quantises_the_new_condition() {
        let inc = fixture(0.83, -0.3127, 0.5, 0.0, "IDENTITY");
        let cand = fixture(0.83, -0.3127, 0.5, 0.0, "IF");
        assert_eq!(changed_conditions(&inc, &cand), vec!["h".to_string()]);
        let out = quantise_conditions(&inc, &cand, 0.05, &FrozenEdges::default()).unwrap();
        assert!(condition_on_grid(&out.creature, "h", 0.05));
        assert!(approx(w(&out.creature, "c1"), -0.4));
        let mut meta = CreatureMeta::default();
        stamp_conditions(&mut meta, &inc, &out.creature, &stamp(0.05, "c1"));
        assert!(tag_value(&meta, "h", QUANTISE_TAG).is_some());
    }

    #[test]
    fn stamped_tags_survive_serialise_roundtrip() {
        let prev = cond(1.0, -0.35);
        let cur = cond(1.0, -0.40);
        let mut meta = CreatureMeta::default();
        meta.upsert_neuron("h", FORESTS_QUANTISE_TAG, "factor=0.05,x=1");
        stamp_conditions(&mut meta, &prev, &cur, &stamp(0.05, "c1"));
        let want = tag_value(&meta, "h", QUANTISE_TAG).unwrap().to_string();
        let text = crate::tags::serialize_creature_with_meta(&cur, &meta).unwrap();
        let back = CreatureMeta::from_creature_json(&text);
        assert_eq!(tag_value(&back, "h", QUANTISE_TAG), Some(want.as_str()));
        assert_eq!(
            tag_value(&back, "h", FORESTS_QUANTISE_TAG),
            Some("factor=0.05,x=1")
        );
    }

    #[test]
    fn zero_bias_constant_takes_no_part_in_the_condition() {
        let f = FrozenEdges::default();
        let dead = |w0: f64, w1: f64, wc: f64| {
            custom(
                &[("input-0", w0), ("input-1", w1), ("c1", wc)],
                &[("c1", 0.0)],
            )
        };
        // A weight change on a zero-bias constant cannot change the predicate.
        assert!(changed_conditions(&dead(0.5, 0.3, 2.0), &dead(0.5, 0.3, 2.3)).is_empty());
        assert!(
            quantise_conditions(&dead(0.5, 0.3, 2.0), &dead(0.5, 0.3, 2.3), 0.05, &f).is_none()
        );
        // The constant is not the scale term and its weight is left alone.
        let out =
            quantise_conditions(&dead(0.5, 0.3, 2.0), &dead(0.5, 0.33, 2.0), 0.05, &f).unwrap();
        assert!(approx(w(&out.creature, "input-0"), 1.0));
        assert!(approx(w(&out.creature, "input-1"), 0.65));
        assert_eq!(w(&out.creature, "c1"), 2.0);
        assert!(condition_on_grid(&out.creature, "h", 0.05));
        // A condition that is only a dead constant has no scale: nothing to do.
        let only = custom(&[("c1", 2.0)], &[("c1", 0.0)]);
        assert!(normalised_condition(&only, "h").is_none());
        // Changing only the dead constant's weight earns no tag either (issue #324).
        let mut meta = CreatureMeta::default();
        stamp_conditions(
            &mut meta,
            &dead(0.5, 0.3, 2.0),
            &dead(0.5, 0.3, 2.3),
            &stamp(0.05, "c1"),
        );
        assert!(tag_value(&meta, "h", QUANTISE_TAG).is_none());
    }

    /// Issue #324: whatever the constant's bias, zero included, no quantised
    /// weight is non-finite and the predicate keeps its side away from the boundary.
    #[test]
    fn quantised_weights_stay_finite_for_every_constant_bias() {
        let f = FrozenEdges::default();
        for bias in [2.5, -2.5, 1.0, -1.0, 0.0, 1e-300, -1e-300, 1e6] {
            let inc = custom(&[("input-0", 0.83), ("c1", -0.3)], &[("c1", bias)]);
            let cand = custom(&[("input-0", 0.83), ("c1", -0.3127)], &[("c1", bias)]);
            let out = quantise_conditions(&inc, &cand, 0.05, &f)
                .map(|o| o.creature)
                .unwrap_or(cand.clone());
            for s in &out.synapses {
                assert!(s.weight.is_finite(), "bias {bias}: {s:?}");
            }
            if bias == 0.0 {
                // The dead constant's weight is left exactly as stored.
                assert_eq!(w(&out, "c1"), -0.3127, "bias {bias}");
            }
            for x in [-5.0, -1.0, 1.0, 5.0] {
                let before = w(&cand, "input-0") * x + w(&cand, "c1") * bias;
                let after = w(&out, "input-0") * x + w(&out, "c1") * bias;
                if before.abs() > 0.1 * before.abs().max(1.0) {
                    assert_eq!(before > 0.0, after > 0.0, "bias {bias} x={x}");
                }
            }
        }
    }

    /// The condition sum at `x` under core IF semantics: constants add `weight * bias`.
    fn sum(c: &CreatureExport, bias: f64, x: f64) -> f64 {
        w(c, "input-0") * x + w(c, "c1") * bias
    }

    #[test]
    fn constant_bias_other_than_one_is_applied_to_the_written_weight() {
        let f = FrozenEdges::default();
        // Effective threshold weight * bias: -0.125 * 2.5 = -0.3125 and 0.15 * -2.0 = -0.30.
        for (bias, inc_w, cand_w, want) in [(2.5, -0.12, -0.1251, -0.16), (-2.0, 0.15, 0.1563, 0.2)]
        {
            let inc = custom(&[("input-0", 0.83), ("c1", inc_w)], &[("c1", bias)]);
            let cand = custom(&[("input-0", 0.83), ("c1", cand_w)], &[("c1", bias)]);
            let out = quantise_conditions(&inc, &cand, 0.05, &f).unwrap();
            let q = &out.creature;
            // The normalised threshold -0.4 is stored as q / bias, not as q.
            assert!(approx(w(q, "input-0"), 1.0), "{bias}");
            assert!(approx(w(q, "c1"), want), "{bias}: {}", w(q, "c1"));
            assert!(condition_on_grid(q, "h", 0.05), "{bias}");
            // Predicate parity away from the boundary (0.3768 before, 0.4 after).
            for x in [0.0, 0.1, 0.2, 0.6, 1.0, 5.0] {
                assert_eq!(
                    sum(&cand, bias, x) > 0.0,
                    sum(q, bias, x) > 0.0,
                    "{bias} x={x}"
                );
            }
        }
    }

    #[test]
    fn thresholds_above_the_largest_coefficient_stay_on_the_absolute_grid() {
        let f = FrozenEdges::default();
        // `x > 3.75` is a Forests-made on-grid condition.
        let on = cond(1.0, -3.75);
        assert!(condition_on_grid(&on, "h", 0.05));
        assert!(!condition_on_grid(&cond(1.0, -3.77), "h", 0.05));
        // 3.75 -> 3.80 lands on 3.80, with the input coefficient at +1.
        let out = quantise_conditions(&on, &cond(1.0, -3.80), 0.05, &f)
            .map(|o| o.creature)
            .unwrap_or_else(|| cond(1.0, -3.80));
        assert!(approx(w(&out, "input-0"), 1.0));
        assert!(approx(w(&out, "c1"), -3.80));
        // An off-grid 3.77 snaps to 3.75, not to 1/(k * factor).
        let out = quantise_conditions(&cond(1.0, -3.0), &cond(1.0, -3.77), 0.05, &f).unwrap();
        assert!(approx(w(&out.creature, "input-0"), 1.0));
        assert!(approx(w(&out.creature, "c1"), -3.75));
        // x > 50 -> 50.3 keeps the sign of the input and a grid threshold.
        let out = quantise_conditions(&cond(1.0, -50.0), &cond(1.0, -50.3), 0.05, &f)
            .map(|o| o.creature)
            .unwrap_or_else(|| cond(1.0, -50.3));
        assert!(approx(w(&out, "input-0"), 1.0));
        assert!(approx(w(&out, "c1"), -50.3));
        assert!(condition_on_grid(&out, "h", 0.05));
        // A sub-step threshold move steps one grid value, never reversing the inequality.
        let out = quantise_conditions(&cond(1.0, -50.0), &cond(1.0, -50.01), 0.05, &f).unwrap();
        assert!(approx(w(&out.creature, "input-0"), 1.0));
        assert!(approx(w(&out.creature, "c1"), -50.05));
        // Without a non-constant term the constants set the scale (clamped as before).
        let only = custom(&[("c1", -3.0), ("c2", 1.0)], &[("c1", 1.0), ("c2", 1.0)]);
        let n = normalised_condition(&only, "h").unwrap();
        assert!(approx(n[0].1, -1.0) && approx(n[1].1, 1.0 / 3.0));
    }

    #[test]
    fn term_on_frozen_structure_is_never_zeroed() {
        let fz = FrozenEdges::from_creature_json(r#"{"neurons":[{"uuid":"h","frozen":true}]}"#);
        let mk = |w1: f64| {
            custom(
                &[("input-0", 1.0), ("input-1", w1), ("input-2", -0.01)],
                &[],
            )
        };
        let inc = mk(-0.35);
        let out = quantise_conditions(&inc, &mk(-0.42), 0.05, &fz).unwrap();
        assert!(approx(w(&out.creature, "input-1"), -0.40));
        assert!(approx(w(&out.creature, "input-2"), -0.05));
        // Unfrozen structure still zeroes the term (pruned later by compaction).
        let out = quantise_conditions(&inc, &mk(-0.42), 0.05, &FrozenEdges::default()).unwrap();
        assert_eq!(w(&out.creature, "input-2"), 0.0);
    }
}
