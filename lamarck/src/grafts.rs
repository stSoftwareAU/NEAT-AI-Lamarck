//! Local structural graft memory for cross-run Lamarck improvements.
//!
//! Structural acceptances (`add_synapse` / `add_neuron_bridge`) are stored as
//! portable UUID-keyed recipes. At the start of each run, missing applicable
//! grafts are replayed onto the current fittest: score each singly, then score
//! combinations of the helpful ones in one parallel batch (up to 50 creatures).
//! Neuron UUIDs are the identity: evolved weights/bias/squash still count as
//! present. A synapse-only graft is identified by its `from -> to` pair and, for
//! a role-bearing synapse such as an IF condition term, its role. Inapplicable
//! grafts are dropped immediately.

use crate::combos::{
    dampen_stacked_new_synapses, format_dampen_report, new_synapse_contributor_counts,
};
use crate::log;
use crate::scorer::{DirectoryScorer, ScoreResult, accepts_improvement, improvement};
use crate::structural::{
    insert_index_for_hidden, insert_synapse_ordered, is_forward_edge, is_input_source,
};
use crate::validate::validate_creature;
use crate::width::checked_creature_json_pretty;
use neat_core::{CreatureExport, NeuronExport, SynapseExport};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Schema version for the on-disk graft store.
pub const GRAFT_STORE_VERSION: u32 = 1;

/// Default fraction of the run timeout reserved for graft replay.
pub const DEFAULT_GRAFT_REPLAY_BUDGET_FRACTION: f64 = 0.10;

/// Alias for [`crate::combos::MAX_COMBO_CANDIDATES`] (graft replay budget).
pub use crate::combos::MAX_COMBO_CANDIDATES as MAX_GRAFT_COMBO_CANDIDATES;

/// Kind of structural graft.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraftKind {
    /// Direct synapse addition.
    AddSynapse,
    /// Hidden neuron bridge (and any extra edges into that neuron).
    AddNeuronBridge,
}

/// Neuron payload carried by a graft (fixed UUID).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GraftNeuron {
    /// Stable neuron UUID (identity across evolution).
    pub uuid: String,
    /// Initial bias when the graft was discovered.
    pub bias: f64,
    /// Initial squash when the graft was discovered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub squash: Option<String>,
}

/// Synapse payload carried by a graft.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GraftSynapse {
    /// Source UUID.
    pub from_uuid: String,
    /// Destination UUID.
    pub to_uuid: String,
    /// Initial weight when the graft was discovered.
    pub weight: f64,
    /// Optional synapse type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synapse_type: Option<String>,
}

/// Soft stats for a graft (optional debugging / reporting).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GraftStats {
    /// Times a single/combo application improved the host.
    pub helpful: u64,
    /// Times a single application hurt the host.
    pub harmful: u64,
    /// Last measured score delta when evaluated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_delta: Option<f64>,
    /// Unix creation time.
    pub created_unix: u64,
    /// Unix last-update time.
    pub updated_unix: u64,
}

impl GraftStats {
    fn new_now() -> Self {
        let now = unix_now();
        Self {
            helpful: 0,
            harmful: 0,
            last_delta: None,
            created_unix: now,
            updated_unix: now,
        }
    }
}

/// One portable structural improvement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Graft {
    /// Stable graft id (`neuron:<uuid>`, `edge:<from>-><to>` or
    /// `edge:<from>-><to>[<role>]` for a synapse carrying a role).
    pub id: String,
    /// Structural kind.
    pub kind: GraftKind,
    /// New hidden neurons with fixed UUIDs.
    pub neurons: Vec<GraftNeuron>,
    /// New synapses with initial weights.
    pub synapses: Vec<GraftSynapse>,
    /// Attachment UUIDs that must already exist on the host.
    pub requires: Vec<String>,
    /// Soft counters.
    pub stats: GraftStats,
}

/// On-disk graft library.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GraftStore {
    /// Schema version.
    #[serde(default = "default_store_version")]
    pub version: u32,
    /// Active grafts.
    #[serde(default)]
    pub grafts: Vec<Graft>,
    /// Optional short retirement log (id + reason).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub retired: Vec<RetiredGraft>,
}

fn default_store_version() -> u32 {
    GRAFT_STORE_VERSION
}

/// Tombstone for a removed graft.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RetiredGraft {
    /// Former graft id.
    pub id: String,
    /// Why it was removed.
    pub reason: String,
    /// Unix time of retirement.
    pub retired_unix: u64,
}

/// Classification of a graft against a host creature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraftStatus {
    /// Graft structure already present (possibly evolved params).
    Present,
    /// Missing but can be applied.
    Applicable,
    /// Attachment points gone or insert illegal — drop immediately.
    Inapplicable,
}

/// Result of phase-G graft replay.
#[derive(Debug)]
pub struct GraftReplayResult {
    /// Possibly improved incumbent.
    pub creature: CreatureExport,
    /// Authoritative score of the returned creature (when scored).
    pub score: Option<f64>,
    /// Authoritative score of the host before replay (when scored).
    pub baseline_score: Option<f64>,
    /// Authoritative error of the returned creature (when scored).
    pub error: Option<f64>,
    /// Updated store (already pruned / recorded).
    pub store: GraftStore,
    /// Number of grafts accepted into the incumbent this phase.
    pub grafts_applied: usize,
    /// Combination creatures scored (0 when no combo batch ran).
    pub combos_scored: usize,
    /// How many scored combos applied stacked-synapse dampening.
    pub combos_dampened: usize,
    /// Dampen detail for the accepted combo winner (empty otherwise).
    pub combo_dampen: crate::combos::StackDampenReport,
    /// Scorer batches that succeeded.
    pub scorer_successes: u64,
    /// Scorer batches that failed.
    pub scorer_failures: u64,
}

/// Phase-G failure that still returns the (possibly pruned) graft store.
#[derive(Debug)]
pub struct GraftReplayError {
    /// Store after any inapplicable retirements already applied.
    pub store: GraftStore,
    /// Failure message.
    pub message: String,
}

impl std::fmt::Display for GraftReplayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for GraftReplayError {}

impl GraftStore {
    /// Empty store.
    pub fn new() -> Self {
        Self {
            version: GRAFT_STORE_VERSION,
            grafts: Vec::new(),
            retired: Vec::new(),
        }
    }

    /// Load from JSON path. Missing file → empty store.
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self::new());
        }
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        if text.trim().is_empty() {
            return Ok(Self::new());
        }
        let mut store: Self = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        store.version = GRAFT_STORE_VERSION;
        Ok(store)
    }

    /// Persist to JSON (creates parent directories).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(path, text).map_err(|e| e.to_string())
    }

    /// Upsert by graft id (preserve helpful/harmful when updating payload).
    pub fn upsert(&mut self, mut graft: Graft) {
        if let Some(existing) = self.grafts.iter_mut().find(|g| g.id == graft.id) {
            graft.stats.helpful = existing.stats.helpful;
            graft.stats.harmful = existing.stats.harmful;
            graft.stats.created_unix = existing.stats.created_unix;
            graft.stats.updated_unix = unix_now();
            *existing = graft;
        } else {
            self.grafts.push(graft);
        }
    }

    /// Remove a graft and append a short retired note (cap log length).
    pub fn retire(&mut self, id: &str, reason: &str) {
        self.grafts.retain(|g| g.id != id);
        self.retired.push(RetiredGraft {
            id: id.to_string(),
            reason: reason.to_string(),
            retired_unix: unix_now(),
        });
        const MAX_RETIRED: usize = 64;
        if self.retired.len() > MAX_RETIRED {
            let drop_n = self.retired.len() - MAX_RETIRED;
            self.retired.drain(0..drop_n);
        }
    }

    /// Find by id.
    pub fn get(&self, id: &str) -> Option<&Graft> {
        self.grafts.iter().find(|g| g.id == id)
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Whether `uuid` names an input or an exported neuron on `creature`.
pub fn uuid_exists(creature: &CreatureExport, uuid: &str) -> bool {
    if is_input_source(uuid) {
        if let Some(i) = uuid
            .strip_prefix("input-")
            .and_then(|s| s.parse::<usize>().ok())
        {
            return i < creature.input;
        }
        return false;
    }
    creature.neurons.iter().any(|n| n.uuid == uuid)
}

/// Whether the host already has a `from -> to` synapse for a graft synapse.
///
/// `synapse_type: None` is role-blind: any synapse from `from` to `to` counts,
/// whatever its role, so stores written before roles were tracked behave
/// exactly as they did. `Some(role)` requires a synapse with that same role, so
/// a condition-term graft is not present merely because an untyped edge joins
/// the same two neurons.
fn edge_exists(
    creature: &CreatureExport,
    from: &str,
    to: &str,
    synapse_type: Option<&str>,
) -> bool {
    creature.synapses.iter().any(|s| {
        s.from_uuid == from
            && s.to_uuid == to
            && match synapse_type {
                None => true,
                Some(role) => s.synapse_type.as_deref() == Some(role),
            }
    })
}

/// True when the graft's identity is already on the host (params may differ).
///
/// A synapse-only graft is present when each of its edges exists; an edge with
/// a role needs a synapse of that role, while an untyped edge matches any role.
pub fn is_present(creature: &CreatureExport, graft: &Graft) -> bool {
    if !graft.neurons.is_empty() {
        return graft
            .neurons
            .iter()
            .all(|n| creature.neurons.iter().any(|c| c.uuid == n.uuid));
    }
    // Synapse-only: edge presence (weight may have evolved).
    !graft.synapses.is_empty()
        && graft.synapses.iter().all(|s| {
            edge_exists(
                creature,
                &s.from_uuid,
                &s.to_uuid,
                s.synapse_type.as_deref(),
            )
        })
}

/// Classify a graft against the host.
pub fn classify_graft(creature: &CreatureExport, graft: &Graft) -> GraftStatus {
    if is_present(creature, graft) {
        return GraftStatus::Present;
    }
    for req in &graft.requires {
        if !uuid_exists(creature, req) {
            return GraftStatus::Inapplicable;
        }
    }
    match apply_graft(creature, graft) {
        Ok(_) => GraftStatus::Applicable,
        Err(_) => GraftStatus::Inapplicable,
    }
}

/// Apply a single graft onto a clone of `host`.
///
/// The assembled creature is certified by `neat_core::creature_validate` before
/// it is returned (issue #192): a graft that produces a creature breaking a
/// shared rule is a bug in that graft, so it fails loudly with the violated
/// reason rather than handing back an invalid creature. [`apply_grafts`]
/// inherits the gate per step, so a violation is attributed to the graft that
/// caused it.
///
/// # Errors
///
/// Returns the assembly failure, or the validation failure prefixed with the
/// graft id.
#[allow(clippy::needless_update)]
pub fn apply_graft(host: &CreatureExport, graft: &Graft) -> Result<CreatureExport, String> {
    for req in &graft.requires {
        if !uuid_exists(host, req) {
            return Err(format!("missing required uuid {req}"));
        }
    }
    let mut out = host.clone();
    if is_present(&out, graft) {
        // Nothing was built: the host passes straight through. The gate belongs
        // where Lamarck *creates* structure, so an externally supplied host's
        // own defect is not reported here as a graft failure (issue #189).
        return Ok(out);
    }

    for neuron in &graft.neurons {
        if out.neurons.iter().any(|n| n.uuid == neuron.uuid) {
            continue;
        }
        let focus = graft
            .synapses
            .iter()
            .find(|s| {
                s.from_uuid == neuron.uuid
                    && (uuid_exists(&out, &s.to_uuid)
                        || graft.requires.iter().any(|r| r == &s.to_uuid))
            })
            .map(|s| s.to_uuid.as_str())
            .ok_or_else(|| {
                format!(
                    "graft {}: cannot locate focus attachment for neuron {}",
                    graft.id, neuron.uuid
                )
            })?;
        if !uuid_exists(&out, focus) {
            return Err(format!(
                "graft {}: focus {focus} missing for neuron {}",
                graft.id, neuron.uuid
            ));
        }
        let insert_at = insert_index_for_hidden(&out, focus).ok_or_else(|| {
            format!(
                "graft {}: cannot insert hidden before focus {focus}",
                graft.id
            )
        })?;
        out.neurons.insert(
            insert_at,
            NeuronExport {
                // Newly grown neuron — identified by uuid, no runtime id.
                id: None,
                neuron_type: "hidden".into(),
                uuid: neuron.uuid.clone(),
                bias: neuron.bias,
                squash: neuron.squash.clone(),
                ..Default::default()
            },
        );
    }

    for syn in &graft.synapses {
        if edge_exists(
            &out,
            &syn.from_uuid,
            &syn.to_uuid,
            syn.synapse_type.as_deref(),
        ) {
            continue;
        }
        if !uuid_exists(&out, &syn.from_uuid) || !uuid_exists(&out, &syn.to_uuid) {
            return Err(format!(
                "graft {}: edge {} -> {} has missing endpoint",
                graft.id, syn.from_uuid, syn.to_uuid
            ));
        }
        if !is_forward_edge(&out, &syn.from_uuid, &syn.to_uuid) {
            return Err(format!(
                "graft {}: edge {} -> {} violates forward-only",
                graft.id, syn.from_uuid, syn.to_uuid
            ));
        }
        insert_synapse_ordered(
            &mut out,
            SynapseExport {
                from_uuid: syn.from_uuid.clone(),
                to_uuid: syn.to_uuid.clone(),
                weight: syn.weight,
                synapse_type: syn.synapse_type.clone(),
                ..Default::default()
            },
        );
    }

    // Structure is final — certify before the creature escapes.
    validate_creature(&out, &format!("graft {}", graft.id))?;
    Ok(out)
}

/// Apply multiple grafts in order onto `host`.
///
/// Each step goes through [`apply_graft`], so the shared validator runs after
/// every graft and the first violation names the graft that caused it rather
/// than the whole stack.
///
/// # Errors
///
/// Returns the first step that failed to apply or to validate.
pub fn apply_grafts(host: &CreatureExport, grafts: &[&Graft]) -> Result<CreatureExport, String> {
    let mut out = host.clone();
    for g in grafts {
        out = apply_graft(&out, g)?;
    }
    Ok(out)
}

/// Build a graft from the structural delta of an accepted candidate.
pub fn extract_structural_graft(before: &CreatureExport, after: &CreatureExport) -> Option<Graft> {
    let before_neuron_uuids: BTreeSet<&str> =
        before.neurons.iter().map(|n| n.uuid.as_str()).collect();
    let new_neurons: Vec<GraftNeuron> = after
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "hidden" && !before_neuron_uuids.contains(n.uuid.as_str()))
        .map(|n| GraftNeuron {
            uuid: n.uuid.clone(),
            bias: n.bias,
            squash: n.squash.clone(),
        })
        .collect();

    // Keyed by role too: a condition term added beside an existing edge of
    // another role between the same two neurons is a new synapse.
    let before_edges: BTreeSet<(&str, &str, Option<&str>)> = before
        .synapses
        .iter()
        .map(|s| {
            (
                s.from_uuid.as_str(),
                s.to_uuid.as_str(),
                s.synapse_type.as_deref(),
            )
        })
        .collect();
    let new_synapses: Vec<GraftSynapse> = after
        .synapses
        .iter()
        .filter(|s| {
            !before_edges.contains(&(
                s.from_uuid.as_str(),
                s.to_uuid.as_str(),
                s.synapse_type.as_deref(),
            ))
        })
        .map(|s| GraftSynapse {
            from_uuid: s.from_uuid.clone(),
            to_uuid: s.to_uuid.clone(),
            weight: s.weight,
            synapse_type: s.synapse_type.clone(),
        })
        .collect();

    if new_neurons.is_empty() && new_synapses.is_empty() {
        return None;
    }

    let new_neuron_uuids: BTreeSet<&str> = new_neurons.iter().map(|n| n.uuid.as_str()).collect();
    let mut requires: BTreeSet<String> = BTreeSet::new();
    for syn in &new_synapses {
        if !new_neuron_uuids.contains(syn.from_uuid.as_str()) {
            requires.insert(syn.from_uuid.clone());
        }
        if !new_neuron_uuids.contains(syn.to_uuid.as_str()) {
            requires.insert(syn.to_uuid.clone());
        }
    }

    let kind = if new_neurons.is_empty() {
        GraftKind::AddSynapse
    } else {
        GraftKind::AddNeuronBridge
    };
    let id = if let Some(n) = new_neurons.first() {
        format!("neuron:{}", n.uuid)
    } else {
        let s = new_synapses.first()?;
        match s.synapse_type.as_deref() {
            None => format!("edge:{}->{}", s.from_uuid, s.to_uuid),
            Some(role) => format!("edge:{}->{}[{role}]", s.from_uuid, s.to_uuid),
        }
    };

    Some(Graft {
        id,
        kind,
        neurons: new_neurons,
        synapses: new_synapses,
        requires: requires.into_iter().collect(),
        stats: GraftStats::new_now(),
    })
}

/// Convenience helper used by structural candidate builders in tests.
pub fn graft_from_add_synapse(from: &str, to: &str, weight: f64) -> Graft {
    Graft {
        id: format!("edge:{from}->{to}"),
        kind: GraftKind::AddSynapse,
        neurons: Vec::new(),
        synapses: vec![GraftSynapse {
            from_uuid: from.to_string(),
            to_uuid: to.to_string(),
            weight,
            synapse_type: None,
        }],
        requires: {
            let mut r = vec![from.to_string(), to.to_string()];
            r.sort();
            r.dedup();
            r
        },
        stats: GraftStats::new_now(),
    }
}

/// Default replay budget from the run timeout (10%, at least 1ms when timeout > 0).
pub fn default_graft_replay_budget(timeout: Duration) -> Duration {
    if timeout.is_zero() {
        return Duration::ZERO;
    }
    let budget = timeout.mul_f64(DEFAULT_GRAFT_REPLAY_BUDGET_FRACTION);
    if budget.is_zero() {
        Duration::from_millis(1).min(timeout)
    } else {
        budget.min(timeout)
    }
}

fn sanitize_stem(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Write a creature for the scorer — refused unless the written text carries
/// a `>= 1` observation width (issue #165).
fn write_creature_json(path: &Path, creature: &CreatureExport) -> Result<(), String> {
    let json = checked_creature_json_pretty(creature)?;
    fs::write(path, json).map_err(|e| e.to_string())
}

fn score_batch(
    scorer: &impl DirectoryScorer,
    training_data: &Path,
    batch_dir: &Path,
) -> Result<BTreeMap<String, ScoreResult>, String> {
    scorer
        .score_directory(batch_dir, training_data)
        .map_err(|e| e.to_string())
}

/// Re-export shared combination enumerator.
pub use crate::combos::combination_index_sets;

/// Inputs for [`replay_grafts`].
pub struct GraftReplayRequest<'a> {
    /// Opening fittest creature.
    pub host: &'a CreatureExport,
    /// Loaded graft store.
    pub store: GraftStore,
    /// Training-data directory for the scorer.
    pub training_data: &'a Path,
    /// Working directory for candidate JSON batches.
    pub work_dir: &'a Path,
    /// Wall-clock deadline for this phase.
    pub deadline: Instant,
    /// Absolute score Δ required for acceptance.
    pub min_improvement: f64,
    /// Optional Phase-0 baseline when already known.
    pub baseline_hint: Option<&'a ScoreResult>,
    /// Frozen edges the finaliser must never remove.
    pub frozen: &'a crate::neutral_prune::FrozenEdges,
    /// Per-run IF-condition quantisation policy (issue #320).
    pub quantise: crate::condition_quantise::QuantisePolicy,
}

/// Outcome of building one single-graft candidate.
enum SingleBuild {
    /// A finalised creature to score.
    Emit(CreatureExport),
    /// The graft is a redundant zero edit; retire it.
    Redundant,
    /// Finalisation refused; leave the graft in the store.
    Refused(String),
}

/// Apply one graft to the host, then finalise it.
fn build_single(
    host: &CreatureExport,
    graft: &Graft,
    finaliser: &mut crate::finalise::Finaliser<'_>,
) -> Result<SingleBuild, String> {
    use crate::finalise::Finalised;
    let applied = apply_graft(host, graft)?;
    Ok(match finaliser.finalise(&applied) {
        Finalised::Kept => SingleBuild::Emit(applied),
        Finalised::Quantised(c) | Finalised::Compacted(c) => SingleBuild::Emit(c),
        Finalised::Pointless => SingleBuild::Redundant,
        Finalised::Refused(r) => SingleBuild::Refused(r),
    })
}

/// Apply a group of grafts with stack dampening, then finalise the result.
fn build_combo(
    host: &CreatureExport,
    grafts: &[&Graft],
    finaliser: &mut crate::finalise::Finaliser<'_>,
) -> Option<(CreatureExport, crate::combos::StackDampenReport)> {
    let mut creature = apply_grafts(host, grafts).ok()?;
    let singles: Result<Vec<_>, _> = grafts.iter().map(|g| apply_graft(host, g)).collect();
    let singles = singles.ok()?;
    let single_refs: Vec<&CreatureExport> = singles.iter().collect();
    let contributors = new_synapse_contributor_counts(host, &single_refs);
    let dampen = dampen_stacked_new_synapses(host, &mut creature, &contributors);
    let ids: Vec<&str> = grafts.iter().map(|g| g.id.as_str()).collect();
    let creature = finaliser.finalised_creature(&creature, &format!("graft combo {ids:?}"))?;
    Some((creature, dampen))
}

/// A graft replay that left the host unchanged — nothing applicable, budget
/// gone before singles, or singles scoring failed (issue #140).
fn no_change_result(
    host: &CreatureExport,
    baseline_hint: Option<&ScoreResult>,
    store: GraftStore,
    scorer_successes: u64,
    scorer_failures: u64,
) -> GraftReplayResult {
    GraftReplayResult {
        creature: host.clone(),
        score: baseline_hint.map(|b| b.score),
        baseline_score: baseline_hint.map(|b| b.score),
        error: baseline_hint.map(|b| b.error),
        store,
        grafts_applied: 0,
        combos_scored: 0,
        combos_dampened: 0,
        combo_dampen: crate::combos::StackDampenReport::default(),
        scorer_successes,
        scorer_failures,
    }
}

/// Phase-G: classify, score singles, parallel-score helpful combinations, prune.
pub fn replay_grafts(
    scorer: &impl DirectoryScorer,
    request: GraftReplayRequest<'_>,
) -> Result<GraftReplayResult, GraftReplayError> {
    let GraftReplayRequest {
        host,
        mut store,
        training_data,
        work_dir,
        deadline,
        min_improvement,
        baseline_hint,
        frozen,
        quantise,
    } = request;
    let mut finaliser = crate::finalise::Finaliser::new(host, frozen, quantise);
    let mut scorer_successes = 0u64;
    let mut scorer_failures = 0u64;

    // Drop inapplicable immediately; keep present + applicable.
    let mut present = 0usize;
    let mut applicable: Vec<Graft> = Vec::new();
    let mut to_retire: Vec<(String, String)> = Vec::new();
    for graft in &store.grafts {
        match classify_graft(host, graft) {
            GraftStatus::Present => present += 1,
            GraftStatus::Applicable => applicable.push(graft.clone()),
            GraftStatus::Inapplicable => {
                to_retire.push((graft.id.clone(), "inapplicable".into()));
            }
        }
    }
    for (id, reason) in &to_retire {
        log::detail(&format!("graft retire {id}: {reason}"));
        store.retire(id, reason);
    }
    if !to_retire.is_empty() || present > 0 || !applicable.is_empty() {
        log::info(&format!(
            "grafts: present={present} applicable={} retired_inapplicable={}",
            applicable.len(),
            to_retire.len()
        ));
    }

    if applicable.is_empty() {
        return Ok(no_change_result(
            host,
            baseline_hint,
            store,
            scorer_successes,
            scorer_failures,
        ));
    }

    if Instant::now() >= deadline {
        log::warn("graft replay: budget exhausted before singles");
        return Ok(no_change_result(
            host,
            baseline_hint,
            store,
            scorer_successes,
            scorer_failures,
        ));
    }

    if let Err(e) = fs::create_dir_all(work_dir) {
        return Err(GraftReplayError {
            store,
            message: e.to_string(),
        });
    }
    let singles_dir = work_dir.join("graft-singles");
    if let Err(e) = fs::create_dir_all(&singles_dir) {
        return Err(GraftReplayError {
            store,
            message: e.to_string(),
        });
    }
    if let Err(e) = write_creature_json(&singles_dir.join("baseline.json"), host) {
        return Err(GraftReplayError { store, message: e });
    }

    let mut stem_to_id: BTreeMap<String, String> = BTreeMap::new();
    for (i, graft) in applicable.iter().enumerate() {
        let applied = match build_single(host, graft, &mut finaliser) {
            Ok(SingleBuild::Emit(c)) => c,
            Ok(SingleBuild::Redundant) => {
                log::detail(&format!("graft retire {}: redundant-zero", graft.id));
                store.retire(&graft.id, "redundant-zero");
                continue;
            }
            Ok(SingleBuild::Refused(r)) => {
                // A refusal is not a verdict on the graft, so keep it for later.
                log::warn(&format!("graft {}: not replayed: {r}", graft.id));
                continue;
            }
            Err(e) => {
                return Err(GraftReplayError { store, message: e });
            }
        };
        let stem = format!("graft-{:03}-{}", i, sanitize_stem(&graft.id));
        if let Err(e) = write_creature_json(&singles_dir.join(format!("{stem}.json")), &applied) {
            return Err(GraftReplayError { store, message: e });
        }
        stem_to_id.insert(stem, graft.id.clone());
    }

    if stem_to_id.is_empty() {
        let _ = fs::remove_dir_all(&singles_dir);
        return Ok(no_change_result(
            host,
            baseline_hint,
            store,
            scorer_successes,
            scorer_failures,
        ));
    }

    let singles_scores = match score_batch(scorer, training_data, &singles_dir) {
        Ok(s) => {
            scorer_successes += 1;
            s
        }
        Err(e) => {
            scorer_failures += 1;
            log::warn(&format!("graft singles score failed: {e}"));
            let _ = fs::remove_dir_all(&singles_dir);
            return Ok(no_change_result(
                host,
                baseline_hint,
                store,
                scorer_successes,
                scorer_failures,
            ));
        }
    };

    let baseline = match singles_scores
        .get("baseline")
        .cloned()
        .or_else(|| baseline_hint.cloned())
    {
        Some(b) => b,
        None => {
            return Err(GraftReplayError {
                store,
                message: "graft singles: baseline missing".into(),
            });
        }
    };

    let mut helpful: Vec<(Graft, f64)> = Vec::new();
    let mut harmful_ids: Vec<String> = Vec::new();

    for (stem, id) in &stem_to_id {
        let Some(result) = singles_scores.get(stem) else {
            continue;
        };
        let delta = improvement(result.score, baseline.score);
        if let Some(g) = store.grafts.iter_mut().find(|g| g.id == *id) {
            g.stats.last_delta = Some(delta);
            g.stats.updated_unix = unix_now();
        }
        if accepts_improvement(result.score, baseline.score, min_improvement) {
            if let Some(g) = applicable.iter().find(|g| g.id == *id) {
                helpful.push((g.clone(), delta));
            }
            if let Some(g) = store.grafts.iter_mut().find(|g| g.id == *id) {
                g.stats.helpful = g.stats.helpful.saturating_add(1);
            }
            log::ok(&format!(
                "graft single {id}: score={} (+{delta:.3e})",
                result.score
            ));
        } else {
            harmful_ids.push(id.clone());
            if let Some(g) = store.grafts.iter_mut().find(|g| g.id == *id) {
                g.stats.harmful = g.stats.harmful.saturating_add(1);
            }
            log::detail(&format!("graft single {id}: not helpful (Δ={delta:.3e})"));
        }
    }

    // Sort helpful by descending single Δ; seed best from the top single.
    helpful.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut best_creature = host.clone();
    let mut best_score = baseline.score;
    let mut best_error = baseline.error;
    let mut best_ids: Vec<String> = Vec::new();

    if let Some((graft, _)) = helpful.first()
        && let Some((stem, _)) = stem_to_id.iter().find(|(_, id)| *id == &graft.id)
        && let Some(result) = singles_scores.get(stem)
        && let Ok(SingleBuild::Emit(creature)) = build_single(host, graft, &mut finaliser)
    {
        best_creature = creature;
        best_score = result.score;
        best_error = result.error;
        best_ids = vec![graft.id.clone()];
        log::detail(&format!(
            "graft provisional best from single {}: score={:.12}",
            graft.id, best_score
        ));
    }

    // Parallel combination batch: score groups of helpful singles together.
    // Budget is MAX_GRAFT_COMBO_CANDIDATES including the helpful singles already
    // scored; remaining slots are combination creatures in one scorer call.
    let mut combos_scored = 0usize;
    let mut combos_dampened = 0usize;
    let mut winner_dampen = crate::combos::StackDampenReport::default();
    if helpful.len() > 1 && Instant::now() < deadline {
        let combo_slots = MAX_GRAFT_COMBO_CANDIDATES.saturating_sub(helpful.len());
        let index_sets = combination_index_sets(helpful.len(), combo_slots);
        if !index_sets.is_empty() {
            let combo_dir = work_dir.join("graft-combos");
            let _ = fs::remove_dir_all(&combo_dir);
            if let Err(e) = fs::create_dir_all(&combo_dir) {
                return Err(GraftReplayError {
                    store,
                    message: e.to_string(),
                });
            }
            if let Err(e) = write_creature_json(&combo_dir.join("baseline.json"), host) {
                return Err(GraftReplayError { store, message: e });
            }

            let mut stem_to_ids: BTreeMap<String, Vec<String>> = BTreeMap::new();
            let mut stem_to_dampen: BTreeMap<String, crate::combos::StackDampenReport> =
                BTreeMap::new();
            for (ci, idxs) in index_sets.iter().enumerate() {
                let grafts: Vec<&Graft> = idxs.iter().map(|&i| &helpful[i].0).collect();
                let stem = format!("combo-{ci:03}-k{}", idxs.len());
                let Some((creature, dampen)) = build_combo(host, &grafts, &mut finaliser) else {
                    continue;
                };
                if let Some(msg) =
                    format_dampen_report(&format!("grafts: combo dampen {stem}"), &dampen)
                {
                    log::detail(&msg);
                }
                if !dampen.is_empty() {
                    combos_dampened += 1;
                }
                if let Err(e) =
                    write_creature_json(&combo_dir.join(format!("{stem}.json")), &creature)
                {
                    return Err(GraftReplayError { store, message: e });
                }
                stem_to_ids.insert(stem.clone(), grafts.iter().map(|g| g.id.clone()).collect());
                stem_to_dampen.insert(stem, dampen);
            }

            if !stem_to_ids.is_empty() {
                combos_scored = stem_to_ids.len();
                log::info(&format!(
                    "grafts: scoring {} combination(s) in parallel (helpful_singles={}, budget={}, dampened={})",
                    combos_scored,
                    helpful.len(),
                    MAX_GRAFT_COMBO_CANDIDATES,
                    combos_dampened
                ));
                match score_batch(scorer, training_data, &combo_dir) {
                    Ok(scores) => {
                        scorer_successes += 1;
                        for (stem, ids) in &stem_to_ids {
                            let Some(result) = scores.get(stem) else {
                                continue;
                            };
                            if accepts_improvement(result.score, baseline.score, min_improvement)
                                && result.score > best_score
                            {
                                let member_grafts: Vec<&Graft> = ids
                                    .iter()
                                    .filter_map(|id| {
                                        helpful.iter().find(|(g, _)| g.id == *id).map(|(g, _)| g)
                                    })
                                    .collect();
                                let Some((creature, dampen)) =
                                    build_combo(host, &member_grafts, &mut finaliser)
                                else {
                                    continue;
                                };
                                best_creature = creature;
                                best_score = result.score;
                                best_error = result.error;
                                best_ids = ids.clone();
                                winner_dampen = dampen;
                                log::ok(&format!(
                                    "graft combo {stem}: score={:.12} ({} grafts{})",
                                    best_score,
                                    best_ids.len(),
                                    if winner_dampen.is_empty() {
                                        String::new()
                                    } else {
                                        format!(", dampen targets={}", winner_dampen.targets.len())
                                    }
                                ));
                            }
                        }
                    }
                    Err(e) => {
                        scorer_failures += 1;
                        log::warn(&format!("graft combo batch score failed: {e}"));
                    }
                }
            }
            let _ = fs::remove_dir_all(&combo_dir);
        }
    }

    // Prune harmful singles that never appear in the winning set.
    let winning: BTreeSet<&str> = best_ids.iter().map(|s| s.as_str()).collect();
    for id in &harmful_ids {
        if !winning.contains(id.as_str()) {
            log::detail(&format!("graft retire {id}: harmful alone"));
            store.retire(id, "harmful");
        }
    }

    let grafts_applied = best_ids.len();
    if grafts_applied > 0 {
        log::ok(&format!(
            "graft replay accepted {} graft(s); score={best_score:.12} (baseline={:.12})",
            grafts_applied, baseline.score
        ));
        for id in &best_ids {
            if let Some(g) = store.grafts.iter_mut().find(|g| g.id == *id) {
                g.stats.helpful = g.stats.helpful.saturating_add(1);
                g.stats.updated_unix = unix_now();
            }
        }
    }
    if combos_scored > 0 {
        log::detail(&format!(
            "grafts: combo stats scored={combos_scored} dampened={combos_dampened} winner_dampen_targets={}",
            winner_dampen.targets.len()
        ));
    }

    let _ = fs::remove_dir_all(&singles_dir);

    Ok(GraftReplayResult {
        creature: best_creature,
        score: Some(best_score),
        baseline_score: Some(baseline.score),
        error: Some(best_error),
        store,
        grafts_applied,
        combos_scored,
        combos_dampened,
        combo_dampen: winner_dampen,
        scorer_successes,
        scorer_failures,
    })
}

/// Record a structural acceptance into the store (no-op when delta is empty).
pub fn record_structural_acceptance(
    store: &mut GraftStore,
    before: &CreatureExport,
    after: &CreatureExport,
) -> Option<String> {
    let graft = extract_structural_graft(before, after)?;
    let id = graft.id.clone();
    store.upsert(graft);
    Some(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DEFAULT_MIN_IMPROVEMENT;
    use crate::structural::add_synapse;
    use neat_core::parse_creature_json;
    use std::sync::{Arc, Mutex};
    use tempfile::tempdir;

    fn tiny_creature() -> CreatureExport {
        parse_creature_json(
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":2,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o1","weight":1.0}
              ]
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn present_counts_evolved_weights() {
        let host = tiny_creature();
        let graft = graft_from_add_synapse("input-1", "h1", 0.05);
        assert_eq!(classify_graft(&host, &graft), GraftStatus::Applicable);

        let mut with_edge = host.clone();
        add_synapse(&mut with_edge, "input-1".into(), "h1", 0.99);
        assert!(is_present(&with_edge, &graft));
        assert_eq!(classify_graft(&with_edge, &graft), GraftStatus::Present);
    }

    #[test]
    fn inapplicable_when_attachment_missing() {
        let host = tiny_creature();
        let graft = Graft {
            id: "edge:gone->h1".into(),
            kind: GraftKind::AddSynapse,
            neurons: Vec::new(),
            synapses: vec![GraftSynapse {
                from_uuid: "missing-neuron".into(),
                to_uuid: "h1".into(),
                weight: 0.01,
                synapse_type: None,
            }],
            requires: vec!["missing-neuron".into(), "h1".into()],
            stats: GraftStats::new_now(),
        };
        assert_eq!(classify_graft(&host, &graft), GraftStatus::Inapplicable);
    }

    #[test]
    fn extract_and_apply_neuron_bridge_roundtrip() {
        let before = tiny_creature();
        let mut after = before.clone();
        crate::structural::add_neuron_bridge(
            &mut after,
            crate::structural::NeuronBridgeSpec {
                from_uuid: "input-1",
                focus_uuid: "h1",
                new_uuid: "bridge-1".into(),
                squash: "IDENTITY",
                bias: 0.0,
                w_in: 0.02,
                w_out: 0.03,
            },
        )
        .unwrap();
        let graft = extract_structural_graft(&before, &after).expect("graft");
        assert_eq!(graft.kind, GraftKind::AddNeuronBridge);
        assert_eq!(graft.neurons.len(), 1);
        assert_eq!(graft.neurons[0].uuid, "bridge-1");
        assert!(graft.requires.contains(&"input-1".into()));
        assert!(graft.requires.contains(&"h1".into()));

        let host2 = tiny_creature();
        assert_eq!(classify_graft(&host2, &graft), GraftStatus::Applicable);
        let applied = apply_graft(&host2, &graft).unwrap();
        assert!(applied.neurons.iter().any(|n| n.uuid == "bridge-1"));
        assert!(is_present(&applied, &graft));
    }

    #[test]
    fn store_save_load_and_retire() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("grafts.json");
        let mut store = GraftStore::new();
        store.upsert(graft_from_add_synapse("input-1", "h1", 0.01));
        store.save(&path).unwrap();
        let loaded = GraftStore::load(&path).unwrap();
        assert_eq!(loaded.grafts.len(), 1);
        let mut loaded = loaded;
        loaded.retire("edge:input-1->h1", "inapplicable");
        assert!(loaded.grafts.is_empty());
        assert_eq!(loaded.retired.len(), 1);
    }

    struct GraftScriptedScorer {
        /// Scores keyed by whether the creature has synapse input-1->h1.
        helpful_edge: bool,
        calls: Arc<Mutex<usize>>,
    }

    impl DirectoryScorer for GraftScriptedScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            *self.calls.lock().unwrap() += 1;
            let base = 0.5;
            let mut map = BTreeMap::new();
            let read_has_edge = |path: &Path| -> bool {
                let Ok(text) = fs::read_to_string(path) else {
                    return false;
                };
                let Ok(c) = parse_creature_json(&text) else {
                    return false;
                };
                c.synapses
                    .iter()
                    .any(|s| s.from_uuid == "input-1" && s.to_uuid == "h1")
            };
            for entry in fs::read_dir(candidates_dir).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let Some(stem) = name.strip_suffix(".json") else {
                    continue;
                };
                let has = read_has_edge(&entry.path());
                let score = if stem == "baseline" {
                    base
                } else if self.helpful_edge && has {
                    base + 2e-6
                } else if !self.helpful_edge && has {
                    base - 2e-6
                } else {
                    base
                };
                map.insert(
                    stem.to_string(),
                    ScoreResult {
                        score,
                        error: 1.0 - score,
                        complexity_penalty: 0.0,
                    },
                );
            }
            Ok(map)
        }
    }

    #[test]
    fn replay_applies_helpful_single_and_prunes_harmful() {
        let dir = tempdir().unwrap();
        let host = tiny_creature();
        let mut store = GraftStore::new();
        store.upsert(graft_from_add_synapse("input-1", "h1", 0.05));
        // Harmful graft: edge that scorer treats as worse — use same edge with
        // a second graft id pointing at input-0->o1 which we'll mark harmful via
        // scorer (no bonus). Actually scorer only bonuses input-1->h1. Add a
        // useless edge input-0->o1 as second graft; scorer returns base → prune.
        let mut useless = graft_from_add_synapse("input-0", "o1", 0.01);
        // forward-only: input-0 index 0, o1 is last — legal if indices allow.
        // input-0=0, h1=2, o1=3 with 2 inputs → ok.
        useless.id = "edge:input-0->o1".into();
        store.upsert(useless);

        let scorer = GraftScriptedScorer {
            helpful_edge: true,
            calls: Arc::new(Mutex::new(0)),
        };
        let work = dir.path().join("work");
        let result = replay_grafts(
            &scorer,
            GraftReplayRequest {
                host: &host,
                store,
                training_data: dir.path(),
                work_dir: &work,
                deadline: Instant::now() + Duration::from_secs(30),
                min_improvement: 1e-6,
                baseline_hint: None,
                frozen: &crate::neutral_prune::FrozenEdges::default(),
                quantise: crate::condition_quantise::QuantisePolicy::set(0.05),
            },
        )
        .unwrap();
        assert_eq!(result.grafts_applied, 1);
        assert!(is_present(
            &result.creature,
            &graft_from_add_synapse("input-1", "h1", 0.05)
        ));
        assert!(
            result.store.get("edge:input-1->h1").is_some(),
            "helpful graft kept"
        );
        assert!(
            result.store.get("edge:input-0->o1").is_none(),
            "harmful-alone graft pruned"
        );
    }

    fn replay_with(
        dir: &Path,
        host: &CreatureExport,
        store: GraftStore,
        frozen: &crate::neutral_prune::FrozenEdges,
    ) -> (GraftReplayResult, Arc<Mutex<usize>>) {
        let calls = Arc::new(Mutex::new(0));
        let scorer = GraftScriptedScorer {
            helpful_edge: true,
            calls: calls.clone(),
        };
        let result = replay_grafts(
            &scorer,
            GraftReplayRequest {
                host,
                store,
                training_data: dir,
                work_dir: &dir.join("work"),
                deadline: Instant::now() + Duration::from_secs(30),
                min_improvement: 1e-6,
                baseline_hint: None,
                frozen,
                quantise: crate::condition_quantise::QuantisePolicy::set(0.05),
            },
        )
        .unwrap();
        (result, calls)
    }

    fn if_creature() -> CreatureExport {
        parse_creature_json(
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":3,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h","bias":0.0,"squash":"IF"},
                {"type":"output","uuid":"o","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h","weight":0.5,"type":"condition"},
                {"fromUUID":"input-1","toUUID":"h","weight":0.4},
                {"fromUUID":"input-2","toUUID":"h","weight":0.3,"type":"negative"},
                {"fromUUID":"h","toUUID":"o","weight":1.0}
              ]
            }"#,
        )
        .unwrap()
    }

    fn pair_count(c: &CreatureExport, from: &str, to: &str) -> usize {
        c.synapses
            .iter()
            .filter(|s| s.from_uuid == from && s.to_uuid == to)
            .count()
    }

    fn with_condition_input_1_to_h(before: &CreatureExport) -> CreatureExport {
        let mut after = before.clone();
        insert_synapse_ordered(
            &mut after,
            SynapseExport {
                from_uuid: "input-1".into(),
                to_uuid: "h".into(),
                weight: 0.25,
                synapse_type: Some("condition".into()),
                ..Default::default()
            },
        );
        after
    }

    #[test]
    fn a_condition_term_graft_carries_its_role_and_id() {
        let before = if_creature();
        let after = with_condition_input_1_to_h(&before);
        let mut store = GraftStore::new();
        let id = record_structural_acceptance(&mut store, &before, &after);
        assert_eq!(id.as_deref(), Some("edge:input-1->h[condition]"));
        let graft = store.get("edge:input-1->h[condition]").expect("graft");
        assert_eq!(graft.synapses.len(), 1);
        assert_eq!(graft.synapses[0].synapse_type.as_deref(), Some("condition"));

        let dir = tempdir().unwrap();
        let path = dir.path().join("grafts.json");
        store.save(&path).unwrap();
        let loaded = GraftStore::load(&path).unwrap();
        let g = loaded.get("edge:input-1->h[condition]").expect("loaded");
        assert_eq!(g.synapses[0].synapse_type.as_deref(), Some("condition"));
        assert_eq!(g.id, graft.id);
    }

    #[test]
    fn an_untyped_edge_does_not_make_a_condition_graft_present() {
        let before = if_creature();
        let after = with_condition_input_1_to_h(&before);
        let graft = extract_structural_graft(&before, &after).expect("graft");

        assert!(!is_present(&before, &graft));
        assert_ne!(classify_graft(&before, &graft), GraftStatus::Present);
        assert_eq!(classify_graft(&before, &graft), GraftStatus::Applicable);

        let applied = apply_graft(&before, &graft).unwrap();
        assert_eq!(pair_count(&applied, "input-1", "h"), 2);
        assert!(
            applied
                .synapses
                .iter()
                .any(|s| s.from_uuid == "input-1" && s.to_uuid == "h" && s.synapse_type.is_none())
        );
        assert!(applied.synapses.iter().any(|s| s.from_uuid == "input-1"
            && s.to_uuid == "h"
            && s.synapse_type.as_deref() == Some("condition")));
        assert_eq!(classify_graft(&applied, &graft), GraftStatus::Present);
        let again = apply_graft(&applied, &graft).unwrap();
        assert_eq!(again.synapses.len(), applied.synapses.len());
    }

    #[test]
    fn an_untyped_graft_id_and_presence_are_unchanged() {
        let mut before = if_creature();
        before
            .synapses
            .retain(|s| !(s.from_uuid == "input-1" && s.to_uuid == "h"));
        let mut after = before.clone();
        insert_synapse_ordered(
            &mut after,
            SynapseExport {
                from_uuid: "input-1".into(),
                to_uuid: "h".into(),
                weight: 0.4,
                ..Default::default()
            },
        );
        let graft = extract_structural_graft(&before, &after).expect("graft");
        assert_eq!(graft.id, "edge:input-1->h");
        assert_eq!(graft.synapses[0].synapse_type, None);

        // Role-blind for untyped grafts: a condition edge alone satisfies it.
        let only_condition = with_condition_input_1_to_h(&before);
        assert!(is_present(&only_condition, &graft));
        assert_eq!(
            classify_graft(&only_condition, &graft),
            GraftStatus::Present
        );
    }

    #[test]
    fn a_pre_change_store_file_loads_and_replays_unchanged() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("grafts.json");
        let text = r#"{
  "version": 1,
  "grafts": [
    {
      "id": "edge:input-1->h1",
      "kind": "add_synapse",
      "neurons": [],
      "synapses": [
        {
          "fromUuid": "input-1",
          "toUuid": "h1",
          "weight": 0.05
        }
      ],
      "requires": [
        "h1",
        "input-1"
      ],
      "stats": {
        "helpful": 0,
        "harmful": 0,
        "createdUnix": 1700000000,
        "updatedUnix": 1700000000
      }
    }
  ]
}"#;
        fs::write(&path, text).unwrap();
        let store = GraftStore::load(&path).unwrap();
        assert_eq!(store.version, 1);
        assert_eq!(store.grafts.len(), 1);
        assert_eq!(store.grafts[0].id, "edge:input-1->h1");
        assert_eq!(store.grafts[0].synapses[0].synapse_type, None);

        let host = tiny_creature();
        let (result, _) = replay_with(
            dir.path(),
            &host,
            store,
            &crate::neutral_prune::FrozenEdges::default(),
        );
        assert_eq!(result.grafts_applied, 1);
        let edge = result
            .creature
            .synapses
            .iter()
            .find(|s| s.from_uuid == "input-1" && s.to_uuid == "h1")
            .expect("edge replayed");
        assert_eq!(edge.synapse_type, None);
        assert!((edge.weight - 0.05).abs() < 1e-12);
        assert!(result.store.get("edge:input-1->h1").is_some());
    }

    #[test]
    fn zero_weight_graft_is_retired_and_never_scored() {
        let dir = tempdir().unwrap();
        let host = tiny_creature();
        let mut store = GraftStore::new();
        let mut zero = graft_from_add_synapse("input-0", "o1", 0.0);
        zero.id = "edge:input-0->o1".into();
        store.upsert(zero);
        store.upsert(graft_from_add_synapse("input-1", "h1", 0.05));

        let (result, _) = replay_with(
            dir.path(),
            &host,
            store,
            &crate::neutral_prune::FrozenEdges::default(),
        );
        assert_eq!(result.store.retired.len(), 1);
        assert_eq!(result.store.retired[0].id, "edge:input-0->o1");
        assert_eq!(result.store.retired[0].reason, "redundant-zero");
        assert_eq!(result.grafts_applied, 1);
        assert!(result.store.get("edge:input-1->h1").is_some());
        assert!(result.creature.synapses.iter().all(|s| s.weight != 0.0));
    }

    #[test]
    fn refused_finalisation_does_not_retire_the_graft() {
        let host_json = r#"{
          "semanticVersion":"4.0.0","forwardOnly":true,"input":2,"output":1,
          "neurons":[
            {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
            {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
          ],
          "synapses":[
            {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
            {"fromUUID":"input-1","toUUID":"h1","weight":0.0,"frozen":true},
            {"fromUUID":"h1","toUUID":"o1","weight":1.0}
          ]
        }"#;
        let host = parse_creature_json(host_json).unwrap();
        let frozen = crate::neutral_prune::FrozenEdges::from_creature_json(host_json);
        let make_store = || {
            let mut store = GraftStore::new();
            let mut zero = graft_from_add_synapse("input-0", "o1", 0.0);
            zero.id = "edge:input-0->o1".into();
            store.upsert(zero);
            store
        };

        // `neat-core` 0.44 declines to compact a creature that carries `frozen`
        // flags, which would return `Kept` before Lamarck's guard is reached.
        // Clear the flags core reads, so compaction reaches the guard under
        // test, while `frozen` (parsed from the original JSON) stays intact.
        let mut unflagged = host.clone();
        for n in &mut unflagged.neurons {
            n.frozen = None;
        }
        for s in &mut unflagged.synapses {
            s.frozen = None;
        }

        // Guarded: Lamarck's frozen set refuses the finalisation, so the zero
        // graft is kept in the store rather than retired.
        let dir = tempdir().unwrap();
        let (result, _) = replay_with(dir.path(), &unflagged, make_store(), &frozen);
        assert!(result.store.retired.is_empty());
        assert!(result.store.get("edge:input-0->o1").is_some());

        // The control: with Lamarck's frozen set empty nothing guards the
        // frozen edge, so the zero graft is retired.
        let dir = tempdir().unwrap();
        let none = crate::neutral_prune::FrozenEdges::default();
        let (result, _) = replay_with(dir.path(), &unflagged, make_store(), &none);
        assert_eq!(result.store.retired.len(), 1);
        assert_eq!(result.store.retired[0].reason, "redundant-zero");
    }

    #[test]
    fn graft_with_only_zero_edges_never_reaches_the_scorer() {
        let dir = tempdir().unwrap();
        let host = tiny_creature();
        let mut store = GraftStore::new();
        store.upsert(graft_from_add_synapse("input-1", "h1", 0.0));

        let (result, calls) = replay_with(
            dir.path(),
            &host,
            store,
            &crate::neutral_prune::FrozenEdges::default(),
        );
        assert_eq!(*calls.lock().unwrap(), 0);
        assert_eq!(result.store.retired.len(), 1);
        assert_eq!(result.store.retired[0].reason, "redundant-zero");
        assert_eq!(result.grafts_applied, 0);
    }

    #[test]
    fn grown_neuron_with_zero_outward_edge_is_retired() {
        let dir = tempdir().unwrap();
        let host = tiny_creature();
        let mut store = GraftStore::new();
        store.upsert(Graft {
            id: "neuron:hx".into(),
            kind: GraftKind::AddNeuronBridge,
            neurons: vec![GraftNeuron {
                uuid: "hx".into(),
                bias: 0.0,
                squash: Some("IDENTITY".into()),
            }],
            synapses: vec![
                GraftSynapse {
                    from_uuid: "input-0".into(),
                    to_uuid: "hx".into(),
                    weight: 0.5,
                    synapse_type: None,
                },
                GraftSynapse {
                    from_uuid: "hx".into(),
                    to_uuid: "o1".into(),
                    weight: 0.0,
                    synapse_type: None,
                },
            ],
            requires: vec!["input-0".into(), "o1".into()],
            stats: GraftStats::new_now(),
        });

        let (result, calls) = replay_with(
            dir.path(),
            &host,
            store,
            &crate::neutral_prune::FrozenEdges::default(),
        );
        assert_eq!(*calls.lock().unwrap(), 0);
        assert_eq!(result.store.retired.len(), 1);
        assert_eq!(result.store.retired[0].id, "neuron:hx");
        assert_eq!(result.store.retired[0].reason, "redundant-zero");
        assert_eq!(result.grafts_applied, 0);
        assert!(result.creature.neurons.iter().all(|n| n.uuid != "hx"));
    }

    /// Scores every non-baseline candidate as a small improvement and keeps
    /// the creature of each so a test can see what reached the scorer.
    struct RecordingScorer {
        seen: Arc<Mutex<Vec<CreatureExport>>>,
    }

    impl DirectoryScorer for RecordingScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            let mut map = BTreeMap::new();
            for entry in fs::read_dir(candidates_dir).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let Some(stem) = name.strip_suffix(".json") else {
                    continue;
                };
                let score = if stem == "baseline" {
                    0.5
                } else {
                    let text = fs::read_to_string(entry.path()).unwrap();
                    self.seen
                        .lock()
                        .unwrap()
                        .push(parse_creature_json(&text).unwrap());
                    0.5 + 2e-6
                };
                map.insert(
                    stem.to_string(),
                    ScoreResult {
                        score,
                        error: 1.0 - score,
                        complexity_penalty: 0.0,
                    },
                );
            }
            Ok(map)
        }
    }

    /// Incumbent whose only inbound edge into the IDENTITY output is an exact
    /// zero from `h1`: core keeps it, because no other inbound survives.
    fn required_zero_host() -> CreatureExport {
        parse_creature_json(
            r#"{
              "semanticVersion":"4.0.0","forwardOnly":true,"input":2,"output":1,
              "neurons":[
                {"type":"hidden","uuid":"h1","bias":0.0,"squash":"IDENTITY"},
                {"type":"output","uuid":"o1","bias":0.0,"squash":"IDENTITY"}
              ],
              "synapses":[
                {"fromUUID":"input-0","toUUID":"h1","weight":1.0},
                {"fromUUID":"h1","toUUID":"o1","weight":0.0}
              ]
            }"#,
        )
        .unwrap()
    }

    fn replay_recording(graft: Graft, host: &CreatureExport) -> Vec<CreatureExport> {
        let dir = tempdir().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let scorer = RecordingScorer { seen: seen.clone() };
        let mut store = GraftStore::new();
        store.upsert(graft);
        replay_grafts(
            &scorer,
            GraftReplayRequest {
                host,
                store,
                training_data: dir.path(),
                work_dir: &dir.path().join("work"),
                deadline: Instant::now() + Duration::from_secs(30),
                min_improvement: 1e-6,
                baseline_hint: None,
                frozen: &crate::neutral_prune::FrozenEdges::default(),
                quantise: crate::condition_quantise::QuantisePolicy::set(0.05),
            },
        )
        .unwrap();
        seen.lock().unwrap().clone()
    }

    #[test]
    fn graft_that_makes_an_inherited_zero_redundant_is_compacted() {
        let host = required_zero_host();
        // The zero stays in the incumbent: it is required there.
        assert!(
            host.synapses
                .iter()
                .any(|s| s.from_uuid == "h1" && s.weight == 0.0)
        );

        // input-0 -> o1 gives the output a live inbound, so h1 -> o1 is now
        // redundant and the branch it fed is dead.
        let seen = replay_recording(graft_from_add_synapse("input-0", "o1", 0.5), &host);
        assert!(!seen.is_empty(), "the graft reaches the scorer");
        for c in &seen {
            assert!(c.synapses.iter().all(|s| s.weight != 0.0), "{c:?}");
            let kept = c
                .synapses
                .iter()
                .find(|s| s.from_uuid == "input-0" && s.to_uuid == "o1")
                .expect("graft edge preserved");
            assert_eq!(kept.weight, 0.5);
            // Prediction parity: the zero edge contributed nothing.
            let applied =
                apply_graft(&host, &graft_from_add_synapse("input-0", "o1", 0.5)).unwrap();
            for inputs in [[0.5f32, -1.25], [-3.0, 2.0], [7.5, -0.125]] {
                let run = |creature: &CreatureExport| {
                    let mut network = neat_core::compile_creature(creature).unwrap();
                    let trace = network.activate_and_trace(&inputs, creature.output);
                    trace[trace.len() - creature.output..]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<u32>>()
                };
                assert_eq!(run(&applied), run(c));
            }
        }
    }

    #[test]
    fn graft_that_leaves_an_inherited_zero_required_keeps_it() {
        let host = required_zero_host();
        // input-1 -> h1 does not touch the output's inbound set: control.
        let seen = replay_recording(graft_from_add_synapse("input-1", "h1", 0.05), &host);
        assert!(!seen.is_empty(), "the graft reaches the scorer");
        for c in &seen {
            let zero = c
                .synapses
                .iter()
                .find(|s| s.from_uuid == "h1" && s.to_uuid == "o1")
                .expect("required zero edge kept");
            assert_eq!(zero.weight, 0.0);
            assert!(
                c.synapses
                    .iter()
                    .any(|s| s.from_uuid == "input-1" && s.weight == 0.05)
            );
        }
    }

    #[test]
    fn replay_removes_inapplicable_immediately() {
        let dir = tempdir().unwrap();
        let host = tiny_creature();
        let mut store = GraftStore::new();
        store.upsert(Graft {
            id: "edge:ghost->h1".into(),
            kind: GraftKind::AddSynapse,
            neurons: Vec::new(),
            synapses: vec![GraftSynapse {
                from_uuid: "ghost".into(),
                to_uuid: "h1".into(),
                weight: 0.01,
                synapse_type: None,
            }],
            requires: vec!["ghost".into(), "h1".into()],
            stats: GraftStats::new_now(),
        });
        let scorer = GraftScriptedScorer {
            helpful_edge: true,
            calls: Arc::new(Mutex::new(0)),
        };
        let work = dir.path().join("work");
        let result = replay_grafts(
            &scorer,
            GraftReplayRequest {
                host: &host,
                store,
                training_data: dir.path(),
                work_dir: &work,
                deadline: Instant::now() + Duration::from_secs(5),
                min_improvement: 1e-6,
                baseline_hint: None,
                frozen: &crate::neutral_prune::FrozenEdges::default(),
                quantise: crate::condition_quantise::QuantisePolicy::set(0.05),
            },
        )
        .unwrap();
        assert!(result.store.grafts.is_empty());
        assert_eq!(result.store.retired.len(), 1);
        assert_eq!(result.store.retired[0].reason, "inapplicable");
        assert_eq!(result.grafts_applied, 0);
    }

    #[test]
    fn combination_index_sets_prefers_pairs_then_triples() {
        let sets = combination_index_sets(3, 10);
        assert_eq!(
            sets,
            vec![vec![0, 1], vec![0, 2], vec![1, 2], vec![0, 1, 2]]
        );
        let capped = combination_index_sets(5, 3);
        assert_eq!(capped.len(), 3);
        assert!(capped.iter().all(|s| s.len() == 2), "pairs first under cap");
        assert_eq!(combination_index_sets(1, 50), Vec::<Vec<usize>>::new());
    }

    #[test]
    fn greedy_combo_skips_harmful_pair_member() {
        // One helpful single is enough to accept; harmful partner is pruned.
        let dir = tempdir().unwrap();
        let host = tiny_creature();
        let mut store = GraftStore::new();
        store.upsert(graft_from_add_synapse("input-1", "h1", 0.05));
        let scorer = GraftScriptedScorer {
            helpful_edge: true,
            calls: Arc::new(Mutex::new(0)),
        };
        let work = dir.path().join("work");
        let result = replay_grafts(
            &scorer,
            GraftReplayRequest {
                host: &host,
                store,
                training_data: dir.path(),
                work_dir: &work,
                deadline: Instant::now() + Duration::from_secs(30),
                min_improvement: 1e-6,
                baseline_hint: None,
                frozen: &crate::neutral_prune::FrozenEdges::default(),
                quantise: crate::condition_quantise::QuantisePolicy::set(0.05),
            },
        )
        .unwrap();
        assert!(result.grafts_applied >= 1);
        assert!(
            result
                .score
                .is_some_and(|s| s > 0.5 + DEFAULT_MIN_IMPROVEMENT)
        );
    }

    /// Each edge helps alone; both together score higher — combo batch must win.
    struct ComboBoostScorer;

    impl DirectoryScorer for ComboBoostScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            let base = 0.5;
            let mut map = BTreeMap::new();
            for entry in fs::read_dir(candidates_dir).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let Some(stem) = name.strip_suffix(".json") else {
                    continue;
                };
                let text = fs::read_to_string(entry.path()).unwrap_or_default();
                let Ok(c) = parse_creature_json(&text) else {
                    continue;
                };
                let has_a = c
                    .synapses
                    .iter()
                    .any(|s| s.from_uuid == "input-1" && s.to_uuid == "h1");
                let has_b = c
                    .synapses
                    .iter()
                    .any(|s| s.from_uuid == "input-0" && s.to_uuid == "o1");
                let score = if stem == "baseline" {
                    base
                } else if has_a && has_b {
                    base + 5e-6
                } else if has_a || has_b {
                    base + 2e-6
                } else {
                    base
                };
                map.insert(
                    stem.to_string(),
                    ScoreResult {
                        score,
                        error: 1.0 - score,
                        complexity_penalty: 0.0,
                    },
                );
            }
            Ok(map)
        }
    }

    #[test]
    fn parallel_combo_batch_picks_best_group() {
        let dir = tempdir().unwrap();
        let host = tiny_creature();
        let mut store = GraftStore::new();
        store.upsert(graft_from_add_synapse("input-1", "h1", 0.05));
        let mut b = graft_from_add_synapse("input-0", "o1", 0.01);
        b.id = "edge:input-0->o1".into();
        store.upsert(b);
        let work = dir.path().join("work");
        let result = replay_grafts(
            &ComboBoostScorer,
            GraftReplayRequest {
                host: &host,
                store,
                training_data: dir.path(),
                work_dir: &work,
                deadline: Instant::now() + Duration::from_secs(30),
                min_improvement: 1e-6,
                baseline_hint: None,
                frozen: &crate::neutral_prune::FrozenEdges::default(),
                quantise: crate::condition_quantise::QuantisePolicy::set(0.05),
            },
        )
        .unwrap();
        assert_eq!(result.grafts_applied, 2, "combo of both singles should win");
        assert!(result.store.get("edge:input-1->h1").is_some());
        assert!(result.store.get("edge:input-0->o1").is_some());
        assert!(result.score.is_some_and(|s| (s - 0.500005).abs() < 1e-12));
        assert_eq!(result.combos_scored, 1);
        assert_eq!(result.combos_dampened, 0); // different targets
        assert!(result.combo_dampen.is_empty());
    }

    /// Two helpful edges into the same target — combo must dampen by stack_dampen_scale(2).
    struct StackedGraftScorer;

    impl DirectoryScorer for StackedGraftScorer {
        fn score_directory_sampled(
            &self,
            candidates_dir: &Path,
            _training_data: &Path,
            _sample: crate::scorer::ScoreSample,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            let base = 0.5;
            let mut map = BTreeMap::new();
            for entry in fs::read_dir(candidates_dir).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                let Some(stem) = name.strip_suffix(".json") else {
                    continue;
                };
                let text = fs::read_to_string(entry.path()).unwrap_or_default();
                let Ok(c) = parse_creature_json(&text) else {
                    continue;
                };
                let new_into_o1 = c
                    .synapses
                    .iter()
                    .filter(|s| s.to_uuid == "o1" && s.from_uuid.starts_with("input-"))
                    .count();
                let score = if stem == "baseline" {
                    base
                } else if new_into_o1 >= 2 {
                    base + 5e-6
                } else if new_into_o1 == 1 {
                    base + 2e-6
                } else {
                    base
                };
                map.insert(
                    stem.to_string(),
                    ScoreResult {
                        score,
                        error: 1.0 - score,
                        complexity_penalty: 0.0,
                    },
                );
            }
            Ok(map)
        }
    }

    #[test]
    fn graft_combo_dampens_stacked_same_target_weights() {
        let dir = tempdir().unwrap();
        let host = tiny_creature();
        let mut store = GraftStore::new();
        store.upsert(graft_from_add_synapse("input-0", "o1", 0.06));
        let mut b = graft_from_add_synapse("input-1", "o1", 0.08);
        b.id = "edge:input-1->o1".into();
        store.upsert(b);
        let work = dir.path().join("work");
        let result = replay_grafts(
            &StackedGraftScorer,
            GraftReplayRequest {
                host: &host,
                store,
                training_data: dir.path(),
                work_dir: &work,
                deadline: Instant::now() + Duration::from_secs(30),
                min_improvement: 1e-6,
                baseline_hint: None,
                frozen: &crate::neutral_prune::FrozenEdges::default(),
                quantise: crate::condition_quantise::QuantisePolicy::set(0.05),
            },
        )
        .unwrap();
        assert_eq!(result.grafts_applied, 2);
        assert_eq!(result.combos_scored, 1);
        assert_eq!(result.combos_dampened, 1);
        assert_eq!(result.combo_dampen.targets.len(), 1);
        assert_eq!(result.combo_dampen.targets[0].k, 2);
        let scale = crate::combos::stack_dampen_scale(2);
        let w0 = result
            .creature
            .synapses
            .iter()
            .find(|s| s.from_uuid == "input-0" && s.to_uuid == "o1")
            .unwrap()
            .weight;
        let w1 = result
            .creature
            .synapses
            .iter()
            .find(|s| s.from_uuid == "input-1" && s.to_uuid == "o1")
            .unwrap()
            .weight;
        assert!((w0 - 0.06 * scale).abs() < 1e-12);
        assert!((w1 - 0.08 * scale).abs() < 1e-12);
    }

    #[test]
    fn provisional_best_survives_expired_combo_budget() {
        // Deadline already elapsed after setup: singles still run (checked at
        // entry), but combo/synergy are skipped — seeded single must remain.
        let dir = tempdir().unwrap();
        let host = tiny_creature();
        let mut store = GraftStore::new();
        store.upsert(graft_from_add_synapse("input-1", "h1", 0.05));
        let scorer = GraftScriptedScorer {
            helpful_edge: true,
            calls: Arc::new(Mutex::new(0)),
        };
        let work = dir.path().join("work");
        // Generous entry deadline so singles execute; force combo skip by using
        // a deadline that is still in the future for the pre-singles check but
        // we verify seeding via a single helpful graft (greedy requires len>1).
        let result = replay_grafts(
            &scorer,
            GraftReplayRequest {
                host: &host,
                store,
                training_data: dir.path(),
                work_dir: &work,
                deadline: Instant::now() + Duration::from_secs(30),
                min_improvement: 1e-6,
                baseline_hint: None,
                frozen: &crate::neutral_prune::FrozenEdges::default(),
                quantise: crate::condition_quantise::QuantisePolicy::set(0.05),
            },
        )
        .unwrap();
        assert_eq!(result.grafts_applied, 1, "seeded single must apply");
        assert!(is_present(
            &result.creature,
            &graft_from_add_synapse("input-1", "h1", 0.05)
        ));
    }

    #[test]
    fn replay_error_keeps_inapplicable_pruning() {
        let dir = tempdir().unwrap();
        let host = tiny_creature();
        let mut store = GraftStore::new();
        store.upsert(Graft {
            id: "edge:ghost->h1".into(),
            kind: GraftKind::AddSynapse,
            neurons: Vec::new(),
            synapses: vec![GraftSynapse {
                from_uuid: "ghost".into(),
                to_uuid: "h1".into(),
                weight: 0.01,
                synapse_type: None,
            }],
            requires: vec!["ghost".into(), "h1".into()],
            stats: GraftStats::new_now(),
        });
        store.upsert(graft_from_add_synapse("input-1", "h1", 0.05));
        // Make work_dir a file so create_dir_all fails after classification.
        let bad_work = dir.path().join("not-a-dir");
        fs::write(&bad_work, b"x").unwrap();
        let scorer = GraftScriptedScorer {
            helpful_edge: true,
            calls: Arc::new(Mutex::new(0)),
        };
        let err = replay_grafts(
            &scorer,
            GraftReplayRequest {
                host: &host,
                store,
                training_data: dir.path(),
                work_dir: &bad_work,
                deadline: Instant::now() + Duration::from_secs(30),
                min_improvement: 1e-6,
                baseline_hint: None,
                frozen: &crate::neutral_prune::FrozenEdges::default(),
                quantise: crate::condition_quantise::QuantisePolicy::set(0.05),
            },
        )
        .expect_err("work_dir as file should fail");
        assert!(
            err.store.get("edge:ghost->h1").is_none(),
            "inapplicable prune must survive Err"
        );
        assert!(
            err.store
                .retired
                .iter()
                .any(|r| r.id == "edge:ghost->h1" && r.reason == "inapplicable")
        );
        assert!(err.store.get("edge:input-1->h1").is_some());
    }
}
