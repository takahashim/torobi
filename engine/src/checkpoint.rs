//! Writing and reading a run's state.
//!
//! The format is the one docs/plan.md section 11.2 specifies:
//!
//! ```text
//! checkpoint/000042/
//! ├── manifest.json
//! ├── graph.json
//! ├── parameters.safetensors
//! ├── random.safetensors
//! └── optimizer.safetensors     (absent for an optimizer with no slots)
//! ```
//!
//! Three rules give it its value. It is written to a temporary directory
//! and renamed into place, so an interrupted write leaves no
//! half-checkpoint. It is read back against the manifest (the config's
//! digest, every parameter's path, shape and dtype, the optimizer's kind)
//! so a mismatch is refused rather than silently absorbed. And it carries
//! the description itself, not only its digest: a digest names a
//! GraphConfig, it does not reconstruct one, and a checkpoint nobody can
//! read without the run that wrote it is a run checkpoint in name only.
//!
//! What the engine does not know is carried opaquely. Epoch, batch
//! position, sampler state and dataset identity belong to whoever owns the
//! data, which is never this crate (docs/plan.md section 5A.2); they
//! travel in `run`, which is written verbatim and handed back verbatim.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::backend::{Backend, Value};
use crate::optimizer::{Config as OptimizerConfig, Moments, Optimizer};
use crate::plan::Plan;
use crate::tensor::dtype_spelling;

pub const SCHEMA_VERSION: u32 = 2;

/// The file the GraphConfig is written to, beside the manifest.
pub const GRAPH_FILE: &str = "graph.json";

/// What a checkpoint claims about itself. Everything here is checked on the
/// way back in.
#[derive(Serialize, Deserialize)]
pub struct Manifest {
    pub schema_version: u32,
    /// The GraphConfig this state belongs to. A checkpoint restored into a
    /// different description is not a resumed run.
    pub config_digest: String,
    /// Which meaning of the ops the description was written against.
    pub semantics_version: u32,
    pub step: usize,
    pub optimizer: OptimizerConfig,
    /// Steps the optimizer has taken, which is not the same as `step` once
    /// a run resumes: bias correction depends on it.
    pub optimizer_steps: u64,
    /// The seed the RNG was started from. The key itself is a tensor, and
    /// lives in random.safetensors.
    pub seed: u64,
    pub parameters: Vec<ParameterEntry>,
    pub build: serde_json::Value,
    /// The machine this was written on.
    pub platform: serde_json::Value,
    /// Whatever the caller wanted recorded: epoch, batch position, sampler
    /// state, dataset identity, the Ruby side's own versions. Not
    /// interpreted here, and handed back unchanged on the way out.
    #[serde(default)]
    pub run: serde_json::Value,
}

#[derive(Serialize, Deserialize)]
pub struct ParameterEntry {
    pub path: String,
    pub shape: Vec<i32>,
    /// Checked on the way back in: a parameter restored at another
    /// precision is not the parameter that was saved.
    pub dtype: String,
    pub trained: bool,
    /// Whether the parameter's values are in parameters.safetensors. A light
    /// checkpoint keeps only the trained ones; the rest are what the
    /// session was opened with, and restoring leaves them as they are.
    #[serde(default = "saved_by_default")]
    pub saved: bool,
}

fn saved_by_default() -> bool {
    true
}

/// The state a checkpoint holds, on its way in or out.
pub struct State<'a, V> {
    pub config_digest: &'a str,
    /// The GraphConfig itself, as the caller handed it over. Its digest
    /// must be `config_digest`, which the read-back check confirms.
    pub graph_json: &'a str,
    pub semantics_version: u32,
    pub step: usize,
    pub optimizer: &'a OptimizerConfig,
    pub optimizer_steps: u64,
    /// Every parameter, by qualified path, in declaration order.
    pub parameters: Vec<(String, &'a V)>,
    /// Which of them are differentiated, as positions into `parameters`.
    pub argnums: &'a [i32],
    /// The optimizer's slots, parallel to `argnums`.
    pub slots: Option<(&'a [V], &'a [V])>,
    /// The RNG key, so a resumed run draws what a continuous one would.
    pub rng: &'a V,
    pub seed: u64,
    /// The caller's own record, written verbatim.
    pub run: serde_json::Value,
    /// Write only the trained parameters (and the optimizer's slots, which
    /// are for those alone). What a LoRA run changes is a few megabytes of
    /// a model of gigabytes, and every other parameter is the one it was
    /// opened with: written again at every checkpoint, it is the cost.
    pub light: bool,
}

impl Manifest {
    /// What a checkpoint claims, read off the state it is being written
    /// from.
    fn of<V: Value>(state: &State<'_, V>) -> Result<Self> {
        Ok(Self {
            schema_version: SCHEMA_VERSION,
            config_digest: state.config_digest.to_string(),
            semantics_version: state.semantics_version,
            step: state.step,
            optimizer: state.optimizer.clone(),
            optimizer_steps: state.optimizer_steps,
            seed: state.seed,
            parameters: state
                .parameters
                .iter()
                .enumerate()
                .map(|(i, (path, array))| {
                    let dtype = dtype_spelling(array.dtype()).with_context(|| {
                        format!(
                            "parameter {path:?} holds {:?}, which the graph vocabulary \
                             cannot name; a checkpoint that recorded it could not be \
                             read back into any graph",
                            array.dtype()
                        )
                    })?;
                    Ok(ParameterEntry {
                        path: path.clone(),
                        shape: array.shape().to_vec(),
                        dtype: dtype.to_string(),
                        trained: state.argnums.contains(&(i as i32)),
                        saved: !state.light || state.argnums.contains(&(i as i32)),
                    })
                })
                .collect::<Result<_>>()?,
            build: crate::build_info(),
            platform: platform(),
            run: state.run.clone(),
        })
    }
}

/// Writes a checkpoint, atomically. Returns where it landed.
///
/// Three steps, and the order is the point: lay the whole thing out
/// somewhere it does not yet count, read it back, and only then let it
/// take the name.
pub fn write<B: Backend>(
    b: &B,
    dir: impl AsRef<Path>,
    state: State<'_, B::Value>,
) -> Result<PathBuf> {
    let dir = dir.as_ref();
    let staging = dir.with_extension("writing");
    if staging.exists() {
        std::fs::remove_dir_all(&staging).ok();
    }
    std::fs::create_dir_all(&staging)
        .with_context(|| format!("creating {}", staging.display()))?;

    lay_out(b, &staging, &state)?;
    // Nothing claims the name before it reads back: the manifest parses,
    // every tensor loads, and each one is what the manifest says.
    read(b, &staging).context("the checkpoint just written does not read back")?;
    publish(&staging, dir)?;
    Ok(dir.to_path_buf())
}

/// Writes the five files into a directory that does not count yet.
fn lay_out<B: Backend>(b: &B, staging: &Path, state: &State<'_, B::Value>) -> Result<()> {
    std::fs::write(staging.join(GRAPH_FILE), state.graph_json).context("writing the graph")?;

    let parameters: Vec<(&str, &B::Value)> = state
        .parameters
        .iter()
        .enumerate()
        .filter(|(i, _)| !state.light || state.argnums.contains(&(*i as i32)))
        .map(|(_, (path, array))| (path.as_str(), *array))
        .collect();
    b.save_safetensors(&parameters, None, &staging.join("parameters.safetensors"))
        .context("writing parameters")?;

    if let Some((m, v)) = state.slots {
        let named: Vec<(String, &B::Value)> = state
            .argnums
            .iter()
            .enumerate()
            .flat_map(|(slot, &i)| {
                let path = &state.parameters[i as usize].0;
                [(format!("m/{path}"), &m[slot]), (format!("v/{path}"), &v[slot])]
            })
            .collect();
        let named: Vec<(&str, &B::Value)> = named.iter().map(|(k, a)| (k.as_str(), *a)).collect();
        b.save_safetensors(&named, None, &staging.join("optimizer.safetensors"))
            .context("writing optimizer state")?;
    }

    b.save_safetensors(
        &[("key", state.rng)],
        None,
        &staging.join("random.safetensors"),
    )
    .context("writing the RNG state")?;

    std::fs::write(
        staging.join("manifest.json"),
        serde_json::to_vec_pretty(&Manifest::of(state)?)?,
    )
    .context("writing the manifest")
}

/// Lets a finished directory take the name, and makes that durable.
///
/// A rename over an existing directory is not atomic on this platform: the
/// old one has to go first, and a stop in between would leave neither. So
/// the previous checkpoint is moved aside, the new one takes the name in
/// one rename, and only then is the old one dropped.
fn publish(staging: &Path, dir: &Path) -> Result<()> {
    sync_dir(staging)?;

    let displaced = if dir.exists() {
        let aside = dir.with_extension("replaced");
        if aside.exists() {
            std::fs::remove_dir_all(&aside).ok();
        }
        std::fs::rename(dir, &aside)
            .with_context(|| format!("moving {} aside", dir.display()))?;
        Some(aside)
    } else {
        None
    };
    std::fs::rename(staging, dir)
        .with_context(|| format!("renaming {} into place", staging.display()))?;
    if let Some(aside) = displaced {
        std::fs::remove_dir_all(aside).ok();
    }
    if let Some(parent) = dir.parent() {
        sync_dir(parent).ok();
    }
    Ok(())
}

/// Asks the filesystem to make a directory's entries durable, so that a
/// checkpoint that exists after a crash is one that reads back.
fn sync_dir(dir: &Path) -> Result<()> {
    let handle = std::fs::File::open(dir).with_context(|| format!("opening {}", dir.display()))?;
    handle
        .sync_all()
        .with_context(|| format!("syncing {}", dir.display()))
}

/// The machine, for a checkpoint carried between them.
fn platform() -> serde_json::Value {
    serde_json::json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
    })
}

/// What a checkpoint says about itself, as JSON: for a caller deciding
/// which one to resume from, without opening it into a session.
pub fn read_manifest_json(dir: &str) -> Result<String> {
    Ok(serde_json::to_string(&read_manifest(dir)?)?)
}

pub fn read_manifest(dir: impl AsRef<Path>) -> Result<Manifest> {
    let path = dir.as_ref().join("manifest.json");
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("reading {}", path.display()))?;
    let manifest: Manifest = serde_json::from_str(&text)
        .with_context(|| format!("parsing {}", path.display()))?;
    anyhow::ensure!(
        manifest.schema_version == SCHEMA_VERSION,
        "checkpoint schema {} is not {}",
        manifest.schema_version,
        SCHEMA_VERSION
    );
    Ok(manifest)
}

/// What a checkpoint holds, read back.
pub struct Loaded<V> {
    pub manifest: Manifest,
    pub parameters: HashMap<String, V>,
    /// (m, v) by parameter path. Empty when the optimizer has no slots.
    pub slots: HashMap<String, (V, V)>,
    pub rng: Option<V>,
}

/// The run a checkpoint is being restored into: what it has to match.
pub struct Run<'a, B: Backend> {
    pub plan: &'a Plan,
    pub params: &'a [B::Value],
    pub argnums: &'a [i32],
    pub optimizer: &'a Optimizer<B>,
}

/// A checkpoint that has been read and found to belong to the run.
///
/// Exists only after every check has passed, which is what makes
/// `TrainState::restore` a commit rather than a sequence of hopes.
pub struct Accepted<V> {
    pub params: Vec<V>,
    pub moments: Moments<V>,
    pub rng: V,
    pub seed: u64,
    pub step: usize,
    pub optimizer_steps: u64,
    /// What the caller recorded alongside, handed back unchanged.
    pub run: String,
}

/// Whether a checkpoint belongs to a run is a question about the
/// checkpoint's contents, asked here beside the code that writes and reads
/// them; the training state only commits what passes.
impl<V: Value> Loaded<V> {
    /// Checks all of this checkpoint against the run that would restore
    /// it, and hands back what it would restore. Touches nothing.
    pub fn accept<B: Backend<Value = V>>(&self, run: &Run<'_, B>) -> Result<Accepted<V>> {
        let (plan, manifest) = (run.plan, &self.manifest);
        anyhow::ensure!(
            manifest.config_digest == plan.config_digest,
            "this checkpoint belongs to another graph (digest {}, not {})",
            &manifest.config_digest[..12.min(manifest.config_digest.len())],
            &plan.config_digest[..12]
        );
        anyhow::ensure!(
            &manifest.optimizer == run.optimizer.config(),
            "this checkpoint was written by a different optimizer ({:?})",
            manifest.optimizer
        );
        anyhow::ensure!(
            manifest.parameters.len() == plan.paths.len(),
            "this checkpoint has {} parameters, this session has {}",
            manifest.parameters.len(),
            plan.paths.len()
        );

        let mut params = Vec::with_capacity(run.params.len());
        for (i, path) in plan.paths.iter().enumerate() {
            let entry = &manifest.parameters[i];
            anyhow::ensure!(
                &entry.path == path,
                "parameter {i} is {:?} here and {:?} in the checkpoint",
                path,
                entry.path
            );
            if !entry.saved {
                // A light checkpoint: this one is the session's own. What it
                // recorded must still be what the session holds.
                anyhow::ensure!(
                    entry.shape == run.params[i].shape()
                        && Some(entry.dtype.as_str()) == dtype_spelling(run.params[i].dtype()),
                    "parameter {path:?} was not saved in this checkpoint, and the session's \
                     is not the shape and type it was written beside"
                );
                anyhow::ensure!(
                    !run.argnums.contains(&(i as i32)),
                    "parameter {path:?} is trained here and was not saved in this checkpoint"
                );
                params.push(run.params[i].clone());
                continue;
            }
            let array = self
                .parameters
                .get(path)
                .with_context(|| format!("the checkpoint has no parameter {path:?}"))?;
            anyhow::ensure!(
                array.shape() == run.params[i].shape(),
                "parameter {path:?}: checkpoint shape {:?} is not {:?}",
                array.shape(),
                run.params[i].shape()
            );
            anyhow::ensure!(
                array.dtype() == run.params[i].dtype(),
                "parameter {path:?}: checkpoint dtype {:?} is not {:?}",
                array.dtype(),
                run.params[i].dtype()
            );
            params.push(array.clone());
        }

        let moments = self.moments_for(run)?;
        Ok(Accepted {
            params,
            moments,
            rng: self.rng.clone().context("the checkpoint has no RNG state")?,
            seed: manifest.seed,
            step: manifest.step,
            optimizer_steps: manifest.optimizer_steps,
            run: serde_json::to_string(&manifest.run)?,
        })
    }

    /// The optimizer's slots, all of them or none.
    ///
    /// An AdamW session restored without moments used to index past the
    /// end of an empty vector on its next step, which is why this refuses
    /// rather than filling in.
    fn moments_for<B: Backend<Value = V>>(&self, run: &Run<'_, B>) -> Result<Moments<V>> {
        if !run.optimizer.wants_slots() {
            anyhow::ensure!(
                self.slots.is_empty(),
                "this checkpoint carries optimizer state, and {} has none",
                run.optimizer.config().name()
            );
            return Ok(Moments::None);
        }

        anyhow::ensure!(
            !self.slots.is_empty(),
            "this checkpoint has no optimizer state, and {} needs it",
            run.optimizer.config().name()
        );
        let (mut m, mut v) = (Vec::new(), Vec::new());
        for &i in run.argnums {
            let path = &run.plan.paths[i as usize];
            let (slot_m, slot_v) = self
                .slots
                .get(path)
                .with_context(|| format!("the checkpoint has no optimizer state for {path:?}"))?;
            anyhow::ensure!(
                slot_m.shape() == run.params[i as usize].shape()
                    && slot_v.shape() == run.params[i as usize].shape(),
                "optimizer state for {path:?} has the wrong shape"
            );
            m.push(slot_m.clone());
            v.push(slot_v.clone());
        }
        Ok(Moments::Adam { m, v })
    }
}

pub fn read<B: Backend>(b: &B, dir: impl AsRef<Path>) -> Result<Loaded<B::Value>> {
    let dir = dir.as_ref();
    let manifest = read_manifest(dir)?;
    // Read to be checked against the manifest, not to be handed on: what
    // the description says is the graph's business, and a caller that
    // wants it reads the file (Torobi::Checkpoint.graph_json).
    let graph_json = std::fs::read_to_string(dir.join(GRAPH_FILE))
        .with_context(|| format!("reading {}", dir.join(GRAPH_FILE).display()))?;
    {
        let digest = crate::graph::digest(&graph_json);
        anyhow::ensure!(
            digest == manifest.config_digest,
            "{GRAPH_FILE} is not the description this manifest claims \
             (digest {}, manifest says {})",
            &digest[..12],
            &manifest.config_digest[..12.min(manifest.config_digest.len())]
        );
    }
    let parameters = b
        .load_safetensors(&dir.join("parameters.safetensors"))
        .context("reading parameters")?;
    for entry in manifest.parameters.iter().filter(|entry| entry.saved) {
        let array = parameters
            .get(&entry.path)
            .with_context(|| format!("the manifest lists {:?}, the file has none", entry.path))?;
        anyhow::ensure!(
            array.shape() == entry.shape,
            "parameter {:?}: the file holds {:?}, the manifest says {:?}",
            entry.path,
            array.shape(),
            entry.shape
        );
        let dtype = dtype_spelling(array.dtype()).unwrap_or("(unnameable)");
        anyhow::ensure!(
            dtype == entry.dtype,
            "parameter {:?}: the file holds {dtype}, the manifest says {}",
            entry.path,
            entry.dtype
        );
    }

    let optimizer_path = dir.join("optimizer.safetensors");
    let mut slots = HashMap::new();
    if optimizer_path.exists() {
        let arrays = b
            .load_safetensors(&optimizer_path)
            .context("reading optimizer state")?;
        for (key, array) in &arrays {
            let Some(path) = key.strip_prefix("m/") else {
                continue;
            };
            let v = arrays
                .get(&format!("v/{path}"))
                .with_context(|| format!("optimizer state has m/{path} but no v/{path}"))?;
            slots.insert(path.to_string(), (array.clone(), v.clone()));
        }
    }
    let rng = b
        .load_safetensors(&dir.join("random.safetensors"))
        .context("reading the RNG state")?
        .remove("key");
    Ok(Loaded {
        manifest,
        parameters,
        slots,
        rng,
    })
}
