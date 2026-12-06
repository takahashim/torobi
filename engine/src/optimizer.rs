//! The optimizers, owned here rather than taken from mlx-rs.
//!
//! This is the one piece of the engine the plan says to keep under our own
//! tests (docs/plan.md section 5): an optimizer is small, it is where a
//! silent mistake hides best, and its state is half of what a checkpoint
//! must reproduce. The arithmetic is the backend's, one prim at a time;
//! the update rule is ours.

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::backend::{Backend, Dtype, Ops, Prim, Value};

/// How an optimizer is configured, as it appears in a journal, a manifest
/// and a checkpoint. Data, so that a run can say what it used.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Config {
    Sgd {
        lr: f32,
        /// The largest L2 norm the gradients may have when the step is
        /// taken; `None` is no cap. A setting of the update rather than
        /// of the rule, and recorded with it, so a resumed run clips the
        /// same way. See `TrainState::advance`.
        #[serde(default)]
        clip: Option<f32>,
    },
    /// Decoupled weight decay, as in the paper and as PyTorch's AdamW
    /// implements it: the decay is applied to the parameter, not to the
    /// gradient, so it does not enter the moment estimates.
    #[serde(rename = "adamw")]
    AdamW {
        lr: f32,
        #[serde(default = "default_beta1")]
        beta1: f32,
        #[serde(default = "default_beta2")]
        beta2: f32,
        #[serde(default = "default_eps")]
        eps: f32,
        #[serde(default)]
        weight_decay: f32,
        #[serde(default)]
        clip: Option<f32>,
    },
}

fn default_beta1() -> f32 {
    0.9
}
fn default_beta2() -> f32 {
    0.999
}
fn default_eps() -> f32 {
    1e-8
}

/// The L2 norm of a set of arrays, in f32: gradients before a step, or a
/// run's parameters at a point in time.
///
/// Always f32, whatever the arrays are held in: squaring a bf16 value can
/// leave its exponent range, and a norm is the single number a clipping
/// decision is made from, which is not the place to lose precision. The
/// cast is skipped when there is nothing to cast, which is the common
/// case for gradients. Evaluates the arrays.
pub fn global_norm<B: Backend>(b: &B, arrays: &[B::Value]) -> Result<f32> {
    let mut total: Option<B::Value> = None;
    for array in arrays {
        let value = b.cast(array, Dtype::Float32)?;
        let square = b.sum_all(&b.square(&value)?)?;
        total = Some(match total {
            None => square,
            Some(so_far) => b.add(&so_far, &square)?,
        });
    }
    let norm = match total {
        None => b.f32(0.0)?,
        Some(so_far) => b.sqrt(&so_far)?,
    };
    b.item(&norm)
}

/// Every gradient times `scale`, in f32: what clipping does to them.
pub fn scaled<B: Backend>(b: &B, grads: &[B::Value], scale: f32) -> Result<Vec<B::Value>> {
    let factor = b.f32(scale)?;
    grads.iter().map(|grad| b.mul(grad, &factor)).collect()
}

impl Config {
    pub fn lr(&self) -> f32 {
        match self {
            Config::Sgd { lr, .. } | Config::AdamW { lr, .. } => *lr,
        }
    }

    pub fn set_lr(&mut self, value: f32) {
        match self {
            Config::Sgd { lr, .. } | Config::AdamW { lr, .. } => *lr = value,
        }
    }

    /// The largest gradient norm this rule will step on, or `None`.
    pub fn clip(&self) -> Option<f32> {
        match self {
            Config::Sgd { clip, .. } | Config::AdamW { clip, .. } => *clip,
        }
    }

    pub fn set_clip(&mut self, value: Option<f32>) {
        match self {
            Config::Sgd { clip, .. } | Config::AdamW { clip, .. } => *clip = value,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Config::Sgd { .. } => "sgd",
            Config::AdamW { .. } => "adamw",
        }
    }
}

/// What a rule remembers between steps, per differentiated parameter, in
/// the order the parameters are differentiated.
#[derive(Clone)]
pub enum Moments<V> {
    /// SGD remembers nothing.
    None,
    /// AdamW's first and second moments.
    Adam { m: Vec<V>, v: Vec<V> },
}

impl<V> Moments<V> {
    /// Every array held, first moments then second.
    pub fn arrays(&self) -> impl Iterator<Item = &V> {
        let (m, v): (&[V], &[V]) = match self {
            Moments::None => (&[], &[]),
            Moments::Adam { m, v } => (m, v),
        };
        m.iter().chain(v)
    }

    /// How many parameters these are for (none for a rule with no state).
    fn len(&self) -> usize {
        match self {
            Moments::None => 0,
            Moments::Adam { m, .. } => m.len(),
        }
    }
}

/// An optimizer: its rule, what the rule remembers, and how many steps it
/// has taken.
#[derive(Clone)]
pub struct Optimizer<B: Backend> {
    /// What computes the update.
    backend: B,
    config: Config,
    moments: Moments<B::Value>,
    /// Steps taken, for the bias correction. Part of the state a checkpoint
    /// restores: resuming with t = 0 would take a wrong first step.
    t: u64,
}

/// The rule and how much state it is carrying, never the slots
/// themselves: a moment is the size of the parameter it belongs to.
impl<B: Backend> std::fmt::Debug for Optimizer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Optimizer({}, {} slots, {} steps)",
            self.config.name(),
            self.moments.len(),
            self.t
        )
    }
}

/// Zeros shaped like each differentiated parameter: a moment's start.
fn zeros_for<B: Backend>(b: &B, params: &[B::Value], argnums: &[i32]) -> Result<Vec<B::Value>> {
    argnums
        .iter()
        .map(|&i| slot_for(b, &params[i as usize]))
        .collect()
}

impl<B: Backend> Optimizer<B> {
    pub fn new(b: &B, config: Config, params: &[B::Value], argnums: &[i32]) -> Result<Self> {
        let moments = match config {
            Config::Sgd { .. } => Moments::None,
            Config::AdamW { .. } => Moments::Adam {
                m: zeros_for(b, params, argnums)?,
                v: zeros_for(b, params, argnums)?,
            },
        };
        Ok(Self {
            backend: b.clone(),
            config,
            moments,
            t: 0,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut Config {
        &mut self.config
    }

    pub fn steps_taken(&self) -> u64 {
        self.t
    }

    /// The moments, for a checkpoint: `None` for a rule that keeps none.
    #[allow(clippy::type_complexity)]
    pub fn slots(&self) -> Option<(&[B::Value], &[B::Value])> {
        match &self.moments {
            Moments::None => None,
            Moments::Adam { m, v } => Some((m, v)),
        }
    }

    /// Every array the optimizer holds, for evaluating it with the rest of
    /// a step.
    pub fn arrays(&self) -> impl Iterator<Item = &B::Value> {
        self.moments.arrays()
    }

    /// Moves the slots to follow a change in what is differentiated:
    /// kept for parameters that stay, dropped for those that freeze,
    /// started at zero for those that thaw.
    ///
    /// The step count is not reset. A thawed parameter joins a run in
    /// progress, and its bias correction is that run's, not a new one's.
    pub fn refit(&mut self, was: &[i32], now: &[i32], params: &[B::Value]) -> Result<()> {
        let Moments::Adam { m, v } = &self.moments else {
            return Ok(());
        };
        anyhow::ensure!(
            m.len() == was.len(),
            "the optimizer has {} slots for {} parameters",
            m.len(),
            was.len()
        );
        let (mut next_m, mut next_v) = (Vec::with_capacity(now.len()), Vec::with_capacity(now.len()));
        for &i in now {
            match was.iter().position(|&w| w == i) {
                Some(slot) => {
                    next_m.push(m[slot].clone());
                    next_v.push(v[slot].clone());
                }
                None => {
                    next_m.push(slot_for(&self.backend, &params[i as usize])?);
                    next_v.push(slot_for(&self.backend, &params[i as usize])?);
                }
            }
        }
        self.moments = Moments::Adam { m: next_m, v: next_v };
        Ok(())
    }

    /// Restores state a checkpoint held. The shapes are the caller's to
    /// have checked against the parameters.
    pub fn restore(&mut self, moments: Moments<B::Value>, t: u64) {
        self.moments = moments;
        self.t = t;
    }

    /// Whether this rule keeps per-parameter state. A checkpoint that
    /// disagrees with this is refused rather than restored into a shape
    /// the next step would index past.
    pub fn wants_slots(&self) -> bool {
        matches!(self.config, Config::AdamW { .. })
    }

    /// The optimizer after one update, and `params` written in place.
    /// Returns a new value rather than mutating, so the caller can evaluate
    /// everything before committing to it (see `TrainState::advance`).
    pub fn next(
        &self,
        params: &mut [B::Value],
        argnums: &[i32],
        grads: &[B::Value],
    ) -> Result<Self> {
        let mut next = self.clone();
        next.apply(params, argnums, grads)?;
        Ok(next)
    }

    /// Applies one update in place. `grads` is parallel to `argnums`.
    fn apply(
        &mut self,
        params: &mut [B::Value],
        argnums: &[i32],
        grads: &[B::Value],
    ) -> Result<()> {
        let b = &self.backend;
        anyhow::ensure!(
            argnums.len() == grads.len(),
            "{} gradients for {} differentiated parameters",
            grads.len(),
            argnums.len()
        );
        anyhow::ensure!(
            self.moments.len() == argnums.len() || matches!(self.moments, Moments::None),
            "the optimizer has {} slots for {} differentiated parameters; \
             this state did not come from this session",
            self.moments.len(),
            argnums.len()
        );
        self.t += 1;
        match (self.config.clone(), &mut self.moments) {
            (Config::Sgd { lr, .. }, _) => {
                let lr = b.f32(lr)?;
                for (&i, grad) in argnums.iter().zip(grads) {
                    let i = i as usize;
                    let next = b.sub(&params[i], &b.mul(grad, &lr)?)?;
                    params[i] = held_as(b, next, &params[i])?;
                }
            }
            (
                Config::AdamW {
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                    ..
                },
                Moments::Adam { m, v },
            ) => {
                // Bias correction from the step count, so a resumed run
                // takes the step it would have taken.
                let t = self.t as f32;
                let bias1 = 1.0 - beta1.powf(t);
                let bias2 = 1.0 - beta2.powf(t);
                // Three fused prims per parameter (the moments, then the
                // update with its decoupled decay), where fourteen
                // elementwise passes each read and wrote the whole
                // parameter (docs/wgpu.md Phase 5). The update writes the
                // parameter's own dtype.
                let update = Prim::AdamUpdate { lr, eps, weight_decay, bias1, bias2 };
                for (slot, (&i, grad)) in argnums.iter().zip(grads).enumerate() {
                    let i = i as usize;
                    m[slot] = b.run(&Prim::AdamMoment { beta: beta1, squared: false }, &[&m[slot], grad])?;
                    v[slot] = b.run(&Prim::AdamMoment { beta: beta2, squared: true }, &[&v[slot], grad])?;
                    params[i] = b.run(&update, &[&params[i], &m[slot], &v[slot]])?;
                }
            }
            (Config::AdamW { .. }, Moments::None) => {
                anyhow::bail!("adamw has no moments here; this state did not come from this session")
            }
        }
        Ok(())
    }
}

/// An optimizer slot for `param`: zeros of its shape, in f32 whatever
/// the parameter is held in. The moments are running averages of
/// gradients and their squares, and bf16's eight bits are too few to
/// average in; f32 is what they would have become after the first step
/// anyway, since the update's constants are f32.
fn slot_for<B: Backend>(b: &B, param: &B::Value) -> Result<B::Value> {
    let zeros = b.zeros_like(param)?;
    b.cast(&zeros, Dtype::Float32)
}

/// The updated parameter, held as the parameter was.
///
/// The step is computed in f32 (its learning rate, its moments), and MLX
/// promotes a bf16 parameter combined with them to f32. Left that way, a
/// bf16 model's trained parameters became f32 after its first step and
/// stayed so, against what the graph declares (docs/plan.md 15.77); the
/// engine's dtype check is what found it.
fn held_as<B: Backend>(b: &B, next: B::Value, param: &B::Value) -> Result<B::Value> {
    b.cast(&next, param.dtype())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::testing::{backend, f32s, read};

    /// A bf16 parameter is still bf16 after a step, by either rule, and
    /// its moments are f32 from the start.
    #[test]
    fn a_step_keeps_a_parameter_in_the_dtype_it_is_held_in() {
        crate::runtime::runtime()
            .execute(|| {
                for config in [
                    Config::Sgd { lr: 0.1, clip: None },
                    Config::AdamW { lr: 0.1, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01, clip: None },
                ] {
                    let b = backend();
                    let mut params = vec![b.cast(&array(&[1.0, 2.0]), Dtype::Bfloat16)?];
                    let grads = vec![b.cast(&array(&[0.5, -0.5]), Dtype::Bfloat16)?];
                    let optimizer = Optimizer::new(&b, config.clone(), &params, &[0])?;
                    let next = optimizer.next(&mut params, &[0], &grads)?;
                    assert_eq!(params[0].dtype(), Dtype::Bfloat16, "{config:?}");
                    for slot in next.arrays() {
                        assert_eq!(slot.dtype(), Dtype::Float32, "{config:?}");
                    }
                }
                Ok(())
            })
            .unwrap();
    }

    fn array(values: &[f32]) -> crate::backend::testing::V {
        f32s(values, &[values.len() as i32])
    }

    fn close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{got:?} against {want:?}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{got:?} against {want:?}");
        }
    }

    const ADAMW: Config = Config::AdamW {
        lr: 0.1,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.0,
        clip: None,
    };

    #[test]
    fn a_config_names_itself_the_way_a_manifest_reads_it() {
        // serde would have called this "adam_w"; a checkpoint written by
        // one spelling and read by the other would be refused as foreign.
        let json = serde_json::to_string(&ADAMW).unwrap();
        assert!(json.contains(r#""kind":"adamw""#), "{json}");
        let back: Config = serde_json::from_str(&json).unwrap();
        assert_eq!(back, ADAMW);
    }

    #[test]
    fn adamw_defaults_are_filled_in_from_a_bare_config() {
        let back: Config = serde_json::from_str(r#"{"kind":"adamw","lr":0.5}"#).unwrap();
        assert_eq!(
            back,
            Config::AdamW {
                lr: 0.5,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
                clip: None,
            }
        );
    }

    #[test]
    fn a_clip_travels_with_the_rule_it_belongs_to() {
        let with = r#"{"kind":"sgd","lr":0.1,"clip":1.0}"#;
        let back: Config = serde_json::from_str(with).unwrap();
        assert_eq!(back.clip(), Some(1.0));
        // Absent is no clip, and an old config without the key reads that
        // way rather than failing.
        let back: Config = serde_json::from_str(r#"{"kind":"sgd","lr":0.1}"#).unwrap();
        assert_eq!(back.clip(), None);
    }

    #[test]
    fn the_global_norm_is_over_every_gradient_at_once() {
        let grads = [array(&[3.0, 4.0]), array(&[12.0, 0.0])];
        // sqrt(3^2 + 4^2 + 12^2) = 13, not either gradient's own norm.
        assert!((global_norm(&backend(), &grads).unwrap() - 13.0).abs() < 1e-5);
        // No gradients is a norm of zero, not an error.
        assert_eq!(global_norm(&backend(), &[]).unwrap(), 0.0);
    }

    #[test]
    fn scaling_leaves_the_direction_and_takes_the_norm_to_the_cap() {
        let grads = [array(&[3.0]), array(&[4.0])];
        let norm = global_norm(&backend(), &grads).unwrap();
        let capped = scaled(&backend(), &grads, 1.0 / norm).unwrap();
        let before = [3.0 / 5.0, 4.0 / 5.0];
        close(&read(&capped[0]), &before[..1]);
        close(&read(&capped[1]), &before[1..]);
        assert!((global_norm(&backend(), &capped).unwrap() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn sgd_subtracts_the_gradient_scaled_by_the_rate() {
        let opt = Optimizer::new(
            &backend(),
            Config::Sgd {
                lr: 0.5,
                clip: None,
            },
            &[array(&[1.0, 2.0])],
            &[0],
        )
        .unwrap();
        let mut params = vec![array(&[1.0, 2.0])];
        let next = opt.next(&mut params, &[0], &[array(&[2.0, 4.0])]).unwrap();
        close(&read(&params[0]), &[0.0, 0.0]);
        assert_eq!(next.steps_taken(), 1);
        // The original is untouched: a step that fails must leave the run
        // as it was, which is why next() returns rather than mutates.
        assert_eq!(opt.steps_taken(), 0);
    }

    #[test]
    fn adamws_first_step_is_the_rate_regardless_of_the_gradients_size() {
        // With t = 1 the bias correction cancels the moments, so the step
        // is lr * g / (|g| + eps): the sign of the gradient, times lr.
        // This is the property that catches a missing correction. The
        // expectation keeps eps: for the small gradient it moves the step
        // by 1e-6, which is the tolerance.
        let params0 = vec![array(&[0.0, 0.0])];
        let opt = Optimizer::new(&backend(), ADAMW, &params0, &[0]).unwrap();
        let mut params = params0.clone();
        opt.next(&mut params, &[0], &[array(&[1e-3, -50.0])])
            .unwrap();
        close(
            &read(&params[0]),
            &[-0.1 * 1e-3 / (1e-3 + 1e-8), 0.1 * 50.0 / (50.0 + 1e-8)],
        );
    }

    #[test]
    fn adamw_carries_its_step_count_so_a_resumed_run_steps_the_same() {
        let params0 = vec![array(&[0.0])];
        let grads = [array(&[1.0])];

        let mut straight = vec![array(&[0.0])];
        let mut opt = Optimizer::new(&backend(), ADAMW, &params0, &[0]).unwrap();
        for _ in 0..3 {
            opt = opt.next(&mut straight, &[0], &grads).unwrap();
        }

        // The same three steps, with the state carried across a restore.
        let mut resumed = vec![array(&[0.0])];
        let mut a = Optimizer::new(&backend(), ADAMW, &params0, &[0]).unwrap();
        a = a.next(&mut resumed, &[0], &grads).unwrap();
        let t = a.steps_taken();
        let mut b = Optimizer::new(&backend(), ADAMW, &params0, &[0]).unwrap();
        b.restore(a.moments.clone(), t);
        for _ in 0..2 {
            b = b.next(&mut resumed, &[0], &grads).unwrap();
        }

        assert_eq!(b.steps_taken(), opt.steps_taken());
        close(&read(&resumed[0]), &read(&straight[0]));
    }

    #[test]
    fn a_forgotten_step_count_would_take_a_different_step() {
        // Pins that the assertion above has teeth: restoring t = 0 does
        // not land where a continuous run lands.
        let params0 = vec![array(&[0.0])];
        let grads = [array(&[1.0])];
        let mut straight = vec![array(&[0.0])];
        let mut opt = Optimizer::new(&backend(), ADAMW, &params0, &[0]).unwrap();
        for _ in 0..2 {
            opt = opt.next(&mut straight, &[0], &grads).unwrap();
        }

        let mut wrong = vec![array(&[0.0])];
        let mut a = Optimizer::new(&backend(), ADAMW, &params0, &[0]).unwrap();
        a = a.next(&mut wrong, &[0], &grads).unwrap();
        let mut b = Optimizer::new(&backend(), ADAMW, &params0, &[0]).unwrap();
        b.restore(a.moments.clone(), 0);
        b.next(&mut wrong, &[0], &grads).unwrap();

        let (want, got) = (read(&straight[0]), read(&wrong[0]));
        assert!((want[0] - got[0]).abs() > 1e-4, "{want:?} against {got:?}");
    }

    #[test]
    fn decoupled_decay_shrinks_the_parameter_and_not_the_moments() {
        let decayed = Config::AdamW {
            lr: 0.1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.5,
            clip: None,
        };
        let params0 = vec![array(&[2.0])];
        let opt = Optimizer::new(&backend(), decayed, &params0, &[0]).unwrap();
        let mut params = params0.clone();
        let next = opt.next(&mut params, &[0], &[array(&[1.0])]).unwrap();
        // Adam's own step is lr, and the decay is lr * wd * param.
        close(&read(&params[0]), &[2.0 - 0.1 - 0.1 * 0.5 * 2.0]);
        // The moment saw the gradient alone: 0.1 * 1.0.
        close(&read(&next.slots().unwrap().0[0]), &[0.1]);
    }

    #[test]
    fn refit_keeps_what_stays_zeroes_what_thaws_and_drops_what_freezes() {
        let params = vec![array(&[0.0]), array(&[0.0]), array(&[0.0])];
        let mut opt = Optimizer::new(&backend(), ADAMW, &params, &[0, 1]).unwrap();
        let mut copy = params.clone();
        opt = opt
            .next(&mut copy, &[0, 1], &[array(&[1.0]), array(&[2.0])])
            .unwrap();
        let before: Vec<Vec<f32>> = opt.slots().unwrap().0.iter().map(read).collect();
        assert_eq!(before.len(), 2);

        // Freeze 0, thaw 2: parameter 1's slot follows it to the front.
        opt.refit(&[0, 1], &[1, 2], &params).unwrap();
        let after: Vec<Vec<f32>> = opt.slots().unwrap().0.iter().map(read).collect();
        assert_eq!(after.len(), 2);
        close(&after[0], &before[1]);
        close(&after[1], &[0.0]);
        // A thawed parameter joins a run in progress; the count is the
        // run's, so its bias correction is too.
        assert_eq!(opt.steps_taken(), 1);
    }

    #[test]
    fn refit_is_nothing_for_an_optimizer_with_no_slots() {
        let params = vec![array(&[0.0]), array(&[0.0])];
        let mut opt = Optimizer::new(
            &backend(),
            Config::Sgd {
                lr: 0.1,
                clip: None,
            },
            &params,
            &[0],
        )
        .unwrap();
        opt.refit(&[0], &[0, 1], &params).unwrap();
        assert!(opt.slots().is_none());
        assert!(!opt.wants_slots());
    }

    #[test]
    fn a_gradient_count_that_does_not_match_is_refused() {
        let params = vec![array(&[0.0]), array(&[0.0])];
        let opt = Optimizer::new(
            &backend(),
            Config::Sgd {
                lr: 0.1,
                clip: None,
            },
            &params,
            &[0, 1],
        )
        .unwrap();
        let mut copy = params.clone();
        let e = opt
            .next(&mut copy, &[0, 1], &[array(&[1.0])])
            .unwrap_err()
            .to_string();
        assert!(e.contains("1 gradients for 2"), "{e}");
    }

    #[test]
    fn slots_that_do_not_belong_to_this_run_are_refused_not_indexed_past() {
        let params = vec![array(&[0.0]), array(&[0.0])];
        let mut opt = Optimizer::new(&backend(), ADAMW, &params, &[0, 1]).unwrap();
        opt.restore(
            Moments::Adam {
                m: Vec::new(),
                v: Vec::new(),
            },
            7,
        );
        let mut copy = params.clone();
        let e = opt
            .next(&mut copy, &[0, 1], &[array(&[1.0]), array(&[1.0])])
            .unwrap_err()
            .to_string();
        assert!(e.contains("did not come from this session"), "{e}");
    }
}
