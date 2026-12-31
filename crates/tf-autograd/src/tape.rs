use crate::op::{BackwardOp, TensorId};
use crate::variable::{TrackedTensor, Variable};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use tf_core::{Result, Shape, Tensor, TfError};

static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_tensor_id() -> TensorId {
    TensorId(NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed))
}

#[derive(Debug)]
struct TapeEntry {
    output_id: TensorId,
    op: BackwardOp,
}

#[derive(Debug)]
struct TapeState {
    persistent: bool,
    consumed: bool,
    recording: bool,
    watched: HashSet<TensorId>,
    entries: Vec<TapeEntry>,
}

impl TapeState {
    fn new(persistent: bool) -> Self {
        Self {
            persistent,
            consumed: false,
            recording: true,
            watched: HashSet::new(),
            entries: Vec::new(),
        }
    }
}

thread_local! {
    static ACTIVE_TAPES: RefCell<Vec<Rc<RefCell<TapeState>>>> = const { RefCell::new(Vec::new()) };
}

/// Record a differentiable operation on all currently active `GradientTape`s
/// that are watching at least one of the operation's inputs.
pub(crate) fn record_op(output_id: TensorId, op: BackwardOp) {
    ACTIVE_TAPES.with(|stack| {
        let tapes = stack.borrow();
        if tapes.is_empty() {
            return;
        }
        let inputs = op.input_ids();
        for tape_rc in tapes.iter() {
            // Try borrow_mut safely: if a tape is currently executing its own backward pass,
            // it has recording = false (and its state is NOT held borrowed across backward calls).
            if let Ok(mut tape) = tape_rc.try_borrow_mut() {
                if !tape.recording {
                    continue;
                }
                if inputs.iter().any(|id| tape.watched.contains(id)) {
                    tape.watched.insert(output_id);
                    tape.entries.push(TapeEntry {
                        output_id,
                        op: op.clone(),
                    });
                }
            }
        }
    });
}

/// Automatically watch a trainable `Variable`'s ID on all currently active tapes.
pub(crate) fn watch_trainable_var(id: TensorId) {
    ACTIVE_TAPES.with(|stack| {
        let tapes = stack.borrow();
        for tape_rc in tapes.iter() {
            if let Ok(mut tape) = tape_rc.try_borrow_mut() {
                if tape.recording {
                    tape.watched.insert(id);
                }
            }
        }
    });
}

/// TensorFlow-style reverse-mode automatic differentiation tape (`tf.GradientTape`).
///
/// Supports:
/// - Single-use and `persistent` tapes
/// - **Higher-order derivatives** via nested `GradientTape`s (`gradients_tracked`)
/// - Full **Jacobian** computation (`jacobian`)
pub struct GradientTape {
    state: Rc<RefCell<TapeState>>,
}

impl GradientTape {
    /// Start a new non-persistent `GradientTape` (matching `tf.GradientTape()`).
    pub fn new() -> Self {
        Self::with_options(false)
    }

    /// Start a new persistent `GradientTape` (`tf.GradientTape(persistent=True)`).
    pub fn persistent() -> Self {
        Self::with_options(true)
    }

    pub fn with_options(persistent: bool) -> Self {
        let state = Rc::new(RefCell::new(TapeState::new(persistent)));
        ACTIVE_TAPES.with(|stack| {
            stack.borrow_mut().push(Rc::clone(&state));
        });
        Self { state }
    }

    /// Ensure `tensor` is traced by this tape (`tape.watch(tensor)`).
    pub fn watch(&self, tensor: &TrackedTensor) {
        self.state.borrow_mut().watched.insert(tensor.id());
    }

    /// Explicitly watch a `Variable`.
    pub fn watch_variable(&self, var: &Variable) {
        self.state.borrow_mut().watched.insert(var.id());
    }

    /// Pause recording on this tape.
    pub fn stop_recording(&self) {
        self.state.borrow_mut().recording = false;
    }

    /// Resume recording on this tape.
    pub fn resume_recording(&self) {
        self.state.borrow_mut().recording = true;
    }

    /// Core backward engine returning `TrackedTensor` gradients.
    ///
    /// Crucially, `self.state` is NOT kept mutably borrowed while running `backward_tracked`
    /// and ONLY `self` has recording paused — so any **outer** `GradientTape` on the stack
    /// automatically records every backward operation for arbitrary higher-order derivatives!
    pub fn gradients_tracked_with_seed(
        &self,
        target: &TrackedTensor,
        sources: &[TensorId],
        output_grad: TrackedTensor,
    ) -> Result<Vec<Option<TrackedTensor>>> {
        if target.shape() != output_grad.shape() {
            return Err(TfError::ShapeMismatch {
                expected: target.dims().to_vec(),
                actual: output_grad.dims().to_vec(),
            });
        }
        self.with_backward(|entries| Self::backward(entries, target, sources, output_grad))
    }

    /// A Jacobian is one use of the tape even though it runs multiple VJPs.
    /// Move the entries out for the entire pass so nested tapes can still record
    /// and a failed pass restores this tape without cloning every operation.
    fn with_backward<T>(&self, run: impl FnOnce(&[TapeEntry]) -> Result<T>) -> Result<T> {
        let (entries, recording) = {
            let mut state = self.state.borrow_mut();
            if !state.persistent && state.consumed {
                return Err(TfError::AutogradError(
                    "A non-persistent GradientTape can only be used to compute one set of gradients".into(),
                ));
            }
            let recording = state.recording;
            state.recording = false;
            (std::mem::take(&mut state.entries), recording)
        };
        let result = run(&entries);
        let mut state = self.state.borrow_mut();
        if state.persistent || result.is_err() {
            state.recording = recording;
            state.entries = entries;
        } else {
            state.consumed = true;
        }
        result
    }

    fn backward(
        entries: &[TapeEntry],
        target: &TrackedTensor,
        sources: &[TensorId],
        output_grad: TrackedTensor,
    ) -> Result<Vec<Option<TrackedTensor>>> {
        let mut grads: HashMap<TensorId, TrackedTensor> = HashMap::new();
        grads.insert(target.id(), output_grad);

        for TapeEntry { output_id, op } in entries.iter().rev() {
            let Some(grad_out) = grads.get(output_id).cloned() else {
                continue;
            };
            let input_grads = op.backward_tracked(&grad_out)?;
            for (in_id, g) in input_grads {
                if let Some(existing) = grads.get_mut(&in_id) {
                    *existing = existing.add(&g)?;
                } else {
                    grads.insert(in_id, g);
                }
            }
        }

        Ok(sources.iter().map(|id| grads.get(id).cloned()).collect())
    }

    /// Compute differentiable `TrackedTensor` gradients (for nested higher-order `GradientTape`).
    pub fn gradients_tracked(
        &self,
        target: &TrackedTensor,
        sources: &[TensorId],
    ) -> Result<Vec<Option<TrackedTensor>>> {
        let seed = TrackedTensor::constant(target.tensor().ones_like());
        self.gradients_tracked_with_seed(target, sources, seed)
    }

    /// Compute differentiable `TrackedTensor` gradient with respect to a single `TensorId`.
    pub fn gradient_one_tracked(
        &self,
        target: &TrackedTensor,
        source: TensorId,
    ) -> Result<Option<TrackedTensor>> {
        let mut res = self.gradients_tracked(target, &[source])?;
        Ok(res.pop().flatten())
    }

    /// Compute raw `Tensor` gradients of `target` with respect to `sources`.
    pub fn gradients(
        &self,
        target: &TrackedTensor,
        sources: &[TensorId],
    ) -> Result<Vec<Option<Tensor>>> {
        let tracked = self.gradients_tracked(target, sources)?;
        Ok(tracked
            .into_iter()
            .map(|opt| opt.map(|t| t.into_tensor()))
            .collect())
    }

    /// Compute raw `Tensor` gradients with respect to a slice of `Variable`s.
    pub fn gradients_for_vars(
        &self,
        target: &TrackedTensor,
        vars: &[Variable],
    ) -> Result<Vec<Option<Tensor>>> {
        let ids: Vec<TensorId> = vars.iter().map(|v| v.id()).collect();
        self.gradients(target, &ids)
    }

    /// Compute raw `Tensor` gradient with respect to a single `TensorId`.
    pub fn gradient_one(&self, target: &TrackedTensor, source: TensorId) -> Result<Option<Tensor>> {
        let mut res = self.gradients(target, &[source])?;
        Ok(res.pop().flatten())
    }

    /// Compute the full Jacobian matrix `dy/dx` of shape `[...target_shape, ...source_shape]`
    /// (mirrors `tape.jacobian(target, source)`).
    pub fn jacobian(&self, target: &TrackedTensor, source: &TrackedTensor) -> Result<Tensor> {
        self.with_backward(|entries| {
            let out_n = target.numel();
            let in_n = source.numel();
            let mut jac_rows = Vec::with_capacity(out_n * in_n);

            for i in 0..out_n {
                let mut basis = vec![0.0f32; out_n];
                basis[i] = 1.0;
                let seed =
                    TrackedTensor::constant(Tensor::from_vec(basis, target.shape().clone())?);
                let mut g = Self::backward(entries, target, &[source.id()], seed)?;
                if let Some(row) = g.pop().flatten() {
                    jac_rows.extend_from_slice(&row.to_vec()?);
                } else {
                    jac_rows.extend(std::iter::repeat_n(0.0f32, in_n));
                }
            }

            let mut jac_dims = target.dims().to_vec();
            jac_dims.extend_from_slice(source.dims());
            Tensor::from_vec(jac_rows, Shape::new(jac_dims))
        })
    }
}

impl Default for GradientTape {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for GradientTape {
    fn drop(&mut self) {
        ACTIVE_TAPES.with(|stack| {
            let mut tapes = stack.borrow_mut();
            if let Some(pos) = tapes.iter().rposition(|t| Rc::ptr_eq(t, &self.state)) {
                tapes.remove(pos);
            }
        });
    }
}
