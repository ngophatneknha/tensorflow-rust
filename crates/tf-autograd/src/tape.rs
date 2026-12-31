use crate::op::{BackwardOp, TensorId};
use crate::variable::{TrackedTensor, Variable};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use tf_core::{Result, Tensor, TfError};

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
            let mut tape = tape_rc.borrow_mut();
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
    });
}

/// Automatically watch a trainable `Variable`'s ID on all currently active tapes.
pub(crate) fn watch_trainable_var(id: TensorId) {
    ACTIVE_TAPES.with(|stack| {
        let tapes = stack.borrow();
        for tape_rc in tapes.iter() {
            let mut tape = tape_rc.borrow_mut();
            if tape.recording {
                tape.watched.insert(id);
            }
        }
    });
}

/// TensorFlow-style reverse-mode automatic differentiation tape (`tf.GradientTape`).
///
/// While a `GradientTape` is alive on the current thread, all operations involving
/// trainable `Variable`s (or explicitly `watch`ed `TrackedTensor`s) are recorded.
///
/// ```ignore
/// let tape = GradientTape::new();
/// let x = TrackedTensor::constant(Tensor::scalar(3.0));
/// tape.watch(&x);
/// let y = x.square()?; // y = x^2
/// let dy_dx = tape.gradient_one(&y, x.id())?.unwrap(); // 6.0
/// ```
pub struct GradientTape {
    state: Rc<RefCell<TapeState>>,
}

impl GradientTape {
    /// Start a new non-persistent `GradientTape` (matching `tf.GradientTape()`).
    pub fn new() -> Self {
        Self::with_options(false)
    }

    /// Start a new persistent `GradientTape` that allows calling `gradient` multiple times
    /// (matching `tf.GradientTape(persistent=True)`).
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

    /// Ensure `tensor` is traced by this tape (like `tape.watch(tensor)`).
    pub fn watch(&self, tensor: &TrackedTensor) {
        self.state.borrow_mut().watched.insert(tensor.id());
    }

    /// Explicitly watch a `Variable`. (Trainable variables are watched automatically on read.)
    pub fn watch_variable(&self, var: &Variable) {
        self.state.borrow_mut().watched.insert(var.id());
    }

    /// Pause recording on this tape (like exiting a `with tape.stop_recording():` block).
    pub fn stop_recording(&self) {
        self.state.borrow_mut().recording = false;
    }

    /// Resume recording on this tape.
    pub fn resume_recording(&self) {
        self.state.borrow_mut().recording = true;
    }

    /// Compute gradients of `target` with respect to a list of `TensorId` sources.
    pub fn gradients(
        &self,
        target: &TrackedTensor,
        sources: &[TensorId],
    ) -> Result<Vec<Option<Tensor>>> {
        let mut st = self.state.borrow_mut();
        if !st.persistent && st.consumed {
            return Err(TfError::AutogradError(
                "A non-persistent GradientTape can only be used to compute one set of gradients"
                    .into(),
            ));
        }
        // Pause recording during backward pass so backward ops don't record into this tape
        let was_recording = st.recording;
        st.recording = false;

        let mut grads: HashMap<TensorId, Tensor> = HashMap::new();
        grads.insert(target.id(), target.tensor().ones_like());

        for entry in st.entries.iter().rev() {
            let Some(grad_out) = grads.get(&entry.output_id).cloned() else {
                continue;
            };
            let input_grads = entry.op.backward(&grad_out)?;
            for (in_id, g) in input_grads {
                if let Some(existing) = grads.get_mut(&in_id) {
                    *existing = existing.add(&g)?;
                } else {
                    grads.insert(in_id, g);
                }
            }
        }

        st.consumed = true;
        if st.persistent {
            st.recording = was_recording;
        }

        Ok(sources.iter().map(|id| grads.get(id).cloned()).collect())
    }

    /// Convenience helper: compute gradient of `target` with respect to a slice of `Variable`s.
    pub fn gradients_for_vars(
        &self,
        target: &TrackedTensor,
        vars: &[Variable],
    ) -> Result<Vec<Option<Tensor>>> {
        let ids: Vec<TensorId> = vars.iter().map(|v| v.id()).collect();
        self.gradients(target, &ids)
    }

    /// Convenience helper: compute gradient with respect to a single `TensorId`.
    pub fn gradient_one(
        &self,
        target: &TrackedTensor,
        source: TensorId,
    ) -> Result<Option<Tensor>> {
        let mut res = self.gradients(target, &[source])?;
        Ok(res.pop().flatten())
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
