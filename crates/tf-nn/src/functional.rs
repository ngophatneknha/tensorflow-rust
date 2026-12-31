//! Functional Keras-style models. Symbolic edges are immutable, so cycles
//! cannot be constructed through the public API.
use crate::{Layer, Model};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tf_autograd::{TrackedTensor, Variable};
use tf_core::{Result, Shape, TfError};

#[derive(Clone)]
enum Op {
    Input(Shape),
    Layer(Arc<dyn Layer>),
    Add,
    Concat(isize),
}

struct Node {
    op: Op,
    parents: Vec<SymbolicNode>,
}

/// A symbolic value. Cloning the handle shares the same computation.
#[derive(Clone)]
pub struct SymbolicNode(Arc<Node>);

impl SymbolicNode {
    fn new(op: Op, parents: Vec<Self>) -> Self {
        Self(Arc::new(Node { op, parents }))
    }

    /// Declare the per-sample dimensions. The leading batch size is dynamic.
    pub fn input(shape: impl Into<Shape>) -> Self {
        Self::new(Op::Input(shape.into()), vec![])
    }

    pub fn apply(&self, layer: impl Layer + 'static) -> Self {
        self.apply_shared(Arc::new(layer))
    }

    pub fn apply_shared(&self, layer: Arc<dyn Layer>) -> Self {
        Self::new(Op::Layer(layer), vec![self.clone()])
    }

    /// Residual addition requires equal shapes, including the batch axis.
    pub fn add(&self, other: &Self) -> Self {
        Self::new(Op::Add, vec![self.clone(), other.clone()])
    }

    /// Axis numbering includes the batch axis. Negative axes count from the end.
    pub fn concat(inputs: &[Self], axis: isize) -> Result<Self> {
        if inputs.is_empty() {
            return Err(TfError::GraphError(
                "concat requires at least one input".into(),
            ));
        }
        Ok(Self::new(Op::Concat(axis), inputs.to_vec()))
    }

    fn key(&self) -> *const Node {
        Arc::as_ptr(&self.0)
    }
}

struct Step {
    op: Op,
    sources: Vec<usize>,
}

/// A topologically ordered execution plan compiled once from the requested outputs.
pub struct FunctionalModel {
    input_shapes: Vec<Shape>,
    steps: Vec<Step>,
    outputs: Vec<usize>,
    variables: Vec<Variable>,
}

impl FunctionalModel {
    pub fn new(inputs: &[SymbolicNode], outputs: &[SymbolicNode]) -> Result<Self> {
        if inputs.is_empty() || outputs.is_empty() {
            return Err(TfError::GraphError(
                "model requires inputs and outputs".into(),
            ));
        }
        // Inputs occupy the first slots in caller order. Post-order traversal
        // assigns stable slots to the reachable operations, independent of addresses.
        let mut slots = HashMap::new();
        let mut input_shapes = Vec::new();
        for (idx, input) in inputs.iter().enumerate() {
            let Op::Input(shape) = &input.0.op else {
                return Err(TfError::GraphError(
                    "model inputs must be Input nodes".into(),
                ));
            };
            if slots.insert(input.key(), idx).is_some() {
                return Err(TfError::GraphError("duplicate model input".into()));
            }
            input_shapes.push(shape.clone());
        }
        let mut used = vec![false; inputs.len()];
        let mut steps = Vec::new();
        let mut seen = HashSet::new();
        let mut variables = Vec::new();
        let mut stack: Vec<_> = outputs.iter().rev().map(|n| (n, false)).collect();
        while let Some((node, expanded)) = stack.pop() {
            if let Some(&slot) = slots.get(&node.key()) {
                if slot < inputs.len() {
                    used[slot] = true;
                }
                continue;
            }
            if matches!(node.0.op, Op::Input(_)) {
                return Err(TfError::GraphError(
                    "output depends on an undeclared input".into(),
                ));
            }
            if !expanded {
                stack.push((node, true));
                stack.extend(node.0.parents.iter().rev().map(|n| (n, false)));
                continue;
            }
            if let Op::Layer(layer) = &node.0.op {
                variables.extend(
                    layer
                        .checkpoint_variables()
                        .into_iter()
                        .filter(|v| seen.insert(v.id())),
                );
            }
            let sources = node.0.parents.iter().map(|p| slots[&p.key()]).collect();
            slots.insert(node.key(), inputs.len() + steps.len());
            steps.push(Step {
                op: node.0.op.clone(),
                sources,
            });
        }
        if let Some(idx) = used.iter().position(|&u| !u) {
            return Err(TfError::GraphError(format!("input {idx} is disconnected")));
        }
        let outputs = outputs.iter().map(|node| slots[&node.key()]).collect();
        Ok(Self {
            input_shapes,
            steps,
            outputs,
            variables,
        })
    }

    pub fn summary(&self) -> String {
        let mut out = String::from("Model: functional\n");
        for (i, shape) in self.input_shapes.iter().enumerate() {
            out.push_str(&format!("{i}: Input (sample shape {shape})\n"));
        }
        for (i, step) in self.steps.iter().enumerate() {
            let slot = i + self.input_shapes.len();
            let name = match &step.op {
                Op::Layer(layer) => format!("{} ({})", layer.layer_type(), layer.name()),
                Op::Add => "Add".into(),
                Op::Concat(axis) => format!("Concat(axis={axis})"),
                Op::Input(_) => unreachable!(),
            };
            out.push_str(&format!("{slot}: {name} <- {:?}\n", step.sources));
        }
        out.push_str(&format!(
            "Outputs: {:?}\nTotal trainable params: {}\n",
            self.outputs,
            self.count_params()
        ));
        out
    }
}

impl Model for FunctionalModel {
    fn trainable_variables(&self) -> Vec<Variable> {
        self.variables
            .iter()
            .filter(|v| v.is_trainable())
            .cloned()
            .collect()
    }
    fn checkpoint_variables(&self) -> Vec<Variable> {
        self.variables.clone()
    }

    fn forward(&self, inputs: &[TrackedTensor], training: bool) -> Result<Vec<TrackedTensor>> {
        if inputs.len() != self.input_shapes.len() {
            return Err(TfError::GraphError(format!(
                "expected {} input(s), got {}",
                self.input_shapes.len(),
                inputs.len()
            )));
        }
        let batch = inputs[0]
            .dims()
            .first()
            .copied()
            .ok_or_else(|| TfError::GraphError("expected a leading batch dimension".into()))?;
        let mut values = Vec::with_capacity(inputs.len() + self.steps.len());
        for (x, shape) in inputs.iter().zip(&self.input_shapes) {
            if x.dims().first() != Some(&batch) || &x.dims()[1..] != shape.dims() {
                return Err(TfError::ShapeMismatch {
                    expected: [vec![batch], shape.dims().to_vec()].concat(),
                    actual: x.dims().to_vec(),
                });
            }
            values.push(x.clone());
        }
        for step in &self.steps {
            let x = &values[step.sources[0]];
            let value = match &step.op {
                Op::Layer(layer) => layer.call(x, training)?,
                Op::Add => {
                    let y = &values[step.sources[1]];
                    if x.shape() != y.shape() {
                        return Err(TfError::ShapeMismatch {
                            expected: x.dims().to_vec(),
                            actual: y.dims().to_vec(),
                        });
                    }
                    x.add(y)?
                }
                Op::Concat(axis) => {
                    let parts: Vec<_> = step.sources.iter().map(|&i| &values[i]).collect();
                    TrackedTensor::concat(&parts, *axis)?
                }
                Op::Input(_) => unreachable!(),
            };
            values.push(value);
        }
        Ok(self.outputs.iter().map(|&i| values[i].clone()).collect())
    }
}
