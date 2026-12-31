//! `tf-graph`: Static Computational Graph IR, optimization passes, and executor.
//!
//! Mirrors the foundational architecture of TensorFlow's `tf.Graph` / `tf.function`
//! compiler pipeline: Graph Construction -> Optimization Passes (Constant Folding,
//! Dead Code Elimination) -> Topological Execution.

use std::collections::{HashMap, HashSet};
use tf_core::{Result, Tensor, TfError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone)]
pub enum OpKind {
    Placeholder { name: String },
    Const(Tensor),
    Add,
    Sub,
    Mul,
    Div,
    MatMul,
    Relu,
    Sigmoid,
    Tanh,
    Softmax { axis: isize },
    Sum,
    Mean,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub id: NodeId,
    pub name: String,
    pub op: OpKind,
    pub inputs: Vec<NodeId>,
}

/// Static Directed Acyclic Graph (DAG) of tensor operations.
#[derive(Debug, Default, Clone)]
pub struct Graph {
    nodes: Vec<Node>,
}

impl Graph {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    fn add_node(&mut self, name: impl Into<String>, op: OpKind, inputs: Vec<NodeId>) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            id,
            name: name.into(),
            op,
            inputs,
        });
        id
    }

    pub fn placeholder(&mut self, name: impl Into<String>) -> NodeId {
        let name = name.into();
        self.add_node(name.clone(), OpKind::Placeholder { name }, vec![])
    }

    pub fn constant(&mut self, name: impl Into<String>, value: Tensor) -> NodeId {
        self.add_node(name, OpKind::Const(value), vec![])
    }

    pub fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.add_node(format!("add_{}_{}", a.0, b.0), OpKind::Add, vec![a, b])
    }

    pub fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.add_node(format!("sub_{}_{}", a.0, b.0), OpKind::Sub, vec![a, b])
    }

    pub fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.add_node(format!("mul_{}_{}", a.0, b.0), OpKind::Mul, vec![a, b])
    }

    pub fn div(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.add_node(format!("div_{}_{}", a.0, b.0), OpKind::Div, vec![a, b])
    }

    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.add_node(
            format!("matmul_{}_{}", a.0, b.0),
            OpKind::MatMul,
            vec![a, b],
        )
    }

    pub fn relu(&mut self, x: NodeId) -> NodeId {
        self.add_node(format!("relu_{}", x.0), OpKind::Relu, vec![x])
    }

    pub fn sigmoid(&mut self, x: NodeId) -> NodeId {
        self.add_node(format!("sigmoid_{}", x.0), OpKind::Sigmoid, vec![x])
    }

    pub fn tanh(&mut self, x: NodeId) -> NodeId {
        self.add_node(format!("tanh_{}", x.0), OpKind::Tanh, vec![x])
    }

    pub fn softmax(&mut self, x: NodeId, axis: isize) -> NodeId {
        self.add_node(
            format!("softmax_{}", x.0),
            OpKind::Softmax { axis },
            vec![x],
        )
    }

    pub fn sum(&mut self, x: NodeId) -> NodeId {
        self.add_node(format!("sum_{}", x.0), OpKind::Sum, vec![x])
    }

    pub fn mean(&mut self, x: NodeId) -> NodeId {
        self.add_node(format!("mean_{}", x.0), OpKind::Mean, vec![x])
    }

    /// Optimization Pass 1: Constant Folding.
    ///
    /// Pre-evaluates any subgraph whose inputs are all `OpKind::Const` and replaces
    /// the node in-place with a folded `OpKind::Const`. Returns number of folded nodes.
    pub fn fold_constants(&mut self) -> Result<usize> {
        let mut folded = 0usize;
        for idx in 0..self.nodes.len() {
            let op = self.nodes[idx].op.clone();
            let inputs = self.nodes[idx].inputs.clone();
            if matches!(op, OpKind::Placeholder { .. } | OpKind::Const(_)) {
                continue;
            }
            if let Some(id) = inputs.iter().find(|id| id.0 >= idx) {
                return Err(TfError::GraphError(format!(
                    "Invalid input {id:?} for node {idx}"
                )));
            }
            let all_const = inputs
                .iter()
                .all(|in_id| matches!(self.nodes[in_id.0].op, OpKind::Const(_)));
            if !all_const {
                continue;
            }
            let input_vals: Vec<Tensor> = inputs
                .iter()
                .map(|in_id| match &self.nodes[in_id.0].op {
                    OpKind::Const(t) => t.clone(),
                    _ => unreachable!(),
                })
                .collect();
            let val = eval_op(&op, &input_vals)?;
            self.nodes[idx].op = OpKind::Const(val);
            self.nodes[idx].inputs.clear();
            folded += 1;
        }
        Ok(folded)
    }

    /// Compute the reachable set of nodes required to evaluate `targets`
    /// (used for Dead Code Elimination during execution).
    pub fn reachable_from(&self, targets: &[NodeId]) -> HashSet<NodeId> {
        let mut visited = HashSet::new();
        let mut stack: Vec<NodeId> = targets.to_vec();
        while let Some(id) = stack.pop() {
            if let Some(node) = self.nodes.get(id.0) {
                if visited.insert(id) {
                    stack.extend(node.inputs.iter().copied());
                }
            }
        }
        visited
    }

    /// Execute the graph to compute `targets`, feeding placeholder values from `feeds`.
    /// Automatically skips dead nodes unreachable from `targets`.
    pub fn run(&self, targets: &[NodeId], feeds: &HashMap<&str, Tensor>) -> Result<Vec<Tensor>> {
        let live = self.reachable_from(targets);
        let mut env: HashMap<NodeId, Tensor> = HashMap::with_capacity(live.len());

        // Because nodes are appended strictly after their inputs, ascending NodeId order
        // is already a valid topological sort!
        for node in &self.nodes {
            if !live.contains(&node.id) {
                continue;
            }
            let val = match &node.op {
                OpKind::Placeholder { name } => feeds
                    .get(name.as_str())
                    .cloned()
                    .ok_or_else(|| TfError::GraphError(format!("Missing feed for '{name}'")))?,
                OpKind::Const(t) => t.clone(),
                op => {
                    let in_vals: Vec<Tensor> = node
                        .inputs
                        .iter()
                        .map(|id| {
                            env.get(id).cloned().ok_or_else(|| {
                                TfError::GraphError(format!("Missing input node {:?}", id))
                            })
                        })
                        .collect::<Result<_>>()?;
                    eval_op(op, &in_vals)?
                }
            };
            env.insert(node.id, val);
        }

        targets
            .iter()
            .map(|id| {
                env.get(id)
                    .cloned()
                    .ok_or_else(|| TfError::GraphError(format!("Target node {:?} not found", id)))
            })
            .collect()
    }
}

fn eval_op(op: &OpKind, inputs: &[Tensor]) -> Result<Tensor> {
    match op {
        OpKind::Add => inputs[0].add(&inputs[1]),
        OpKind::Sub => inputs[0].sub(&inputs[1]),
        OpKind::Mul => inputs[0].mul(&inputs[1]),
        OpKind::Div => inputs[0].div(&inputs[1]),
        OpKind::MatMul => inputs[0].matmul(&inputs[1]),
        OpKind::Relu => inputs[0].relu(),
        OpKind::Sigmoid => inputs[0].sigmoid(),
        OpKind::Tanh => inputs[0].tanh(),
        OpKind::Softmax { axis } => inputs[0].softmax(*axis),
        OpKind::Sum => inputs[0].sum(),
        OpKind::Mean => inputs[0].mean(),
        OpKind::Placeholder { .. } | OpKind::Const(_) => {
            Err(TfError::GraphError("unexpected leaf op in eval_op".into()))
        }
    }
}
