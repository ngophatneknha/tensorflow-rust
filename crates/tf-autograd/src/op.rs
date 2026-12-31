use crate::variable::TrackedTensor;
use std::fmt;
use std::sync::Arc;
use tf_core::{Padding, Result, Shape, SliceArg, Tensor};

/// Unique identifier for a tensor or variable node tracked by a `GradientTape`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(pub u64);

/// Type alias for user-defined custom VJP closures (`@tf.custom_gradient`).
pub type CustomVjpFn = Arc<dyn Fn(&TrackedTensor) -> Result<Vec<TrackedTensor>> + Send + Sync>;

/// Backward VJP (Vector-Jacobian Product) operation recorded on a `GradientTape`.
///
/// Operands are stored as `TrackedTensor`s so that computing `backward_tracked`
/// inside an outer `GradientTape` automatically builds the higher-order derivative graph
/// (enabling 2nd, 3rd, ..., N-th order differentiation, Hessians, WGAN-GP, and PINNs).
#[derive(Clone)]
pub enum BackwardOp {
    Add {
        lhs_id: TensorId,
        rhs_id: TensorId,
        lhs_shape: Shape,
        rhs_shape: Shape,
    },
    Sub {
        lhs_id: TensorId,
        rhs_id: TensorId,
        lhs_shape: Shape,
        rhs_shape: Shape,
    },
    Mul {
        lhs: TrackedTensor,
        rhs: TrackedTensor,
    },
    Div {
        lhs: TrackedTensor,
        rhs: TrackedTensor,
    },
    PowScalar {
        base: TrackedTensor,
        exp: f32,
    },
    Neg {
        x_id: TensorId,
    },
    Exp {
        x_id: TensorId,
        out: TrackedTensor,
    },
    Log {
        x: TrackedTensor,
    },
    Sqrt {
        x_id: TensorId,
        out: TrackedTensor,
    },
    Square {
        x: TrackedTensor,
    },
    Sin {
        x: TrackedTensor,
    },
    Cos {
        x: TrackedTensor,
    },
    Tanh {
        x_id: TensorId,
        out: TrackedTensor,
    },
    Sigmoid {
        x_id: TensorId,
        out: TrackedTensor,
    },
    Softplus {
        x: TrackedTensor,
    },
    Relu {
        x: TrackedTensor,
    },
    LeakyRelu {
        x: TrackedTensor,
        alpha: f32,
    },
    Gelu {
        x: TrackedTensor,
    },
    Clamp {
        x: TrackedTensor,
        min: f32,
        max: f32,
    },
    MatMul {
        lhs: TrackedTensor,
        rhs: TrackedTensor,
    },
    Concat {
        axis: usize,
        parts: Vec<(TensorId, usize)>,
    },
    Slice {
        x_id: TensorId,
        input_shape: Shape,
        specs: Vec<SliceArg>,
    },
    SliceScatter {
        x_id: TensorId,
        specs: Vec<SliceArg>,
    },
    Reshape {
        x_id: TensorId,
        input_shape: Shape,
    },
    Permute {
        x_id: TensorId,
        inv_perm: Vec<usize>,
    },
    ExpandDims {
        x_id: TensorId,
        axis: isize,
    },
    BroadcastTo {
        x_id: TensorId,
        input_shape: Shape,
    },
    Sum {
        x_id: TensorId,
        input_shape: Shape,
        axes: Vec<usize>,
        keep_dims: bool,
    },
    Mean {
        x_id: TensorId,
        input_shape: Shape,
        axes: Vec<usize>,
        keep_dims: bool,
        count: usize,
    },
    Softmax {
        x_id: TensorId,
        out: TrackedTensor,
        axis: isize,
    },
    LogSoftmax {
        x_id: TensorId,
        out: TrackedTensor,
        axis: isize,
    },
    Conv2d {
        input: TrackedTensor,
        kernel: TrackedTensor,
        strides: [usize; 2],
        padding: Padding,
    },
    MaxPool2d {
        input_id: TensorId,
        input_shape: Shape,
        argmax_indices: Vec<usize>,
    },
    ScaleMask {
        x_id: TensorId,
        mask: Tensor,
    },
    WhereCond {
        cond: Tensor,
        x_id: TensorId,
        y_id: TensorId,
        x_shape: Shape,
        y_shape: Shape,
    },
    Einsum {
        equation: String,
        operands: Vec<TrackedTensor>,
    },
    Custom {
        input_ids: Vec<TensorId>,
        vjp: CustomVjpFn,
    },
}

impl fmt::Debug for BackwardOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackwardOp::Custom { input_ids, .. } => f
                .debug_struct("Custom")
                .field("input_ids", input_ids)
                .finish(),
            _ => f.write_str("BackwardOp"),
        }
    }
}

fn expand_reduced_grad_tracked(
    grad_out: &TrackedTensor,
    input_shape: &Shape,
    axes: &[usize],
    keep_dims: bool,
) -> Result<TrackedTensor> {
    let mut g = grad_out.clone();
    if !keep_dims {
        let mut sorted_axes = axes.to_vec();
        sorted_axes.sort_unstable();
        for ax in sorted_axes {
            g = g.expand_dims(ax as isize)?;
        }
    }
    g.broadcast_to(input_shape.clone())
}

impl BackwardOp {
    /// Return all input `TensorId`s consumed by this operation.
    pub fn input_ids(&self) -> Vec<TensorId> {
        match self {
            BackwardOp::Add { lhs_id, rhs_id, .. } | BackwardOp::Sub { lhs_id, rhs_id, .. } => {
                vec![*lhs_id, *rhs_id]
            }
            BackwardOp::Mul { lhs, rhs }
            | BackwardOp::Div { lhs, rhs }
            | BackwardOp::MatMul { lhs, rhs } => vec![lhs.id(), rhs.id()],
            BackwardOp::Conv2d { input, kernel, .. } => vec![input.id(), kernel.id()],
            BackwardOp::PowScalar { base, .. } => vec![base.id()],
            BackwardOp::Log { x }
            | BackwardOp::Square { x }
            | BackwardOp::Sin { x }
            | BackwardOp::Cos { x }
            | BackwardOp::Softplus { x }
            | BackwardOp::Relu { x }
            | BackwardOp::LeakyRelu { x, .. }
            | BackwardOp::Gelu { x }
            | BackwardOp::Clamp { x, .. } => vec![x.id()],
            BackwardOp::Concat { parts, .. } => parts.iter().map(|&(id, _)| id).collect(),
            BackwardOp::Slice { x_id, .. }
            | BackwardOp::SliceScatter { x_id, .. }
            | BackwardOp::Neg { x_id }
            | BackwardOp::Exp { x_id, .. }
            | BackwardOp::Sqrt { x_id, .. }
            | BackwardOp::Tanh { x_id, .. }
            | BackwardOp::Sigmoid { x_id, .. }
            | BackwardOp::Reshape { x_id, .. }
            | BackwardOp::Permute { x_id, .. }
            | BackwardOp::ExpandDims { x_id, .. }
            | BackwardOp::BroadcastTo { x_id, .. }
            | BackwardOp::Sum { x_id, .. }
            | BackwardOp::Mean { x_id, .. }
            | BackwardOp::Softmax { x_id, .. }
            | BackwardOp::LogSoftmax { x_id, .. }
            | BackwardOp::ScaleMask { x_id, .. } => vec![*x_id],
            BackwardOp::MaxPool2d { input_id, .. } => vec![*input_id],
            BackwardOp::WhereCond { x_id, y_id, .. } => vec![*x_id, *y_id],
            BackwardOp::Einsum { operands, .. } => operands.iter().map(|t| t.id()).collect(),
            BackwardOp::Custom { input_ids, .. } => input_ids.clone(),
        }
    }

    /// Differentiable VJP returning `TrackedTensor`s so nested `GradientTape`s can
    /// record the backward pass for higher-order derivatives (2nd, 3rd, ... order).
    pub fn backward_tracked(
        &self,
        grad_out: &TrackedTensor,
    ) -> Result<Vec<(TensorId, TrackedTensor)>> {
        match self {
            BackwardOp::Concat { axis, parts } => {
                let mut start = 0;
                let mut specs = vec![SliceArg::Full; axis + 1];
                let mut grads = Vec::with_capacity(parts.len());
                for &(id, width) in parts {
                    let end = start + width as isize;
                    specs[*axis] = SliceArg::range(Some(start), Some(end), 1);
                    grads.push((id, grad_out.slice(&specs)?));
                    start = end;
                }
                Ok(grads)
            }
            BackwardOp::Slice {
                x_id,
                input_shape,
                specs,
            } => {
                let grad = TrackedTensor::from_op(
                    grad_out.tensor().slice_scatter(input_shape, specs)?,
                    BackwardOp::SliceScatter {
                        x_id: grad_out.id(),
                        specs: specs.clone(),
                    },
                );
                Ok(vec![(*x_id, grad)])
            }
            BackwardOp::SliceScatter { x_id, specs } => Ok(vec![(*x_id, grad_out.slice(specs)?)]),
            BackwardOp::Add {
                lhs_id,
                rhs_id,
                lhs_shape,
                rhs_shape,
            } => Ok(vec![
                (*lhs_id, grad_out.unbroadcast_to(lhs_shape)?),
                (*rhs_id, grad_out.unbroadcast_to(rhs_shape)?),
            ]),

            BackwardOp::Sub {
                lhs_id,
                rhs_id,
                lhs_shape,
                rhs_shape,
            } => Ok(vec![
                (*lhs_id, grad_out.unbroadcast_to(lhs_shape)?),
                (*rhs_id, grad_out.neg()?.unbroadcast_to(rhs_shape)?),
            ]),

            BackwardOp::Mul { lhs, rhs } => {
                let d_lhs = grad_out.mul(rhs)?.unbroadcast_to(lhs.shape())?;
                let d_rhs = grad_out.mul(lhs)?.unbroadcast_to(rhs.shape())?;
                Ok(vec![(lhs.id(), d_lhs), (rhs.id(), d_rhs)])
            }

            BackwardOp::Div { lhs, rhs } => {
                let d_lhs = grad_out.div(rhs)?.unbroadcast_to(lhs.shape())?;
                let denom = rhs.square()?;
                let d_rhs = grad_out
                    .neg()?
                    .mul(lhs)?
                    .div(&denom)?
                    .unbroadcast_to(rhs.shape())?;
                Ok(vec![(lhs.id(), d_lhs), (rhs.id(), d_rhs)])
            }

            BackwardOp::PowScalar { base, exp } => {
                let local = base.pow_scalar(exp - 1.0)?.mul_scalar(*exp)?;
                Ok(vec![(base.id(), grad_out.mul(&local)?)])
            }

            BackwardOp::Neg { x_id } => Ok(vec![(*x_id, grad_out.neg()?)]),

            BackwardOp::Exp { x_id, out } => Ok(vec![(*x_id, grad_out.mul(out)?)]),

            BackwardOp::Log { x } => Ok(vec![(x.id(), grad_out.div(x)?)]),

            BackwardOp::Sqrt { x_id, out } => {
                let two_out = out.mul_scalar(2.0)?;
                Ok(vec![(*x_id, grad_out.div(&two_out)?)])
            }

            BackwardOp::Square { x } => Ok(vec![(x.id(), grad_out.mul(x)?.mul_scalar(2.0)?)]),

            BackwardOp::Sin { x } => Ok(vec![(x.id(), grad_out.mul(&x.cos()?)?)]),

            BackwardOp::Cos { x } => Ok(vec![(x.id(), grad_out.mul(&x.sin()?.neg()?)?)]),

            BackwardOp::Tanh { x_id, out } => {
                let one = TrackedTensor::constant(Tensor::scalar(1.0));
                let one_minus = one.sub(&out.square()?)?;
                Ok(vec![(*x_id, grad_out.mul(&one_minus)?)])
            }

            BackwardOp::Sigmoid { x_id, out } => {
                let one = TrackedTensor::constant(Tensor::scalar(1.0));
                let one_minus = one.sub(out)?;
                let local = out.mul(&one_minus)?;
                Ok(vec![(*x_id, grad_out.mul(&local)?)])
            }

            BackwardOp::Softplus { x } => Ok(vec![(x.id(), grad_out.mul(&x.sigmoid()?)?)]),
            BackwardOp::Relu { x } => {
                let mask = x.tensor().gt(&Tensor::scalar(0.0))?;
                Ok(vec![(x.id(), grad_out.apply_mask(mask)?)])
            }

            BackwardOp::LeakyRelu { x, alpha } => {
                let cond = x.tensor().gt(&Tensor::scalar(0.0))?;
                let grad_neg = grad_out.mul_scalar(*alpha)?;
                let dx = TrackedTensor::where_cond(&cond, grad_out, &grad_neg)?;
                Ok(vec![(x.id(), dx)])
            }

            BackwardOp::Gelu { x } => {
                let c = (2.0f32 / std::f32::consts::PI).sqrt();
                let x2 = x.square()?;
                let x3 = x2.mul(x)?;
                let inner = x.add(&x3.mul_scalar(0.044715)?)?.mul_scalar(c)?;
                let t = inner.tanh()?;
                let one = TrackedTensor::constant(Tensor::scalar(1.0));
                let one_minus_t2 = one.sub(&t.square()?)?;
                let du_dx = x2
                    .mul_scalar(3.0 * 0.044715)?
                    .add_scalar(1.0)?
                    .mul_scalar(c)?;
                let term1 = t.add_scalar(1.0)?.mul_scalar(0.5)?;
                let term2 = x.mul(&one_minus_t2)?.mul(&du_dx)?.mul_scalar(0.5)?;
                let local = term1.add(&term2)?;
                Ok(vec![(x.id(), grad_out.mul(&local)?)])
            }

            BackwardOp::Clamp { x, min, max } => {
                let ge_min = x.tensor().ge(&Tensor::scalar(*min))?;
                let le_max = x.tensor().le(&Tensor::scalar(*max))?;
                let mask = ge_min.mul(&le_max)?;
                Ok(vec![(x.id(), grad_out.apply_mask(mask)?)])
            }

            BackwardOp::MatMul { lhs, rhs } => {
                let rhs_t = rhs.transpose_axes(-2, -1)?;
                let lhs_t = lhs.transpose_axes(-2, -1)?;
                let d_lhs = grad_out.matmul(&rhs_t)?.unbroadcast_to(lhs.shape())?;
                let d_rhs = lhs_t.matmul(grad_out)?.unbroadcast_to(rhs.shape())?;
                Ok(vec![(lhs.id(), d_lhs), (rhs.id(), d_rhs)])
            }

            BackwardOp::Reshape { x_id, input_shape } => {
                let dims: Vec<isize> = input_shape.dims().iter().map(|&d| d as isize).collect();
                Ok(vec![(*x_id, grad_out.reshape(&dims)?)])
            }

            BackwardOp::Permute { x_id, inv_perm } => {
                Ok(vec![(*x_id, grad_out.permute(inv_perm)?)])
            }

            BackwardOp::ExpandDims { x_id, axis } => {
                Ok(vec![(*x_id, grad_out.sum_axes(&[*axis], false)?)])
            }

            BackwardOp::BroadcastTo { x_id, input_shape } => {
                Ok(vec![(*x_id, grad_out.unbroadcast_to(input_shape)?)])
            }

            BackwardOp::Sum {
                x_id,
                input_shape,
                axes,
                keep_dims,
            } => {
                let g = expand_reduced_grad_tracked(grad_out, input_shape, axes, *keep_dims)?;
                Ok(vec![(*x_id, g)])
            }

            BackwardOp::Mean {
                x_id,
                input_shape,
                axes,
                keep_dims,
                count,
            } => {
                let g = expand_reduced_grad_tracked(grad_out, input_shape, axes, *keep_dims)?
                    .div_scalar((*count).max(1) as f32)?;
                Ok(vec![(*x_id, g)])
            }

            BackwardOp::Softmax { x_id, out, axis } => {
                let dot = grad_out.mul(out)?.sum_axes(&[*axis], true)?;
                let dx = out.mul(&grad_out.sub(&dot)?)?;
                Ok(vec![(*x_id, dx)])
            }

            BackwardOp::LogSoftmax { x_id, out, axis } => {
                let sum_g = grad_out.sum_axes(&[*axis], true)?;
                let dx = grad_out.sub(&out.exp()?.mul(&sum_g)?)?;
                Ok(vec![(*x_id, dx)])
            }

            BackwardOp::Conv2d {
                input,
                kernel,
                strides,
                padding,
            } => {
                let d_input = Tensor::conv2d_backward_input(
                    grad_out.tensor(),
                    kernel.tensor(),
                    input.shape(),
                    *strides,
                    *padding,
                )?;
                let d_kernel = Tensor::conv2d_backward_kernel(
                    input.tensor(),
                    grad_out.tensor(),
                    kernel.shape(),
                    *strides,
                    *padding,
                )?;
                Ok(vec![
                    (input.id(), TrackedTensor::constant(d_input)),
                    (kernel.id(), TrackedTensor::constant(d_kernel)),
                ])
            }

            BackwardOp::MaxPool2d {
                input_id,
                input_shape,
                argmax_indices,
            } => {
                let d_input =
                    Tensor::max_pool2d_backward(grad_out.tensor(), argmax_indices, input_shape)?;
                Ok(vec![(*input_id, TrackedTensor::constant(d_input))])
            }

            BackwardOp::ScaleMask { x_id, mask } => {
                Ok(vec![(*x_id, grad_out.apply_mask(mask.clone())?)])
            }

            BackwardOp::WhereCond {
                cond,
                x_id,
                y_id,
                x_shape,
                y_shape,
            } => {
                let mask_x = cond.cast(tf_core::DType::F32);
                let mask_y = Tensor::scalar(1.0).sub(&mask_x)?;
                let dx = grad_out.apply_mask(mask_x)?.unbroadcast_to(x_shape)?;
                let dy = grad_out.apply_mask(mask_y)?.unbroadcast_to(y_shape)?;
                Ok(vec![(*x_id, dx), (*y_id, dy)])
            }

            BackwardOp::Einsum { equation, operands } => {
                let raw_refs: Vec<&Tensor> = operands.iter().map(|t| t.tensor()).collect();
                let spec = tf_core::einsum::parse_einsum(equation, &raw_refs)?;
                let mut results = Vec::with_capacity(operands.len());
                for (i, op_i) in operands.iter().enumerate() {
                    // VJP for operand i: contract grad_out (with output_sub) and all other operands -> input_subs[i]
                    let mut vjp_lhs_parts: Vec<String> = Vec::with_capacity(operands.len());
                    let mut vjp_ops: Vec<&TrackedTensor> = Vec::with_capacity(operands.len());
                    vjp_lhs_parts.push(spec.output_sub.iter().collect());
                    vjp_ops.push(grad_out);
                    for (j, op_j) in operands.iter().enumerate() {
                        if j != i {
                            vjp_lhs_parts.push(spec.input_subs[j].iter().collect());
                            vjp_ops.push(op_j);
                        }
                    }
                    let target_sub: String = spec.input_subs[i].iter().collect();
                    let vjp_eq = format!("{}->{}", vjp_lhs_parts.join(","), target_sub);
                    let raw_grad = TrackedTensor::einsum(&vjp_eq, &vjp_ops)?;
                    results.push((op_i.id(), raw_grad.unbroadcast_to(op_i.shape())?));
                }
                Ok(results)
            }

            BackwardOp::Custom { input_ids, vjp } => {
                let grads = vjp(grad_out)?;
                Ok(input_ids.iter().copied().zip(grads).collect())
            }
        }
    }
}
