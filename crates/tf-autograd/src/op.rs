use tf_core::{Padding, Result, Shape, Tensor};

/// Unique identifier for a tensor or variable node tracked by a `GradientTape`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(pub u64);

/// Backward VJP (Vector-Jacobian Product) operation recorded on a `GradientTape`.
#[derive(Debug, Clone)]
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
        lhs_id: TensorId,
        rhs_id: TensorId,
        lhs: Tensor,
        rhs: Tensor,
    },
    Div {
        lhs_id: TensorId,
        rhs_id: TensorId,
        lhs: Tensor,
        rhs: Tensor,
    },
    PowScalar {
        base_id: TensorId,
        base: Tensor,
        exp: f32,
    },
    Neg {
        x_id: TensorId,
    },
    Exp {
        x_id: TensorId,
        out: Tensor,
    },
    Log {
        x_id: TensorId,
        x: Tensor,
    },
    Sqrt {
        x_id: TensorId,
        out: Tensor,
    },
    Square {
        x_id: TensorId,
        x: Tensor,
    },
    Sin {
        x_id: TensorId,
        x: Tensor,
    },
    Cos {
        x_id: TensorId,
        x: Tensor,
    },
    Tanh {
        x_id: TensorId,
        out: Tensor,
    },
    Sigmoid {
        x_id: TensorId,
        out: Tensor,
    },
    Relu {
        x_id: TensorId,
        x: Tensor,
    },
    LeakyRelu {
        x_id: TensorId,
        x: Tensor,
        alpha: f32,
    },
    Gelu {
        x_id: TensorId,
        x: Tensor,
    },
    Clamp {
        x_id: TensorId,
        x: Tensor,
        min: f32,
        max: f32,
    },
    MatMul {
        lhs_id: TensorId,
        rhs_id: TensorId,
        lhs: Tensor,
        rhs: Tensor,
    },
    Reshape {
        x_id: TensorId,
        input_shape: Shape,
    },
    Permute {
        x_id: TensorId,
        inv_perm: Vec<usize>,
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
        out: Tensor,
        axis: isize,
    },
    LogSoftmax {
        x_id: TensorId,
        out: Tensor,
        axis: isize,
    },
    Conv2d {
        input_id: TensorId,
        kernel_id: TensorId,
        input: Tensor,
        kernel: Tensor,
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
}

fn expand_reduced_grad(
    grad_out: &Tensor,
    input_shape: &Shape,
    axes: &[usize],
    keep_dims: bool,
) -> Result<Tensor> {
    let mut g = grad_out.clone();
    if !keep_dims {
        let mut sorted_axes = axes.to_vec();
        sorted_axes.sort_unstable();
        for ax in sorted_axes {
            g = g.expand_dims(ax as isize)?;
        }
    }
    g.broadcast_to(input_shape.clone())?.contiguous()
}

impl BackwardOp {
    /// Return all input `TensorId`s consumed by this operation.
    pub fn input_ids(&self) -> Vec<TensorId> {
        match self {
            BackwardOp::Add { lhs_id, rhs_id, .. }
            | BackwardOp::Sub { lhs_id, rhs_id, .. }
            | BackwardOp::Mul { lhs_id, rhs_id, .. }
            | BackwardOp::Div { lhs_id, rhs_id, .. }
            | BackwardOp::MatMul { lhs_id, rhs_id, .. } => vec![*lhs_id, *rhs_id],
            BackwardOp::Conv2d {
                input_id,
                kernel_id,
                ..
            } => vec![*input_id, *kernel_id],
            BackwardOp::PowScalar { base_id, .. } => vec![*base_id],
            BackwardOp::Neg { x_id }
            | BackwardOp::Exp { x_id, .. }
            | BackwardOp::Log { x_id, .. }
            | BackwardOp::Sqrt { x_id, .. }
            | BackwardOp::Square { x_id, .. }
            | BackwardOp::Sin { x_id, .. }
            | BackwardOp::Cos { x_id, .. }
            | BackwardOp::Tanh { x_id, .. }
            | BackwardOp::Sigmoid { x_id, .. }
            | BackwardOp::Relu { x_id, .. }
            | BackwardOp::LeakyRelu { x_id, .. }
            | BackwardOp::Gelu { x_id, .. }
            | BackwardOp::Clamp { x_id, .. }
            | BackwardOp::Reshape { x_id, .. }
            | BackwardOp::Permute { x_id, .. }
            | BackwardOp::Sum { x_id, .. }
            | BackwardOp::Mean { x_id, .. }
            | BackwardOp::Softmax { x_id, .. }
            | BackwardOp::LogSoftmax { x_id, .. }
            | BackwardOp::ScaleMask { x_id, .. } => vec![*x_id],
            BackwardOp::MaxPool2d { input_id, .. } => vec![*input_id],
        }
    }

    /// Compute the VJP (gradients with respect to each input given upstream `grad_out`).
    pub fn backward(&self, grad_out: &Tensor) -> Result<Vec<(TensorId, Tensor)>> {
        match self {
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

            BackwardOp::Mul {
                lhs_id,
                rhs_id,
                lhs,
                rhs,
            } => {
                let d_lhs = grad_out.mul(rhs)?.unbroadcast_to(lhs.shape())?;
                let d_rhs = grad_out.mul(lhs)?.unbroadcast_to(rhs.shape())?;
                Ok(vec![(*lhs_id, d_lhs), (*rhs_id, d_rhs)])
            }

            BackwardOp::Div {
                lhs_id,
                rhs_id,
                lhs,
                rhs,
            } => {
                let d_lhs = grad_out.div(rhs)?.unbroadcast_to(lhs.shape())?;
                let denom = rhs.square()?;
                let d_rhs = grad_out
                    .neg()?
                    .mul(lhs)?
                    .div(&denom)?
                    .unbroadcast_to(rhs.shape())?;
                Ok(vec![(*lhs_id, d_lhs), (*rhs_id, d_rhs)])
            }

            BackwardOp::PowScalar { base_id, base, exp } => {
                let local = base.pow_scalar(exp - 1.0)?.mul_scalar(*exp)?;
                Ok(vec![(*base_id, grad_out.mul(&local)?)])
            }

            BackwardOp::Neg { x_id } => Ok(vec![(*x_id, grad_out.neg()?)]),

            BackwardOp::Exp { x_id, out } => Ok(vec![(*x_id, grad_out.mul(out)?)]),

            BackwardOp::Log { x_id, x } => Ok(vec![(*x_id, grad_out.div(x)?)]),

            BackwardOp::Sqrt { x_id, out } => {
                let two_out = out.mul_scalar(2.0)?;
                Ok(vec![(*x_id, grad_out.div(&two_out)?)])
            }

            BackwardOp::Square { x_id, x } => {
                Ok(vec![(*x_id, grad_out.mul(x)?.mul_scalar(2.0)?)])
            }

            BackwardOp::Sin { x_id, x } => Ok(vec![(*x_id, grad_out.mul(&x.cos()?)?)]),

            BackwardOp::Cos { x_id, x } => Ok(vec![(*x_id, grad_out.mul(&x.sin()?.neg()?)?)]),

            BackwardOp::Tanh { x_id, out } => {
                let one_minus = Tensor::scalar(1.0).sub(&out.square()?)?;
                Ok(vec![(*x_id, grad_out.mul(&one_minus)?)])
            }

            BackwardOp::Sigmoid { x_id, out } => {
                let one_minus = Tensor::scalar(1.0).sub(out)?;
                let local = out.mul(&one_minus)?;
                Ok(vec![(*x_id, grad_out.mul(&local)?)])
            }

            BackwardOp::Relu { x_id, x } => {
                let mask = x.gt(&Tensor::scalar(0.0))?;
                Ok(vec![(*x_id, grad_out.mul(&mask)?)])
            }

            BackwardOp::LeakyRelu { x_id, x, alpha } => {
                let cond = x.gt(&Tensor::scalar(0.0))?;
                let grad_neg = grad_out.mul_scalar(*alpha)?;
                let dx = Tensor::where_cond(&cond, grad_out, &grad_neg)?;
                Ok(vec![(*x_id, dx)])
            }

            BackwardOp::Gelu { x_id, x } => {
                let c = (2.0f32 / std::f32::consts::PI).sqrt();
                let x2 = x.square()?;
                let x3 = x2.mul(x)?;
                let inner = x.add(&x3.mul_scalar(0.044715)?)?.mul_scalar(c)?;
                let t = inner.tanh()?;
                let one_minus_t2 = Tensor::scalar(1.0).sub(&t.square()?)?;
                let du_dx = x2
                    .mul_scalar(3.0 * 0.044715)?
                    .add_scalar(1.0)?
                    .mul_scalar(c)?;
                let term1 = t.add_scalar(1.0)?.mul_scalar(0.5)?;
                let term2 = x.mul(&one_minus_t2)?.mul(&du_dx)?.mul_scalar(0.5)?;
                let local = term1.add(&term2)?;
                Ok(vec![(*x_id, grad_out.mul(&local)?)])
            }

            BackwardOp::Clamp { x_id, x, min, max } => {
                let ge_min = x.ge(&Tensor::scalar(*min))?;
                let le_max = x.le(&Tensor::scalar(*max))?;
                let mask = ge_min.mul(&le_max)?;
                Ok(vec![(*x_id, grad_out.mul(&mask)?)])
            }

            BackwardOp::MatMul {
                lhs_id,
                rhs_id,
                lhs,
                rhs,
            } => {
                let rhs_t = rhs.transpose_axes(-2, -1)?;
                let lhs_t = lhs.transpose_axes(-2, -1)?;
                let d_lhs = grad_out.matmul(&rhs_t)?.unbroadcast_to(lhs.shape())?;
                let d_rhs = lhs_t.matmul(grad_out)?.unbroadcast_to(rhs.shape())?;
                Ok(vec![(*lhs_id, d_lhs), (*rhs_id, d_rhs)])
            }

            BackwardOp::Reshape { x_id, input_shape } => {
                let dims: Vec<isize> = input_shape.dims().iter().map(|&d| d as isize).collect();
                Ok(vec![(*x_id, grad_out.reshape(&dims)?)])
            }

            BackwardOp::Permute { x_id, inv_perm } => {
                Ok(vec![(*x_id, grad_out.permute(inv_perm)?)])
            }

            BackwardOp::Sum {
                x_id,
                input_shape,
                axes,
                keep_dims,
            } => {
                let g = expand_reduced_grad(grad_out, input_shape, axes, *keep_dims)?;
                Ok(vec![(*x_id, g)])
            }

            BackwardOp::Mean {
                x_id,
                input_shape,
                axes,
                keep_dims,
                count,
            } => {
                let g = expand_reduced_grad(grad_out, input_shape, axes, *keep_dims)?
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
                input_id,
                kernel_id,
                input,
                kernel,
                strides,
                padding,
            } => {
                let d_input = Tensor::conv2d_backward_input(
                    grad_out,
                    kernel,
                    input.shape(),
                    *strides,
                    *padding,
                )?;
                let d_kernel = Tensor::conv2d_backward_kernel(
                    input,
                    grad_out,
                    kernel.shape(),
                    *strides,
                    *padding,
                )?;
                Ok(vec![(*input_id, d_input), (*kernel_id, d_kernel)])
            }

            BackwardOp::MaxPool2d {
                input_id,
                input_shape,
                argmax_indices,
            } => {
                let d_input =
                    Tensor::max_pool2d_backward(grad_out, argmax_indices, input_shape)?;
                Ok(vec![(*input_id, d_input)])
            }

            BackwardOp::ScaleMask { x_id, mask } => Ok(vec![(*x_id, grad_out.mul(mask)?)]),
        }
    }
}
