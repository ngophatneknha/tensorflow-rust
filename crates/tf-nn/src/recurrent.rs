//! Differentiable batch-first recurrent layers with explicit, reusable state.
use crate::{sequence::*, Initializer, Layer};
use tf_autograd::{TrackedTensor as T, Variable};
use tf_core::{DType, Result, SliceArg, Tensor};

#[derive(Clone, Debug)]
struct Gates {
    input: usize,
    hidden: usize,
    kernel: Variable,
    recurrent: Variable,
    bias: Variable,
}
impl Gates {
    fn new(input: usize, hidden: usize, count: usize, name: &str) -> Result<Self> {
        let width = hidden
            .checked_mul(count)
            .ok_or_else(|| invalid("invalid gate width"))?;
        matrix(input, width)?;
        matrix(hidden, width)?;
        let kernel = |n, label| {
            Variable::named(
                Initializer::GlorotUniform.init([n, width], n, width),
                format!("{name}/{label}"),
                true,
            )
        };
        let mut bias = vec![0.; width];
        // LSTM has a unit forget bias.
        if count == 4 {
            bias[hidden..2 * hidden].fill(1.);
        }
        Ok(Self {
            input,
            hidden,
            kernel: kernel(input, "kernel"),
            recurrent: kernel(hidden, "recurrent_kernel"),
            bias: Variable::named(Tensor::from_1d(&bias), format!("{name}/bias"), true),
        })
    }
    fn vars(&self) -> Vec<Variable> {
        vec![
            self.kernel.clone(),
            self.recurrent.clone(),
            self.bias.clone(),
        ]
    }
    fn state(&self, initial: Option<&T>, batch: usize) -> Result<T> {
        match initial {
            None => Ok(Tensor::zeros([batch, self.hidden]).into()),
            Some(t) if t.dims() == [batch, self.hidden] && t.dtype() == DType::F32 => Ok(t.clone()),
            _ => Err(invalid("expected f32 state [batch, hidden]")),
        }
    }
    fn gate(&self, x: &T, i: usize) -> Result<T> {
        let start = (self.hidden * i) as isize;
        x.slice(&[
            SliceArg::Full,
            SliceArg::range(Some(start), Some(start + self.hidden as isize), 1),
        ])
    }
    fn project(&self, x: &T) -> Result<T> {
        x.matmul(&self.kernel.read())?.add(&self.bias.read())
    }
}

fn select(mask: Option<&Tensor>, next: T, prev: &T) -> Result<T> {
    if let Some(m) = mask {
        T::where_cond(m, &next, prev)
    } else {
        Ok(next)
    }
}
fn active(lengths: Option<&[usize]>, step: usize) -> Result<Option<Tensor>> {
    lengths
        .map(|l| Tensor::from_vec_bool(l.iter().map(|&n| step < n).collect(), [l.len(), 1]))
        .transpose()
}
fn emit(mask: Option<&Tensor>, h: &T) -> Result<T> {
    select(mask, h.clone(), &Tensor::scalar(0.).into())?.expand_dims(1)
}
fn stack(steps: &[T]) -> Result<T> {
    T::concat(&steps.iter().collect::<Vec<_>>(), 1)
}

#[derive(Debug, Clone)]
pub struct LstmOutput {
    pub sequence: T,
    pub hidden: T,
    pub cell: T,
}

/// Gate order is input, forget, candidate, output. Defaults to final hidden state.
#[derive(Debug, Clone)]
pub struct Lstm {
    gates: Gates,
    sequences: bool,
}
impl Lstm {
    pub fn new(input: usize, hidden: usize) -> Result<Self> {
        Ok(Self {
            gates: Gates::new(input, hidden, 4, "lstm")?,
            sequences: false,
        })
    }
    pub fn return_sequences(mut self, enabled: bool) -> Self {
        self.sequences = enabled;
        self
    }
    /// Initial state is (hidden, cell). Padding emits zero and preserves both states.
    pub fn run(
        &self,
        x: &T,
        initial: Option<(&T, &T)>,
        lengths: Option<&[usize]>,
    ) -> Result<LstmOutput> {
        let g = &self.gates;
        let (batch, time) = sequence(x, g.input)?;
        lengths_ok(lengths, batch, time)?;
        let mut h = g.state(initial.map(|s| s.0), batch)?;
        let mut c = g.state(initial.map(|s| s.1), batch)?;
        let projected = g.project(x)?;
        let u = g.recurrent.read();
        let mut steps = Vec::with_capacity(time);
        for t in 0..time {
            let mask = active(lengths, t)?;
            let gates = projected
                .slice(&[SliceArg::Full, SliceArg::Index(t as isize)])?
                .add(&h.matmul(&u)?)?;
            let i = g.gate(&gates, 0)?.sigmoid()?;
            let f = g.gate(&gates, 1)?.sigmoid()?;
            let candidate = g.gate(&gates, 2)?.tanh()?;
            let o = g.gate(&gates, 3)?.sigmoid()?;
            c = select(mask.as_ref(), f.mul(&c)?.add(&i.mul(&candidate)?)?, &c)?;
            h = select(mask.as_ref(), o.mul(&c.tanh()?)?, &h)?;
            steps.push(emit(mask.as_ref(), &h)?);
        }
        Ok(LstmOutput {
            sequence: stack(&steps)?,
            hidden: h,
            cell: c,
        })
    }
}
impl Layer for Lstm {
    fn name(&self) -> &str {
        "lstm"
    }
    fn layer_type(&self) -> &'static str {
        "LSTM"
    }
    fn call(&self, x: &T, _training: bool) -> Result<T> {
        let out = self.run(x, None, None)?;
        Ok(if self.sequences {
            out.sequence
        } else {
            out.hidden
        })
    }
    fn trainable_variables(&self) -> Vec<Variable> {
        self.gates.vars()
    }
}

#[derive(Debug, Clone)]
pub struct GruOutput {
    pub sequence: T,
    pub hidden: T,
}

/// Reset-after GRU. Gate order is update, reset, candidate. Two separate biases.
#[derive(Debug, Clone)]
pub struct Gru {
    gates: Gates,
    recurrent_bias: Variable,
    sequences: bool,
}
impl Gru {
    pub fn new(input: usize, hidden: usize) -> Result<Self> {
        let gates = Gates::new(input, hidden, 3, "gru")?;
        Ok(Self {
            gates,
            recurrent_bias: Variable::named(
                Tensor::zeros([3 * hidden]),
                "gru/recurrent_bias",
                true,
            ),
            sequences: false,
        })
    }
    pub fn return_sequences(mut self, enabled: bool) -> Self {
        self.sequences = enabled;
        self
    }
    /// Initial hidden state defaults to zero. Valid lengths describe right-padded sequences.
    pub fn run(&self, x: &T, initial: Option<&T>, lengths: Option<&[usize]>) -> Result<GruOutput> {
        let g = &self.gates;
        let (batch, time) = sequence(x, g.input)?;
        lengths_ok(lengths, batch, time)?;
        let mut h = g.state(initial, batch)?;
        let projected = g.project(x)?;
        let u = g.recurrent.read();
        let b = self.recurrent_bias.read();
        let mut steps = Vec::with_capacity(time);
        for t in 0..time {
            let mask = active(lengths, t)?;
            let a = projected.slice(&[SliceArg::Full, SliceArg::Index(t as isize)])?;
            let recurrent = h.matmul(&u)?.add(&b)?;
            let gate = |i| g.gate(&a, i)?.add(&g.gate(&recurrent, i)?)?.sigmoid();
            let z = gate(0)?;
            let r = gate(1)?;
            let n = g
                .gate(&a, 2)?
                .add(&r.mul(&g.gate(&recurrent, 2)?)?)?
                .tanh()?;
            let next = z.mul(&h)?.add(&z.neg()?.add_scalar(1.)?.mul(&n)?)?;
            h = select(mask.as_ref(), next, &h)?;
            steps.push(emit(mask.as_ref(), &h)?);
        }
        Ok(GruOutput {
            sequence: stack(&steps)?,
            hidden: h,
        })
    }
}
impl Layer for Gru {
    fn name(&self) -> &str {
        "gru"
    }
    fn layer_type(&self) -> &'static str {
        "GRU"
    }
    fn call(&self, x: &T, _training: bool) -> Result<T> {
        let out = self.run(x, None, None)?;
        Ok(if self.sequences {
            out.sequence
        } else {
            out.hidden
        })
    }
    fn trainable_variables(&self) -> Vec<Variable> {
        let mut v = self.gates.vars();
        v.push(self.recurrent_bias.clone());
        v
    }
}
