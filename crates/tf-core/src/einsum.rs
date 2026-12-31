use crate::error::{Result, TfError};
use crate::shape::Shape;
use crate::tensor::Tensor;
use std::collections::{BTreeMap, HashMap};

/// Parsed Einstein summation equation.
#[derive(Debug, Clone)]
pub struct EinsumSpec {
    pub input_subs: Vec<Vec<char>>,
    pub output_sub: Vec<char>,
}

/// Expand ellipsis `...` in subscript strings into synthetic uppercase labels (`A`, `B`, ...).
fn expand_ellipsis(sub: &str, rank: usize, ellipsis_labels: &[char]) -> Result<Vec<char>> {
    if let Some(pos) = sub.find("...") {
        let left: Vec<char> = sub[..pos].chars().collect();
        let right: Vec<char> = sub[pos + 3..].chars().collect();
        let explicit = left.len() + right.len();
        if explicit > rank {
            return Err(TfError::InvalidArgument(format!(
                "einsum subscript '{sub}' has more explicit labels than tensor rank {rank}"
            )));
        }
        let n_ell = rank - explicit;
        // Take the trailing `n_ell` labels from `ellipsis_labels` (right-aligned broadcasting)
        let ell_slice = &ellipsis_labels[ellipsis_labels.len() - n_ell..];
        let mut out = Vec::with_capacity(rank);
        out.extend(left);
        out.extend_from_slice(ell_slice);
        out.extend(right);
        Ok(out)
    } else {
        let chars: Vec<char> = sub.chars().collect();
        if chars.len() != rank {
            return Err(TfError::InvalidArgument(format!(
                "einsum subscript '{sub}' length {} does not match tensor rank {rank}",
                chars.len()
            )));
        }
        Ok(chars)
    }
}

pub fn parse_einsum(equation: &str, operands: &[&Tensor]) -> Result<EinsumSpec> {
    let clean: String = equation.chars().filter(|c| !c.is_whitespace()).collect();
    let (lhs_str, rhs_opt) = match clean.split_once("->") {
        Some((l, r)) => (l, Some(r)),
        None => (clean.as_str(), None),
    };
    let raw_inputs: Vec<&str> = lhs_str.split(',').collect();
    if raw_inputs.len() != operands.len() {
        return Err(TfError::InvalidArgument(format!(
            "einsum equation '{}' expects {} operands, got {}",
            equation,
            raw_inputs.len(),
            operands.len()
        )));
    }

    // Determine max ellipsis rank across operands
    let mut max_ell = 0usize;
    for (&sub, &op) in raw_inputs.iter().zip(operands.iter()) {
        if let Some(pos) = sub.find("...") {
            let explicit = pos + (sub.len() - pos - 3);
            if op.rank() < explicit {
                return Err(TfError::InvalidArgument(format!(
                    "einsum operand rank {} smaller than subscript '{}'",
                    op.rank(),
                    sub
                )));
            }
            max_ell = max_ell.max(op.rank() - explicit);
        }
    }
    // Synthetic labels outside lowercase 'a'..='z' so they never collide with user labels
    let ell_labels: Vec<char> = (0..max_ell)
        .map(|i| char::from_u32(0xE000 + i as u32).unwrap())
        .collect();

    let mut input_subs = Vec::with_capacity(operands.len());
    let mut label_counts: BTreeMap<char, usize> = BTreeMap::new();
    for (&sub, &op) in raw_inputs.iter().zip(operands.iter()) {
        let chars = expand_ellipsis(sub, op.rank(), &ell_labels)?;
        for &c in &chars {
            *label_counts.entry(c).or_insert(0) += 1;
        }
        input_subs.push(chars);
    }

    let output_sub = match rhs_opt {
        Some(rhs) => {
            if let Some(pos) = rhs.find("...") {
                let mut out: Vec<char> = rhs[..pos].chars().collect();
                out.extend_from_slice(&ell_labels);
                out.extend(rhs[pos + 3..].chars());
                out
            } else {
                rhs.chars().collect()
            }
        }
        None => {
            // Implicit output: ellipsis labels first, then labels appearing exactly once in alphabetical order
            let mut out = Vec::new();
            for &c in &ell_labels {
                out.push(c);
            }
            for (&c, &cnt) in &label_counts {
                if cnt == 1 && !ell_labels.contains(&c) {
                    out.push(c);
                }
            }
            out
        }
    };

    Ok(EinsumSpec {
        input_subs,
        output_sub,
    })
}

/// Fast-path binary contraction via permute -> reshape -> matmul -> reshape.
///
/// Handles standard `ij,jk->ik`, batched `bij,bjk->bik`, attention `bhqd,bhkd->bhqk`,
/// outer product `i,j->ij`, dot product `i,i->`, etc.
fn try_fast_binary_matmul(
    a: &Tensor,
    a_sub: &[char],
    b: &Tensor,
    b_sub: &[char],
    out_sub: &[char],
    dim_sizes: &HashMap<char, usize>,
) -> Result<Option<Tensor>> {
    // Must not have repeated labels inside a single operand for this fast path
    let a_unique: std::collections::HashSet<char> = a_sub.iter().copied().collect();
    let b_unique: std::collections::HashSet<char> = b_sub.iter().copied().collect();
    let out_unique: std::collections::HashSet<char> = out_sub.iter().copied().collect();
    if a_unique.len() != a_sub.len()
        || b_unique.len() != b_sub.len()
        || out_unique.len() != out_sub.len()
    {
        return Ok(None);
    }

    // Classify every label into:
    // - batch: in a, b, and out
    // - contract: in a and b, NOT in out
    // - a_free: in a and out, NOT in b
    // - b_free: in b and out, NOT in a
    // If any label appears in only 1 input and NOT in out (pure reduction), fall back to general path.
    let mut batch = Vec::new();
    let mut contract = Vec::new();
    let mut a_free = Vec::new();
    let mut b_free = Vec::new();

    for &c in a_sub {
        let in_b = b_unique.contains(&c);
        let in_out = out_unique.contains(&c);
        match (in_b, in_out) {
            (true, true) => batch.push(c),
            (true, false) => contract.push(c),
            (false, true) => a_free.push(c),
            (false, false) => return Ok(None),
        }
    }
    for &c in b_sub {
        let in_a = a_unique.contains(&c);
        let in_out = out_unique.contains(&c);
        if !in_a {
            if in_out {
                b_free.push(c);
            } else {
                return Ok(None);
            }
        }
    }

    // Ensure no broadcast size-1 mismatch on batch/contract dims (fallback if broadcast needed)
    for (&c, &d) in a_sub.iter().zip(a.dims().iter()) {
        if dim_sizes[&c] != d {
            return Ok(None);
        }
    }
    for (&c, &d) in b_sub.iter().zip(b.dims().iter()) {
        if dim_sizes[&c] != d {
            return Ok(None);
        }
    }

    // Permute A into [batch..., a_free..., contract...]
    let a_order: Vec<char> = batch
        .iter()
        .chain(a_free.iter())
        .chain(contract.iter())
        .copied()
        .collect();
    let a_perm: Vec<usize> = a_order
        .iter()
        .map(|c| a_sub.iter().position(|x| x == c).unwrap())
        .collect();
    let a_p = a.permute(&a_perm)?.contiguous()?;

    // Permute B into [batch..., contract..., b_free...]
    let b_order: Vec<char> = batch
        .iter()
        .chain(contract.iter())
        .chain(b_free.iter())
        .copied()
        .collect();
    let b_perm: Vec<usize> = b_order
        .iter()
        .map(|c| b_sub.iter().position(|x| x == c).unwrap())
        .collect();
    let b_p = b.permute(&b_perm)?.contiguous()?;

    let b_size: usize = batch.iter().map(|c| dim_sizes[c]).product();
    let m: usize = a_free.iter().map(|c| dim_sizes[c]).product();
    let k: usize = contract.iter().map(|c| dim_sizes[c]).product();
    let n: usize = b_free.iter().map(|c| dim_sizes[c]).product();

    let a_mat = a_p.reshape(&[b_size as isize, m as isize, k as isize])?;
    let b_mat = b_p.reshape(&[b_size as isize, k as isize, n as isize])?;
    let c_mat = a_mat.matmul(&b_mat)?;

    // Reshape back to [batch..., a_free..., b_free...] and permute to `out_sub`
    let natural_out: Vec<char> = batch
        .iter()
        .chain(a_free.iter())
        .chain(b_free.iter())
        .copied()
        .collect();
    let nat_dims: Vec<isize> = natural_out.iter().map(|c| dim_sizes[c] as isize).collect();
    let c_reshaped = c_mat.reshape(&nat_dims)?;

    if natural_out == out_sub {
        return Ok(Some(c_reshaped));
    }
    let out_perm: Vec<usize> = out_sub
        .iter()
        .map(|c| natural_out.iter().position(|x| x == c).unwrap())
        .collect();
    Ok(Some(c_reshaped.permute(&out_perm)?.contiguous()?))
}

/// General N-operand Einstein summation fallback (supports trace, diagonal, repeated indices,
/// arbitrary multi-tensor contractions, and broadcasting).
fn general_einsum(
    operands: &[&Tensor],
    spec: &EinsumSpec,
    dim_sizes: &HashMap<char, usize>,
) -> Result<Tensor> {
    let out_dims: Vec<usize> = spec.output_sub.iter().map(|c| dim_sizes[c]).collect();
    let out_shape = Shape::new(out_dims.clone());

    // Collect all contracted labels (labels in inputs not present in output)
    let mut contracted: Vec<char> = Vec::new();
    for sub in &spec.input_subs {
        for &c in sub {
            if !spec.output_sub.contains(&c) && !contracted.contains(&c) {
                contracted.push(c);
            }
        }
    }

    let mut all_labels: Vec<char> = spec.output_sub.clone();
    all_labels.extend_from_slice(&contracted);
    let label_to_pos: HashMap<char, usize> = all_labels
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i))
        .collect();

    let contigs: Result<Vec<Vec<f32>>> = operands.iter().map(|t| t.to_vec()).collect();
    let contigs = contigs?;
    let op_strides: Vec<Vec<usize>> = operands
        .iter()
        .map(|t| t.shape().contiguous_strides())
        .collect();
    let op_dims: Vec<&[usize]> = operands.iter().map(|t| t.dims()).collect();
    let op_label_pos: Vec<Vec<usize>> = spec
        .input_subs
        .iter()
        .map(|sub| sub.iter().map(|c| label_to_pos[c]).collect())
        .collect();

    let out_n = out_shape.numel();
    let contract_dims: Vec<usize> = contracted.iter().map(|c| dim_sizes[c]).collect();
    let contract_n: usize = contract_dims.iter().product();

    let mut out = vec![0.0f32; out_n];
    let mut coords = vec![0usize; all_labels.len()];
    let out_rank = spec.output_sub.len();

    for (out_flat, item) in out.iter_mut().enumerate() {
        // Unravel out_flat into coords[0..out_rank]
        let mut rem = out_flat;
        for d in (0..out_rank).rev() {
            coords[d] = rem % out_dims[d];
            rem /= out_dims[d];
        }

        let mut acc = 0.0f32;
        for c_flat in 0..contract_n {
            let mut crem = c_flat;
            for d in (0..contracted.len()).rev() {
                coords[out_rank + d] = crem % contract_dims[d];
                crem /= contract_dims[d];
            }

            let mut prod = 1.0f32;
            for op_idx in 0..operands.len() {
                let mut flat_idx = 0usize;
                for (ax, &lpos) in op_label_pos[op_idx].iter().enumerate() {
                    let coord = if op_dims[op_idx][ax] == 1 {
                        0
                    } else {
                        coords[lpos]
                    };
                    flat_idx += coord * op_strides[op_idx][ax];
                }
                prod *= contigs[op_idx][flat_idx];
            }
            acc += prod;
        }
        *item = acc;
    }

    Tensor::from_vec(out, out_shape)
}

impl Tensor {
    /// General Einstein summation (`tf.einsum`).
    ///
    /// Supports explicit (`"bhqd,bhkd->bhqk"`, `"ij,jk->ik"`, `"ii->"`) and implicit (`"ij,jk"`)
    /// equations as well as ellipsis broadcasting (`"...ij,...jk->...ik"`).
    pub fn einsum(equation: &str, operands: &[&Tensor]) -> Result<Tensor> {
        if operands.is_empty() {
            return Err(TfError::InvalidArgument(
                "einsum requires at least one operand".into(),
            ));
        }
        let target_dtype = operands[0].dtype();
        let spec = parse_einsum(equation, operands)?;

        // Infer dimension sizes for every label (allowing size-1 broadcasting)
        let mut dim_sizes: HashMap<char, usize> = HashMap::new();
        for (sub, op) in spec.input_subs.iter().zip(operands.iter()) {
            for (&c, &d) in sub.iter().zip(op.dims().iter()) {
                match dim_sizes.get(&c).copied() {
                    None => {
                        dim_sizes.insert(c, d);
                    }
                    Some(prev) if prev == d => {}
                    Some(1) => {
                        dim_sizes.insert(c, d);
                    }
                    Some(_) if d == 1 => {}
                    Some(prev) => {
                        return Err(TfError::InvalidArgument(format!(
                            "einsum dimension mismatch for label '{c}': {prev} vs {d}"
                        )));
                    }
                }
            }
        }

        // Convert operands to F32 for computation if needed, then cast result back
        let f32_ops: Vec<Tensor> = operands
            .iter()
            .map(|t| {
                if t.dtype() == crate::DType::F32 {
                    (*t).clone()
                } else {
                    t.cast(crate::DType::F32)
                }
            })
            .collect();
        let f32_refs: Vec<&Tensor> = f32_ops.iter().collect();

        // Fast path for 2-operand contractions (matmul / batched matmul / attention)
        let result = if f32_refs.len() == 2 {
            if let Some(fast) = try_fast_binary_matmul(
                f32_refs[0],
                &spec.input_subs[0],
                f32_refs[1],
                &spec.input_subs[1],
                &spec.output_sub,
                &dim_sizes,
            )? {
                fast
            } else {
                general_einsum(&f32_refs, &spec, &dim_sizes)?
            }
        } else {
            general_einsum(&f32_refs, &spec, &dim_sizes)?
        };

        if target_dtype == crate::DType::F32 {
            Ok(result)
        } else {
            Ok(result.cast(target_dtype))
        }
    }
}
