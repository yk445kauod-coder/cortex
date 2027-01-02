//! Dense n-dimensional tensors with broadcasting, matrix multiplication and a
//! small reverse-mode autograd graph.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

thread_local! {
    static NO_GRAD: Cell<bool> = const { Cell::new(false) };
}

pub fn no_grad_active() -> bool {
    NO_GRAD.with(Cell::get)
}

pub fn set_no_grad(value: bool) -> bool {
    NO_GRAD.with(|flag| flag.replace(value))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    BF16,
    F32,
    F64,
    I64,
}

impl DType {
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Some(Self::BF16),
            "f32" | "float32" => Some(Self::F32),
            "f64" | "float64" | "float" => Some(Self::F64),
            "i64" | "int64" | "int" => Some(Self::I64),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::BF16 => "bf16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I64 => "i64",
        }
    }
}

#[derive(Clone, Debug)]
enum NodeOp {
    Leaf,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    MatMul,
    Relu,
    Sigmoid,
    Tanh,
    Gelu,
    Silu,
    MaxPool2d {
        indices: Vec<usize>,
    },
    AvgPool2d {
        kernel: usize,
        stride: usize,
        padding: usize,
    },
    Sum(Option<usize>),
    Max(Option<usize>),
    Reshape,
    Transpose,
    Permute(Vec<usize>),
    Slice {
        axis: usize,
        start: usize,
    },
    Astype,
    Gather(Vec<usize>),
    Softmax(usize),
    Conv2d {
        stride: usize,
        padding: usize,
    },
}

#[derive(Clone, Debug)]
struct Node {
    op: NodeOp,
    parents: Vec<Tensor>,
}

#[derive(Clone)]
pub struct Tensor {
    data: Vec<f64>,
    shape: Vec<usize>,
    dtype: DType,
    node: Option<Rc<Node>>,
}

const MAX_DIMS: usize = 8;
const MAX_ELEMENTS: usize = 64 * 1024 * 1024;
const MAX_POOL_PARAM: usize = 4096;

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.data == other.data && self.shape == other.shape && self.dtype == other.dtype
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Tensor")
            .field("data", &self.data)
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .finish()
    }
}

impl Tensor {
    pub fn new(data: Vec<f64>, shape: Vec<usize>, dtype: DType) -> Result<Self, String> {
        if shape.len() > MAX_DIMS {
            return Err(format!("tensor rank {} exceeds {MAX_DIMS}", shape.len()));
        }
        let count = shape.iter().try_fold(1usize, |total, dim| {
            total
                .checked_mul(*dim)
                .filter(|value| *value <= MAX_ELEMENTS)
        });
        let Some(count) = count else {
            return Err(format!("tensor exceeds the {MAX_ELEMENTS} element limit"));
        };
        if count != data.len() {
            return Err(format!(
                "tensor shape {:?} needs {count} values, got {}",
                shape,
                data.len()
            ));
        }
        Ok(Self {
            data,
            shape,
            dtype,
            node: None,
        })
    }

    pub fn scalar(value: f64) -> Self {
        Self {
            data: vec![value],
            shape: Vec::new(),
            dtype: DType::F64,
            node: None,
        }
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn is_scalar(&self) -> bool {
        self.shape.is_empty()
    }

    pub fn requires_grad(&self) -> bool {
        self.node.is_some()
    }

    /// Approximate heap usage, including the attached graph.
    pub fn heap_bytes(&self) -> usize {
        let mut seen = HashSet::new();
        self.heap_bytes_seen(&mut seen)
    }

    fn heap_bytes_seen(&self, seen: &mut HashSet<*const Node>) -> usize {
        let mut total = self.data.len() * std::mem::size_of::<f64>();
        if let Some(node) = &self.node {
            if !seen.insert(Rc::as_ptr(node)) {
                return total;
            }
            for parent in &node.parents {
                total += parent.heap_bytes_seen(seen);
            }
        }
        total
    }

    /// Marks this tensor as a differentiable leaf.
    pub fn as_leaf(mut self) -> Self {
        if self.node.is_none() {
            self.node = Some(Rc::new(Node {
                op: NodeOp::Leaf,
                parents: Vec::new(),
            }));
        }
        self
    }

    /// Drops the autograd graph while keeping the values.
    pub fn detach(&self) -> Self {
        Self {
            data: self.data.clone(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            node: None,
        }
    }

    fn record(self, op: NodeOp, parents: Vec<Tensor>) -> Self {
        if !no_grad_active() && parents.iter().any(|parent| parent.node.is_some()) {
            Self {
                node: Some(Rc::new(Node { op, parents })),
                ..self
            }
        } else {
            self
        }
    }

    pub fn with_dtype(mut self, dtype: DType) -> Self {
        if dtype == self.dtype {
            return self;
        }
        let parent = self.detach();
        self.data = self
            .data
            .into_iter()
            .map(|value| cast(value, dtype))
            .collect();
        self.dtype = dtype;
        self.record(NodeOp::Astype, vec![parent])
    }

    pub fn reshape(&self, dims: &[isize]) -> Result<Self, String> {
        let result = self.reshape_raw(dims)?;
        Ok(result.record(NodeOp::Reshape, vec![self.clone()]))
    }

    fn reshape_raw(&self, dims: &[isize]) -> Result<Self, String> {
        if dims.len() > MAX_DIMS {
            return Err(format!("tensor rank {} exceeds {MAX_DIMS}", dims.len()));
        }
        let mut known = 1usize;
        let mut missing = None;
        let mut shape = Vec::with_capacity(dims.len());
        for (index, dim) in dims.iter().enumerate() {
            if *dim == -1 {
                if missing.replace(index).is_some() {
                    return Err("tensor_reshape accepts one -1 dimension".to_string());
                }
                shape.push(1);
            } else if *dim < 0 {
                return Err("tensor dimensions must be non-negative or -1".to_string());
            } else {
                let dim = *dim as usize;
                known = known
                    .checked_mul(dim)
                    .ok_or_else(|| "tensor shape overflow".to_string())?;
                shape.push(dim);
            }
        }
        if let Some(index) = missing {
            if known == 0 || !self.numel().is_multiple_of(known) {
                return Err(format!(
                    "cannot reshape {} values into {:?}",
                    self.numel(),
                    dims
                ));
            }
            shape[index] = self.numel() / known;
        }
        if shape.iter().product::<usize>() != self.numel() {
            return Err(format!(
                "cannot reshape {} values into {:?}",
                self.numel(),
                dims
            ));
        }
        Self::new(self.data.clone(), shape, self.dtype)
    }

    pub fn transpose(&self) -> Self {
        let result = self.transpose_raw();
        result.record(NodeOp::Transpose, vec![self.clone()])
    }

    fn transpose_raw(&self) -> Self {
        let mut shape = self.shape.clone();
        shape.reverse();
        let mut data = Vec::with_capacity(self.data.len());
        for linear in 0..self.numel() {
            let mut source = unravel(linear, &shape);
            source.reverse();
            data.push(self.data[ravel(&source, &self.shape)]);
        }
        Self {
            data,
            shape,
            dtype: self.dtype,
            node: None,
        }
    }

    pub fn permute(&self, axes: &[usize]) -> Result<Self, String> {
        let result = self.permute_raw(axes)?;
        Ok(result.record(NodeOp::Permute(axes.to_vec()), vec![self.clone()]))
    }

    fn permute_raw(&self, axes: &[usize]) -> Result<Self, String> {
        if axes.len() != self.ndim() || axes.iter().any(|axis| *axis >= self.ndim()) {
            return Err(format!(
                "tensor_transpose axes must permute {:?}",
                self.shape
            ));
        }
        let mut seen = vec![false; axes.len()];
        for axis in axes {
            if std::mem::replace(&mut seen[*axis], true) {
                return Err("tensor_transpose axes must be unique".to_string());
            }
        }
        let shape: Vec<usize> = axes.iter().map(|axis| self.shape[*axis]).collect();
        let mut data = Vec::with_capacity(self.data.len());
        for linear in 0..self.numel() {
            let out = unravel(linear, &shape);
            let mut source = vec![0usize; self.ndim()];
            for (position, axis) in axes.iter().enumerate() {
                source[*axis] = out[position];
            }
            data.push(self.data[ravel(&source, &self.shape)]);
        }
        Self::new(data, shape, self.dtype)
    }

    pub fn broadcast_binary(&self, other: &Self, op: &str) -> Result<Self, String> {
        let result = self.broadcast_binary_raw(other, op)?;
        let node = match op {
            "add" => NodeOp::Add,
            "sub" => NodeOp::Sub,
            "mul" => NodeOp::Mul,
            "div" => NodeOp::Div,
            "pow" => NodeOp::Pow,
            _ => return Ok(result),
        };
        Ok(result.record(node, vec![self.clone(), other.clone()]))
    }

    fn broadcast_binary_raw(&self, other: &Self, op: &str) -> Result<Self, String> {
        let shape = broadcast_shape(&self.shape, &other.shape)?;
        let left = broadcast_strides(&self.shape, &shape);
        let right = broadcast_strides(&other.shape, &shape);
        let count = shape.iter().product();
        let mut data = Vec::with_capacity(count);
        for linear in 0..count {
            let left_value = self.data[offset(linear, &shape, &left)];
            let right_value = other.data[offset(linear, &shape, &right)];
            let value = match op {
                "add" => left_value + right_value,
                "sub" => left_value - right_value,
                "mul" => left_value * right_value,
                "div" => left_value / right_value,
                "pow" => left_value.powf(right_value),
                "mod" => left_value % right_value,
                _ => return Err(format!("unknown tensor operation '{op}'")),
            };
            data.push(value);
        }
        Self::new(data, shape, promote(self.dtype, other.dtype))
    }

    pub fn matmul(&self, other: &Self) -> Result<Self, String> {
        let result = self.matmul_raw(other)?;
        Ok(result.record(NodeOp::MatMul, vec![self.clone(), other.clone()]))
    }

    /// Matrix product over the last two axes with NumPy broadcasting of the
    /// leading (batch) axes. 1D operands follow the vector rules: a leading
    /// vector loses its row axis, a trailing vector loses its column axis, and
    /// two vectors produce a scalar.
    fn matmul_raw(&self, other: &Self) -> Result<Self, String> {
        if self.ndim() == 0 || other.ndim() == 0 {
            return Err(format!(
                "matmul needs at least 1 dimension, got {:?} @ {:?}",
                self.shape, other.shape
            ));
        }
        let left_vector = self.ndim() == 1;
        let right_vector = other.ndim() == 1;
        let (m, k) = if left_vector {
            (1, self.shape[0])
        } else {
            (self.shape[self.ndim() - 2], self.shape[self.ndim() - 1])
        };
        let (inner, n) = if right_vector {
            (other.shape[0], 1)
        } else {
            (other.shape[other.ndim() - 2], other.shape[other.ndim() - 1])
        };
        if k != inner {
            return Err(format!(
                "matmul shape mismatch: {:?} @ {:?}",
                self.shape, other.shape
            ));
        }
        let left_batch = if left_vector {
            &self.shape[..0]
        } else {
            &self.shape[..self.ndim() - 2]
        };
        let right_batch = if right_vector {
            &other.shape[..0]
        } else {
            &other.shape[..other.ndim() - 2]
        };
        let batch = broadcast_batch(left_batch, right_batch).ok_or_else(|| {
            format!(
                "matmul batch shapes are not broadcastable: {:?} @ {:?}",
                self.shape, other.shape
            )
        })?;
        let batch_count = batch.iter().product::<usize>();
        let count = batch_count
            .checked_mul(m)
            .and_then(|value| value.checked_mul(n))
            .filter(|value| *value <= MAX_ELEMENTS)
            .ok_or_else(|| format!("matmul output exceeds the {MAX_ELEMENTS} element limit"))?;
        let mut data = vec![0.0; count];
        for step in 0..batch_count {
            let index = unravel(step, &batch);
            let left_base = broadcast_offset(&index, left_batch) * m * k;
            let right_base = broadcast_offset(&index, right_batch) * k * n;
            for row in 0..m {
                for column in 0..n {
                    let mut total = 0.0;
                    for position in 0..k {
                        total += self.data[left_base + row * k + position]
                            * other.data[right_base + position * n + column];
                    }
                    data[step * m * n + row * n + column] = total;
                }
            }
        }
        let mut shape = batch;
        if !left_vector {
            shape.push(m);
        }
        if !right_vector {
            shape.push(n);
        }
        Self::new(data, shape, promote(self.dtype, other.dtype))
    }

    pub fn relu(&self) -> Self {
        let result = Self {
            data: self.data.iter().map(|value| value.max(0.0)).collect(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            node: None,
        };
        result.record(NodeOp::Relu, vec![self.clone()])
    }

    pub fn sigmoid(&self) -> Self {
        let result = Self {
            data: self.data.iter().map(|value| sigmoid(*value)).collect(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            node: None,
        };
        result.record(NodeOp::Sigmoid, vec![self.clone()])
    }

    pub fn tanh(&self) -> Self {
        let result = Self {
            data: self.data.iter().map(|value| value.tanh()).collect(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            node: None,
        };
        result.record(NodeOp::Tanh, vec![self.clone()])
    }

    pub fn gelu(&self) -> Self {
        let result = Self {
            data: self.data.iter().map(|value| gelu(*value)).collect(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            node: None,
        };
        result.record(NodeOp::Gelu, vec![self.clone()])
    }

    pub fn silu(&self) -> Self {
        let result = Self {
            data: self
                .data
                .iter()
                .map(|value| value * sigmoid(*value))
                .collect(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            node: None,
        };
        result.record(NodeOp::Silu, vec![self.clone()])
    }

    fn pool_geometry(
        &self,
        kernel: usize,
        stride: usize,
        padding: usize,
        name: &str,
    ) -> Result<(usize, usize, usize, usize, usize), String> {
        if self.ndim() != 3 {
            return Err(format!("{name} expects input [H, W, C]"));
        }
        if kernel == 0 || stride == 0 {
            return Err(format!("{name} kernel and stride must be positive"));
        }
        if kernel > MAX_POOL_PARAM || stride > MAX_POOL_PARAM || padding > MAX_POOL_PARAM {
            return Err(format!("{name} kernel, stride and padding are too large"));
        }
        let (height, width, channels) = (self.shape[0], self.shape[1], self.shape[2]);
        let doubled = padding
            .checked_mul(2)
            .ok_or_else(|| format!("{name} padding is too large"))?;
        let padded_height = height
            .checked_add(doubled)
            .ok_or_else(|| format!("{name} input is too large"))?;
        let padded_width = width
            .checked_add(doubled)
            .ok_or_else(|| format!("{name} input is too large"))?;
        if padded_height < kernel || padded_width < kernel {
            return Err(format!(
                "{name} kernel {kernel} is larger than the padded input {padded_height}x{padded_width}"
            ));
        }
        let out_height = (padded_height - kernel) / stride + 1;
        let out_width = (padded_width - kernel) / stride + 1;
        let count = out_height
            .checked_mul(out_width)
            .and_then(|value| value.checked_mul(channels))
            .ok_or_else(|| format!("{name} output is too large"))?;
        if count > MAX_ELEMENTS {
            return Err(format!(
                "{name} output exceeds the {MAX_ELEMENTS} element limit"
            ));
        }
        Ok((height, width, channels, out_height, out_width))
    }

    pub fn max_pool2d(&self, kernel: usize, stride: usize, padding: usize) -> Result<Self, String> {
        let (height, width, channels, out_height, out_width) =
            self.pool_geometry(kernel, stride, padding, "max_pool2d")?;
        let mut data = Vec::with_capacity(out_height * out_width * channels);
        let mut indices = Vec::with_capacity(out_height * out_width * channels);
        for out_y in 0..out_height {
            for out_x in 0..out_width {
                for channel in 0..channels {
                    let mut best = f64::NEG_INFINITY;
                    let mut best_index = usize::MAX;
                    for kernel_y in 0..kernel {
                        let input_y = out_y * stride + kernel_y;
                        if input_y < padding || input_y >= height + padding {
                            continue;
                        }
                        for kernel_x in 0..kernel {
                            let input_x = out_x * stride + kernel_x;
                            if input_x < padding || input_x >= width + padding {
                                continue;
                            }
                            let index = ((input_y - padding) * width + (input_x - padding))
                                * channels
                                + channel;
                            if self.data[index] > best {
                                best = self.data[index];
                                best_index = index;
                            }
                        }
                    }
                    data.push(if best_index == usize::MAX { 0.0 } else { best });
                    indices.push(best_index);
                }
            }
        }
        let result = Self::new(data, vec![out_height, out_width, channels], self.dtype)?;
        Ok(result.record(NodeOp::MaxPool2d { indices }, vec![self.clone()]))
    }

    pub fn avg_pool2d(&self, kernel: usize, stride: usize, padding: usize) -> Result<Self, String> {
        let (height, width, channels, out_height, out_width) =
            self.pool_geometry(kernel, stride, padding, "avg_pool2d")?;
        let divisor = (kernel * kernel) as f64;
        let mut data = Vec::with_capacity(out_height * out_width * channels);
        for out_y in 0..out_height {
            for out_x in 0..out_width {
                for channel in 0..channels {
                    let mut total = 0.0;
                    for kernel_y in 0..kernel {
                        let input_y = out_y * stride + kernel_y;
                        if input_y < padding || input_y >= height + padding {
                            continue;
                        }
                        for kernel_x in 0..kernel {
                            let input_x = out_x * stride + kernel_x;
                            if input_x < padding || input_x >= width + padding {
                                continue;
                            }
                            let index = ((input_y - padding) * width + (input_x - padding))
                                * channels
                                + channel;
                            total += self.data[index];
                        }
                    }
                    data.push(total / divisor);
                }
            }
        }
        let result = Self::new(data, vec![out_height, out_width, channels], self.dtype)?;
        Ok(result.record(
            NodeOp::AvgPool2d {
                kernel,
                stride,
                padding,
            },
            vec![self.clone()],
        ))
    }

    pub fn sum(&self, axis: Option<usize>) -> Result<Self, String> {
        let result = self.sum_raw(axis)?;
        Ok(result.record(NodeOp::Sum(axis), vec![self.clone()]))
    }

    fn sum_raw(&self, axis: Option<usize>) -> Result<Self, String> {
        let Some(axis) = axis else {
            return Self::new(vec![self.data.iter().sum()], Vec::new(), self.dtype);
        };
        if axis >= self.ndim() {
            return Err(format!(
                "sum axis {axis} is out of range for {:?}",
                self.shape
            ));
        }
        let mut shape = self.shape.clone();
        shape.remove(axis);
        let mut data = vec![0.0; shape.iter().product()];
        for (linear, value) in self.data.iter().enumerate() {
            let mut index = unravel(linear, &self.shape);
            index.remove(axis);
            data[ravel(&index, &shape)] += value;
        }
        Self::new(data, shape, self.dtype)
    }

    /// Mean over one axis, or over every element. Built from [`Tensor::sum`] and
    /// a scalar division so the existing sum/div gradients are reused.
    pub fn mean(&self, axis: Option<usize>) -> Result<Self, String> {
        let count = match axis {
            Some(axis) => {
                if axis >= self.ndim() {
                    return Err(format!(
                        "mean axis {axis} is out of range for {:?}",
                        self.shape
                    ));
                }
                self.shape[axis]
            }
            None => self.numel(),
        };
        if count == 0 {
            return Err(match axis {
                Some(axis) => format!("mean over empty axis {axis} of {:?}", self.shape),
                None => "mean of an empty tensor".to_string(),
            });
        }
        let dtype = if self.dtype == DType::I64 {
            DType::F64
        } else {
            self.dtype
        };
        let total = self.sum(axis)?;
        if total.numel() == 0 {
            return Ok(total.map_values(|value| value / count as f64));
        }
        let divisor = Self::new(vec![count as f64], Vec::new(), dtype)?;
        total.broadcast_binary(&divisor, "div")
    }

    /// Maximum over one axis, or over every element.
    ///
    /// Values only. `tensor_grad` splits the incoming gradient evenly between
    /// positions that tie for the maximum, so each reduction group still
    /// receives the full gradient.
    pub fn max(&self, axis: Option<usize>) -> Result<Self, String> {
        let result = self.max_raw(axis)?;
        Ok(result.record(NodeOp::Max(axis), vec![self.clone()]))
    }

    fn max_raw(&self, axis: Option<usize>) -> Result<Self, String> {
        let Some(axis) = axis else {
            if self.numel() == 0 {
                return Err("max of an empty tensor".to_string());
            }
            let mut best = f64::NEG_INFINITY;
            for value in &self.data {
                if *value > best {
                    best = *value;
                }
            }
            return Self::new(vec![best], Vec::new(), self.dtype);
        };
        if axis >= self.ndim() {
            return Err(format!(
                "max axis {axis} is out of range for {:?}",
                self.shape
            ));
        }
        if self.shape[axis] == 0 {
            return Err(format!("max over empty axis {axis} of {:?}", self.shape));
        }
        let mut shape = self.shape.clone();
        shape.remove(axis);
        let mut data = vec![f64::NEG_INFINITY; shape.iter().product()];
        for (linear, value) in self.data.iter().enumerate() {
            let mut index = unravel(linear, &self.shape);
            index.remove(axis);
            let slot = &mut data[ravel(&index, &shape)];
            if *value > *slot {
                *slot = *value;
            }
        }
        Self::new(data, shape, self.dtype)
    }

    /// Index of the maximum over one axis, or over the flattened tensor.
    ///
    /// Returns `DType::I64` indices and never records an autograd node. Ties and
    /// NaN positions resolve to the first occurrence.
    pub fn argmax(&self, axis: Option<usize>) -> Result<Self, String> {
        let Some(axis) = axis else {
            if self.numel() == 0 {
                return Err("argmax of an empty tensor".to_string());
            }
            let mut best = 0;
            for (index, value) in self.data.iter().enumerate() {
                if *value > self.data[best] {
                    best = index;
                }
            }
            return Self::new(vec![best as f64], Vec::new(), DType::I64);
        };
        if axis >= self.ndim() {
            return Err(format!(
                "argmax axis {axis} is out of range for {:?}",
                self.shape
            ));
        }
        if self.shape[axis] == 0 {
            return Err(format!("argmax over empty axis {axis} of {:?}", self.shape));
        }
        let mut shape = self.shape.clone();
        shape.remove(axis);
        let mut data = vec![0.0; shape.iter().product()];
        let mut best = vec![f64::NEG_INFINITY; data.len()];
        for (linear, value) in self.data.iter().enumerate() {
            let mut index = unravel(linear, &self.shape);
            let position = index[axis];
            index.remove(axis);
            let slot = ravel(&index, &shape);
            if *value > best[slot] {
                best[slot] = *value;
                data[slot] = position as f64;
            }
        }
        Self::new(data, shape, DType::I64)
    }

    pub fn slice_axis(&self, axis: usize, start: isize, end: isize) -> Result<Self, String> {
        let (result, start) = self.slice_axis_raw(axis, start, end)?;
        Ok(result.record(NodeOp::Slice { axis, start }, vec![self.clone()]))
    }

    fn slice_axis_raw(
        &self,
        axis: usize,
        start: isize,
        end: isize,
    ) -> Result<(Self, usize), String> {
        if axis >= self.ndim() {
            return Err(format!(
                "slice axis {axis} is out of range for {:?}",
                self.shape
            ));
        }
        let dim = self.shape[axis] as isize;
        let start = if start < 0 { start + dim } else { start };
        let end = if end < 0 { end + dim } else { end };
        let start = start.clamp(0, dim) as usize;
        let end = end.clamp(0, dim) as usize;
        let end = end.max(start);
        let mut shape = self.shape.clone();
        shape[axis] = end - start;
        let count = shape.iter().product();
        let mut data = Vec::with_capacity(count);
        for linear in 0..count {
            let mut index = unravel(linear, &shape);
            index[axis] += start;
            data.push(self.data[ravel(&index, &self.shape)]);
        }
        Ok((Self::new(data, shape, self.dtype)?, start))
    }

    pub fn conv2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        stride: usize,
        padding: usize,
    ) -> Result<Self, String> {
        let result = self.conv2d_raw(weight, bias, stride, padding)?;
        let mut parents = vec![self.clone(), weight.clone()];
        if let Some(bias) = bias {
            parents.push(bias.clone());
        }
        Ok(result.record(NodeOp::Conv2d { stride, padding }, parents))
    }

    fn conv2d_raw(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        stride: usize,
        padding: usize,
    ) -> Result<Self, String> {
        if self.ndim() != 3 || weight.ndim() != 4 {
            return Err("conv2d expects input [H, W, C] and weight [K, K, C, O]".to_string());
        }
        let (height, width, channels) = (self.shape[0], self.shape[1], self.shape[2]);
        let (kernel, _, weight_channels, outputs) = (
            weight.shape[0],
            weight.shape[1],
            weight.shape[2],
            weight.shape[3],
        );
        if weight.shape[0] != weight.shape[1] || weight_channels != channels {
            return Err(format!(
                "conv2d weight {:?} does not match input channels {channels}",
                weight.shape
            ));
        }
        if let Some(bias) = bias
            && bias.shape() != [outputs]
        {
            return Err(format!("conv2d bias must have {outputs} values"));
        }
        if stride == 0 {
            return Err("conv2d stride must be positive".to_string());
        }
        let doubled = padding
            .checked_mul(2)
            .ok_or_else(|| "conv2d padding is too large".to_string())?;
        let padded_height = height
            .checked_add(doubled)
            .ok_or_else(|| "conv2d input is too large".to_string())?;
        let padded_width = width
            .checked_add(doubled)
            .ok_or_else(|| "conv2d input is too large".to_string())?;
        if padded_height < kernel || padded_width < kernel {
            return Err(format!(
                "conv2d kernel {kernel} is larger than the padded input {padded_height}x{padded_width}"
            ));
        }
        let out_height = (padded_height - kernel) / stride + 1;
        let out_width = (padded_width - kernel) / stride + 1;
        let out_count = out_height
            .checked_mul(out_width)
            .and_then(|value| value.checked_mul(outputs))
            .ok_or_else(|| "conv2d output is too large".to_string())?;
        if out_count > MAX_ELEMENTS {
            return Err(format!(
                "conv2d output exceeds the {MAX_ELEMENTS} element limit"
            ));
        }
        let mut data = Vec::with_capacity(out_count);
        for out_y in 0..out_height {
            for out_x in 0..out_width {
                for out_channel in 0..outputs {
                    let mut total = bias.map_or(0.0, |bias| bias.data[out_channel]);
                    for kernel_y in 0..kernel {
                        let input_y = out_y * stride + kernel_y;
                        if input_y < padding || input_y >= height + padding {
                            continue;
                        }
                        for kernel_x in 0..kernel {
                            let input_x = out_x * stride + kernel_x;
                            if input_x < padding || input_x >= width + padding {
                                continue;
                            }
                            let input_y = input_y - padding;
                            let input_x = input_x - padding;
                            for channel in 0..channels {
                                let input =
                                    self.data[(input_y * width + input_x) * channels + channel];
                                let weight = weight.data[((kernel_y * kernel + kernel_x)
                                    * channels
                                    + channel)
                                    * outputs
                                    + out_channel];
                                total += input * weight;
                            }
                        }
                    }
                    data.push(total);
                }
            }
        }
        let dtype = bias.map_or_else(
            || promote(self.dtype, weight.dtype),
            |bias| promote(promote(self.dtype, weight.dtype), bias.dtype),
        );
        Self::new(data, vec![out_height, out_width, outputs], dtype)
    }

    pub fn gather_rows(&self, indices: &[usize]) -> Result<Self, String> {
        if self.ndim() == 0 {
            return Err("tensor_gather expects at least one dimension".to_string());
        }
        let rows = self.shape[0];
        let row_size = self.numel() / rows.max(1);
        for index in indices {
            if *index >= rows {
                return Err(format!(
                    "tensor_gather index {index} is out of range for {rows} rows"
                ));
            }
        }
        let mut data = Vec::with_capacity(indices.len() * row_size);
        for index in indices {
            let start = index * row_size;
            data.extend_from_slice(&self.data[start..start + row_size]);
        }
        let mut shape = vec![indices.len()];
        shape.extend_from_slice(&self.shape[1..]);
        let result = Self::new(data, shape, self.dtype)?;
        Ok(result.record(NodeOp::Gather(indices.to_vec()), vec![self.clone()]))
    }

    pub fn softmax(&self, axis: usize) -> Result<Self, String> {
        let result = self.softmax_raw(axis)?;
        Ok(result.record(NodeOp::Softmax(axis), vec![self.clone()]))
    }

    fn softmax_raw(&self, axis: usize) -> Result<Self, String> {
        if axis >= self.ndim() {
            return Err(format!(
                "softmax axis {axis} is out of range for {:?}",
                self.shape
            ));
        }
        let dim = self.shape[axis];
        let inner: usize = self.shape[axis + 1..].iter().product();
        let outer: usize = self.shape[..axis].iter().product();
        let mut data = self.data.clone();
        for block in 0..outer {
            for offset in 0..inner {
                let start = block * dim * inner + offset;
                let mut max = f64::NEG_INFINITY;
                for step in 0..dim {
                    max = max.max(data[start + step * inner]);
                }
                let mut total = 0.0;
                for step in 0..dim {
                    let value = (data[start + step * inner] - max).exp();
                    data[start + step * inner] = value;
                    total += value;
                }
                for step in 0..dim {
                    data[start + step * inner] /= total;
                }
            }
        }
        Self::new(data, self.shape.clone(), self.dtype)
    }

    pub fn get(&self, indices: &[isize]) -> Result<Tensor, String> {
        if indices.len() > self.ndim() {
            return Err(format!(
                "tensor index has {} axes but the tensor has {}",
                indices.len(),
                self.ndim()
            ));
        }
        let mut index = Vec::with_capacity(indices.len());
        for (axis, value) in indices.iter().enumerate() {
            let dim = self.shape[axis] as isize;
            let value = if *value < 0 { *value + dim } else { *value };
            if value < 0 || value >= dim {
                return Err(format!(
                    "tensor index {value} is out of range for axis {axis} (size {dim})"
                ));
            }
            index.push(value as usize);
        }
        let shape = self.shape[index.len()..].to_vec();
        let count = shape.iter().product::<usize>().max(1);
        let start = ravel(&index, &self.shape);
        let mut data = Vec::with_capacity(count);
        for offset in 0..count {
            data.push(self.data[start + offset]);
        }
        Self::new(data, shape, self.dtype)
    }

    pub fn scalar_value(&self) -> Option<f64> {
        if self.shape.is_empty() {
            self.data.first().copied()
        } else {
            None
        }
    }

    /// Reverse-mode gradient of `self` with respect to `target`.
    pub fn grad(&self, target: &Tensor) -> Option<Tensor> {
        let root = self.node.as_ref()?;
        let target_node = target.node.as_ref()?;
        let target_ptr = Rc::as_ptr(target_node);
        let mut order = Vec::new();
        let mut seen = HashSet::new();
        collect_nodes(root, &mut seen, &mut order);

        let mut grads: HashMap<*const Node, Tensor> = HashMap::new();
        grads.insert(Rc::as_ptr(root), Tensor::ones_like(self));
        for node in order.iter().rev() {
            let pointer = Rc::as_ptr(node);
            let Some(grad) = grads.get(&pointer).cloned() else {
                continue;
            };
            let parent_grads = node.backward(&grad);
            for (parent, parent_grad) in node.parents.iter().zip(parent_grads) {
                let Some(parent_node) = &parent.node else {
                    continue;
                };
                let entry = grads
                    .entry(Rc::as_ptr(parent_node))
                    .or_insert_with(|| Tensor::zeros_like(parent));
                if let Ok(sum) = entry.broadcast_binary_raw(&parent_grad, "add") {
                    *entry = sum;
                }
            }
        }
        grads.remove(&target_ptr)
    }

    fn zeros_like(&self) -> Self {
        Self {
            data: vec![0.0; self.numel()],
            shape: self.shape.clone(),
            dtype: self.dtype,
            node: None,
        }
    }

    fn ones_like(&self) -> Self {
        Self {
            data: vec![1.0; self.numel()],
            shape: self.shape.clone(),
            dtype: self.dtype,
            node: None,
        }
    }

    fn map_values(&self, map: impl Fn(f64) -> f64) -> Self {
        Self {
            data: self.data.iter().map(|value| map(*value)).collect(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            node: None,
        }
    }
}

fn collect_nodes(node: &Rc<Node>, seen: &mut HashSet<*const Node>, order: &mut Vec<Rc<Node>>) {
    let mut stack = vec![(node.clone(), false)];
    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            order.push(node);
            continue;
        }
        if !seen.insert(Rc::as_ptr(&node)) {
            continue;
        }
        stack.push((node.clone(), true));
        for parent in node.parents.iter().rev() {
            if let Some(parent) = &parent.node {
                stack.push((parent.clone(), false));
            }
        }
    }
}

impl Node {
    fn backward(&self, grad: &Tensor) -> Vec<Tensor> {
        match &self.op {
            NodeOp::Leaf => Vec::new(),
            NodeOp::Add | NodeOp::Sub => {
                let left = reduce_to_shape(grad, self.parents[0].shape());
                let mut right = reduce_to_shape(grad, self.parents[1].shape());
                if matches!(self.op, NodeOp::Sub) {
                    right = right.map_values(|value| -value);
                }
                vec![left, right]
            }
            NodeOp::Mul => {
                let left = grad
                    .broadcast_binary_raw(&self.parents[1], "mul")
                    .map(|value| reduce_to_shape(&value, self.parents[0].shape()));
                let right = grad
                    .broadcast_binary_raw(&self.parents[0], "mul")
                    .map(|value| reduce_to_shape(&value, self.parents[1].shape()));
                vec![
                    left.unwrap_or_else(|_| grad.clone()),
                    right.unwrap_or_else(|_| grad.clone()),
                ]
            }
            NodeOp::Div => {
                let left = grad
                    .broadcast_binary_raw(&self.parents[1], "div")
                    .map(|value| reduce_to_shape(&value, self.parents[0].shape()));
                let right = grad
                    .broadcast_binary_raw(&self.parents[0], "mul")
                    .and_then(|value| value.broadcast_binary_raw(&self.parents[1], "mul"))
                    .and_then(|value| value.broadcast_binary_raw(&self.parents[1], "div"))
                    .map(|value| {
                        reduce_to_shape(&value.map_values(|value| -value), self.parents[1].shape())
                    });
                vec![
                    left.unwrap_or_else(|_| grad.clone()),
                    right.unwrap_or_else(|_| grad.clone()),
                ]
            }
            NodeOp::Pow => {
                let base = &self.parents[0];
                let exponent = &self.parents[1];
                let exponent_minus_one = exponent.map_values(|value| value - 1.0);
                let left = grad
                    .broadcast_binary_raw(exponent, "mul")
                    .and_then(|value| {
                        value.broadcast_binary_raw(
                            &base.broadcast_binary_raw(&exponent_minus_one, "pow")?,
                            "mul",
                        )
                    })
                    .map(|value| reduce_to_shape(&value, base.shape()));
                let ln_base = base.map_values(|value| if value > 0.0 { value.ln() } else { 0.0 });
                let right = grad
                    .broadcast_binary_raw(
                        &base
                            .broadcast_binary_raw(exponent, "pow")
                            .unwrap_or_else(|_| base.clone()),
                        "mul",
                    )
                    .and_then(|value| value.broadcast_binary_raw(&ln_base, "mul"))
                    .map(|value| reduce_to_shape(&value, exponent.shape()));
                vec![
                    left.unwrap_or_else(|_| grad.clone()),
                    right.unwrap_or_else(|_| grad.clone()),
                ]
            }
            NodeOp::MatMul => {
                let (left, right) = matmul_backward(grad, &self.parents[0], &self.parents[1]);
                vec![left, right]
            }
            NodeOp::Relu => {
                let mask = self.parents[0].map_values(|value| if value > 0.0 { 1.0 } else { 0.0 });
                vec![
                    grad.broadcast_binary_raw(&mask, "mul")
                        .unwrap_or_else(|_| grad.clone()),
                ]
            }
            NodeOp::Sigmoid => vec![elementwise_grad(grad, &self.parents[0], sigmoid_derivative)],
            NodeOp::Tanh => vec![elementwise_grad(grad, &self.parents[0], tanh_derivative)],
            NodeOp::Gelu => vec![elementwise_grad(grad, &self.parents[0], gelu_derivative)],
            NodeOp::Silu => vec![elementwise_grad(grad, &self.parents[0], silu_derivative)],
            NodeOp::MaxPool2d { indices, .. } => {
                let parent = &self.parents[0];
                let mut data = vec![0.0; parent.numel()];
                for (output, index) in indices.iter().enumerate() {
                    if *index != usize::MAX {
                        data[*index] += grad.data()[output];
                    }
                }
                vec![
                    Tensor::new(data, parent.shape().to_vec(), parent.dtype())
                        .unwrap_or_else(|_| grad.clone()),
                ]
            }
            NodeOp::AvgPool2d {
                kernel,
                stride,
                padding,
            } => {
                let parent = &self.parents[0];
                let (height, width, channels) =
                    (parent.shape()[0], parent.shape()[1], parent.shape()[2]);
                let (out_height, out_width) = (grad.shape()[0], grad.shape()[1]);
                let divisor = (*kernel * *kernel) as f64;
                let mut data = vec![0.0; parent.numel()];
                for out_y in 0..out_height {
                    for out_x in 0..out_width {
                        for channel in 0..channels {
                            let value = grad.data()
                                [(out_y * out_width + out_x) * channels + channel]
                                / divisor;
                            for kernel_y in 0..*kernel {
                                let input_y = out_y * *stride + kernel_y;
                                if input_y < *padding || input_y >= height + *padding {
                                    continue;
                                }
                                for kernel_x in 0..*kernel {
                                    let input_x = out_x * *stride + kernel_x;
                                    if input_x < *padding || input_x >= width + *padding {
                                        continue;
                                    }
                                    let index = ((input_y - *padding) * width
                                        + (input_x - *padding))
                                        * channels
                                        + channel;
                                    data[index] += value;
                                }
                            }
                        }
                    }
                }
                vec![
                    Tensor::new(data, parent.shape().to_vec(), parent.dtype())
                        .unwrap_or_else(|_| grad.clone()),
                ]
            }
            NodeOp::Sum(axis) => vec![expand_sum(grad, self.parents[0].shape(), *axis)],
            NodeOp::Max(axis) => {
                let parent = &self.parents[0];
                let maxima = parent.max_raw(*axis).unwrap_or_else(|_| parent.clone());
                let mut ties = vec![0usize; maxima.numel()];
                let mut slots = Vec::with_capacity(parent.numel());
                for linear in 0..parent.numel() {
                    let mut index = unravel(linear, parent.shape());
                    if let Some(axis) = axis {
                        index.remove(*axis);
                    }
                    let slot = ravel(&index, maxima.shape());
                    slots.push(slot);
                    if parent.data()[linear] == maxima.data()[slot] {
                        ties[slot] += 1;
                    }
                }
                let mut data = vec![0.0; parent.numel()];
                for (linear, slot) in slots.iter().enumerate() {
                    if parent.data()[linear] == maxima.data()[*slot] {
                        data[linear] = grad.data()[*slot] / ties[*slot] as f64;
                    }
                }
                vec![
                    Tensor::new(data, parent.shape().to_vec(), parent.dtype())
                        .unwrap_or_else(|_| grad.clone()),
                ]
            }
            NodeOp::Reshape => vec![
                grad.reshape_raw(
                    &self.parents[0]
                        .shape()
                        .iter()
                        .map(|dim| *dim as isize)
                        .collect::<Vec<_>>(),
                )
                .unwrap_or_else(|_| grad.clone()),
            ],
            NodeOp::Transpose => vec![grad.transpose_raw()],
            NodeOp::Permute(axes) => {
                let mut inverse = vec![0; axes.len()];
                for (position, axis) in axes.iter().enumerate() {
                    inverse[*axis] = position;
                }
                vec![grad.permute_raw(&inverse).unwrap_or_else(|_| grad.clone())]
            }
            NodeOp::Slice { axis, start } => {
                let parent = &self.parents[0];
                let mut data = vec![0.0; parent.numel()];
                for (linear, value) in grad.data.iter().enumerate() {
                    let mut index = unravel(linear, grad.shape());
                    index[*axis] += start;
                    data[ravel(&index, parent.shape())] += value;
                }
                vec![
                    Tensor::new(data, parent.shape().to_vec(), parent.dtype())
                        .unwrap_or_else(|_| grad.clone()),
                ]
            }
            NodeOp::Astype => vec![grad.clone()],
            NodeOp::Gather(indices) => {
                let table = &self.parents[0];
                let row_size = table.numel() / table.shape()[0].max(1);
                let mut data = vec![0.0; table.numel()];
                for (position, index) in indices.iter().enumerate() {
                    for offset in 0..row_size {
                        data[index * row_size + offset] +=
                            grad.data()[position * row_size + offset];
                    }
                }
                vec![
                    Tensor::new(data, table.shape().to_vec(), table.dtype())
                        .unwrap_or_else(|_| grad.clone()),
                ]
            }
            NodeOp::Conv2d { stride, padding } => {
                let input = &self.parents[0];
                let weight = &self.parents[1];
                let (height, width, channels) =
                    (input.shape()[0], input.shape()[1], input.shape()[2]);
                let (kernel, _, _, outputs) = (
                    weight.shape()[0],
                    weight.shape()[1],
                    weight.shape()[2],
                    weight.shape()[3],
                );
                let (out_height, out_width) = (grad.shape()[0], grad.shape()[1]);
                let mut input_grad = vec![0.0; input.numel()];
                let mut weight_grad = vec![0.0; weight.numel()];
                let mut bias_grad = vec![0.0; outputs];
                for out_y in 0..out_height {
                    for out_x in 0..out_width {
                        for out_channel in 0..outputs {
                            let value =
                                grad.data[(out_y * out_width + out_x) * outputs + out_channel];
                            bias_grad[out_channel] += value;
                            for kernel_y in 0..kernel {
                                let input_y = out_y * stride + kernel_y;
                                if input_y < *padding || input_y >= height + *padding {
                                    continue;
                                }
                                for kernel_x in 0..kernel {
                                    let input_x = out_x * stride + kernel_x;
                                    if input_x < *padding || input_x >= width + *padding {
                                        continue;
                                    }
                                    let input_y = input_y - *padding;
                                    let input_x = input_x - *padding;
                                    for channel in 0..channels {
                                        let weight_index =
                                            ((kernel_y * kernel + kernel_x) * channels + channel)
                                                * outputs
                                                + out_channel;
                                        let input_index =
                                            (input_y * width + input_x) * channels + channel;
                                        input_grad[input_index] +=
                                            value * weight.data[weight_index];
                                        weight_grad[weight_index] +=
                                            value * input.data[input_index];
                                    }
                                }
                            }
                        }
                    }
                }
                let mut grads = vec![
                    Tensor::new(input_grad, input.shape().to_vec(), input.dtype())
                        .unwrap_or_else(|_| grad.clone()),
                    Tensor::new(weight_grad, weight.shape().to_vec(), weight.dtype())
                        .unwrap_or_else(|_| grad.clone()),
                ];
                if self.parents.len() > 2 {
                    let bias = &self.parents[2];
                    grads.push(
                        Tensor::new(bias_grad, bias.shape().to_vec(), bias.dtype())
                            .unwrap_or_else(|_| grad.clone()),
                    );
                }
                grads
            }
            NodeOp::Softmax(axis) => {
                let values = self.parents[0]
                    .softmax_raw(*axis)
                    .unwrap_or_else(|_| self.parents[0].clone());
                let weighted = grad
                    .broadcast_binary_raw(&values, "mul")
                    .unwrap_or_else(|_| grad.clone());
                let sums = weighted
                    .sum_raw(Some(*axis))
                    .unwrap_or_else(|_| grad.clone());
                let expanded = expand_sum(&sums, self.parents[0].shape(), Some(*axis));
                let shifted = grad
                    .broadcast_binary_raw(&expanded, "sub")
                    .unwrap_or_else(|_| grad.clone());
                vec![
                    values
                        .broadcast_binary_raw(&shifted, "mul")
                        .unwrap_or_else(|_| grad.clone()),
                ]
            }
        }
    }
}

fn matmul_backward(grad: &Tensor, left: &Tensor, right: &Tensor) -> (Tensor, Tensor) {
    let left_matrix = promote_vector(left, true);
    let right_matrix = promote_vector(right, false);
    let left_rank = left_matrix.ndim();
    let right_rank = right_matrix.ndim();
    let (m, n) = (
        left_matrix.shape()[left_rank - 2],
        right_matrix.shape()[right_rank - 1],
    );
    let batch = broadcast_batch(
        &left_matrix.shape()[..left_rank - 2],
        &right_matrix.shape()[..right_rank - 2],
    )
    .unwrap_or_default();
    let mut grad_shape = batch;
    grad_shape.push(m);
    grad_shape.push(n);
    let grad = reshape_to(grad, &grad_shape);
    let left_grad = grad
        .matmul_raw(&swap_last_two(&right_matrix))
        .map(|value| reduce_to_shape(&value, left_matrix.shape()))
        .map(|value| reshape_to(&value, left.shape()))
        .unwrap_or_else(|_| grad.clone());
    let right_grad = swap_last_two(&left_matrix)
        .matmul_raw(&grad)
        .map(|value| reduce_to_shape(&value, right_matrix.shape()))
        .map(|value| reshape_to(&value, right.shape()))
        .unwrap_or_else(|_| grad.clone());
    (left_grad, right_grad)
}

/// Views a 1D operand as the `[1, K]` or `[K, 1]` matrix it is promoted to.
fn promote_vector(tensor: &Tensor, leading: bool) -> Tensor {
    if tensor.ndim() != 1 {
        return tensor.clone();
    }
    let k = tensor.shape()[0];
    let shape = if leading { vec![1, k] } else { vec![k, 1] };
    reshape_to(tensor, &shape)
}

fn reshape_to(tensor: &Tensor, shape: &[usize]) -> Tensor {
    if tensor.shape() == shape {
        return tensor.clone();
    }
    let dims: Vec<isize> = shape.iter().map(|dim| *dim as isize).collect();
    tensor.reshape_raw(&dims).unwrap_or_else(|_| tensor.clone())
}

/// Swaps the last two axes, keeping any leading batch axes in place.
fn swap_last_two(tensor: &Tensor) -> Tensor {
    let rank = tensor.ndim();
    if rank < 2 {
        return tensor.clone();
    }
    let mut shape = tensor.shape().to_vec();
    shape.swap(rank - 2, rank - 1);
    let mut data = Vec::with_capacity(tensor.numel());
    for linear in 0..tensor.numel() {
        let mut index = unravel(linear, &shape);
        index.swap(rank - 2, rank - 1);
        data.push(tensor.data()[ravel(&index, tensor.shape())]);
    }
    Tensor::new(data, shape, tensor.dtype()).unwrap_or_else(|_| tensor.clone())
}

fn reduce_to_shape(grad: &Tensor, shape: &[usize]) -> Tensor {
    if grad.shape() == shape {
        return grad.clone();
    }
    let mut data = vec![0.0; shape.iter().product::<usize>().max(1)];
    let rank = grad.ndim();
    for (linear, value) in grad.data().iter().enumerate() {
        let index = unravel(linear, grad.shape());
        let mut target = vec![0usize; shape.len()];
        for position in 0..shape.len() {
            let source = rank - shape.len() + position;
            target[position] = if shape[position] == 1 {
                0
            } else {
                index[source]
            };
        }
        data[ravel(&target, shape)] += value;
    }
    Tensor::new(data, shape.to_vec(), grad.dtype()).unwrap_or_else(|_| grad.clone())
}

fn expand_sum(grad: &Tensor, shape: &[usize], axis: Option<usize>) -> Tensor {
    let count = shape.iter().product::<usize>().max(1);
    let Some(axis) = axis else {
        let value = grad.scalar_value().unwrap_or(0.0);
        return Tensor::new(vec![value; count], shape.to_vec(), grad.dtype())
            .unwrap_or_else(|_| grad.clone());
    };
    let mut data = Vec::with_capacity(count);
    for linear in 0..count {
        let mut index = unravel(linear, shape);
        index.remove(axis);
        data.push(grad.data()[ravel(&index, grad.shape())]);
    }
    Tensor::new(data, shape.to_vec(), grad.dtype()).unwrap_or_else(|_| grad.clone())
}

fn round_bf16(value: f64) -> f64 {
    if !value.is_finite() {
        return value;
    }
    let bits = (value as f32).to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    f64::from(f32::from_bits(rounded))
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

fn sigmoid_derivative(value: f64) -> f64 {
    let output = sigmoid(value);
    output * (1.0 - output)
}

fn tanh_derivative(value: f64) -> f64 {
    let output = value.tanh();
    1.0 - output * output
}

fn gelu(value: f64) -> f64 {
    let inner = (2.0 / std::f64::consts::PI).sqrt() * (value + 0.044715 * value.powi(3));
    0.5 * value * (1.0 + inner.tanh())
}

fn gelu_derivative(value: f64) -> f64 {
    let scale = (2.0 / std::f64::consts::PI).sqrt();
    let inner = scale * (value + 0.044715 * value.powi(3));
    let tanh = inner.tanh();
    0.5 * (1.0 + tanh)
        + 0.5 * value * (1.0 - tanh * tanh) * scale * (1.0 + 0.134145 * value * value)
}

fn silu_derivative(value: f64) -> f64 {
    let sigmoid = sigmoid(value);
    sigmoid * (1.0 + value * (1.0 - sigmoid))
}

fn elementwise_grad(grad: &Tensor, parent: &Tensor, derivative: fn(f64) -> f64) -> Tensor {
    let mut data = Vec::with_capacity(parent.numel());
    for value in parent.data() {
        let slope = derivative(*value);
        data.extend(grad.data().iter().map(|value| value * slope));
    }
    Tensor::new(data, parent.shape().to_vec(), parent.dtype()).unwrap_or_else(|_| grad.clone())
}

fn cast(value: f64, dtype: DType) -> f64 {
    match dtype {
        DType::BF16 => round_bf16(value),
        DType::F32 => f64::from(value as f32),
        DType::F64 => value,
        DType::I64 => value.trunc(),
    }
}

fn promote(left: DType, right: DType) -> DType {
    match (left, right) {
        (DType::F64, _) | (_, DType::F64) => DType::F64,
        (DType::F32, _) | (_, DType::F32) => DType::F32,
        (DType::BF16, _) | (_, DType::BF16) => DType::BF16,
        _ => DType::I64,
    }
}

fn broadcast_shape(left: &[usize], right: &[usize]) -> Result<Vec<usize>, String> {
    let rank = left.len().max(right.len());
    let mut shape = vec![1; rank];
    for (position, slot) in shape.iter_mut().enumerate() {
        let left_dim = left
            .len()
            .checked_sub(rank - position)
            .map_or(1, |index| left[index]);
        let right_dim = right
            .len()
            .checked_sub(rank - position)
            .map_or(1, |index| right[index]);
        if left_dim != right_dim && left_dim != 1 && right_dim != 1 {
            return Err(format!(
                "shapes {:?} and {:?} are not broadcastable",
                left, right
            ));
        }
        *slot = left_dim.max(right_dim);
    }
    Ok(shape)
}

/// Broadcasts the leading batch axes of two matmul operands. Unlike
/// `broadcast_shape`, a zero-length axis wins over a length of one, so empty
/// batches stay empty.
fn broadcast_batch(left: &[usize], right: &[usize]) -> Option<Vec<usize>> {
    let rank = left.len().max(right.len());
    let mut shape = Vec::with_capacity(rank);
    for position in 0..rank {
        let left_dim = left
            .len()
            .checked_sub(rank - position)
            .map_or(1, |index| left[index]);
        let right_dim = right
            .len()
            .checked_sub(rank - position)
            .map_or(1, |index| right[index]);
        let dim = if left_dim == right_dim {
            left_dim
        } else if left_dim == 1 {
            right_dim
        } else if right_dim == 1 {
            left_dim
        } else {
            return None;
        };
        shape.push(dim);
    }
    Some(shape)
}

/// Flat index into a batch axis list for one position of the broadcast batch.
fn broadcast_offset(index: &[usize], shape: &[usize]) -> usize {
    let start = index.len() - shape.len();
    let mut linear = 0;
    for (position, dim) in shape.iter().enumerate() {
        let value = if *dim == 1 {
            0
        } else {
            index[start + position]
        };
        linear = linear * dim + value;
    }
    linear
}

fn broadcast_strides(shape: &[usize], target: &[usize]) -> Vec<usize> {
    let mut strides = vec![0; target.len()];
    let mut stride = 1usize;
    for (position, dim) in shape.iter().enumerate().rev() {
        let target_position = target.len() - shape.len() + position;
        strides[target_position] = if *dim == 1 { 0 } else { stride };
        stride *= dim;
    }
    strides
}

fn offset(mut linear: usize, shape: &[usize], strides: &[usize]) -> usize {
    let mut total = 0;
    for position in (0..shape.len()).rev() {
        total += (linear % shape[position]) * strides[position];
        linear /= shape[position];
    }
    total
}

fn unravel(mut linear: usize, shape: &[usize]) -> Vec<usize> {
    let mut index = vec![0; shape.len()];
    for position in (0..shape.len()).rev() {
        index[position] = linear % shape[position];
        linear /= shape[position];
    }
    index
}

fn ravel(index: &[usize], shape: &[usize]) -> usize {
    let mut linear = 0;
    for (position, dim) in shape.iter().enumerate() {
        linear = linear * dim + index.get(position).copied().unwrap_or(0);
    }
    linear
}

impl fmt::Display for Tensor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "tensor(shape={:?}, dtype={}, data={:?})",
            self.shape,
            self.dtype.name(),
            self.data
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{DType, Tensor, no_grad_active, set_no_grad};

    #[test]
    fn broadcasting_and_matmul_work() {
        let matrix = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], DType::F64).unwrap();
        let bias = Tensor::new(vec![10.0, 20.0], vec![2], DType::F64).unwrap();
        let shifted = matrix.broadcast_binary(&bias, "add").unwrap();
        assert_eq!(shifted.data(), &[11.0, 22.0, 13.0, 24.0]);
        let product = matrix.matmul(&matrix).unwrap();
        assert_eq!(product.data(), &[7.0, 10.0, 15.0, 22.0]);
        assert_eq!(product.shape(), &[2, 2]);
    }

    #[test]
    fn reshape_transpose_sum_and_index_work() {
        let tensor = Tensor::new((1..=6).map(f64::from).collect(), vec![2, 3], DType::F64).unwrap();
        let reshaped = tensor.reshape(&[3, -1]).unwrap();
        assert_eq!(reshaped.shape(), &[3, 2]);
        assert_eq!(tensor.transpose().shape(), &[3, 2]);
        let sum = tensor.sum(Some(0)).unwrap();
        assert_eq!(sum.data(), &[5.0, 7.0, 9.0]);
        let row = tensor.get(&[1]).unwrap();
        assert_eq!(row.shape(), &[3]);
        assert_eq!(row.data(), &[4.0, 5.0, 6.0]);
        assert_eq!(tensor.get(&[0, 2]).unwrap().scalar_value(), Some(3.0));
        assert!(tensor.get(&[2]).is_err());
    }

    #[test]
    fn autograd_matches_hand_derivatives() {
        let x = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3], DType::F64)
            .unwrap()
            .as_leaf();
        let w = Tensor::new(vec![1.0, 0.0, -1.0, 2.0, 1.0, 0.0], vec![3, 2], DType::F64)
            .unwrap()
            .as_leaf();
        let loss = x.matmul(&w).unwrap().sum(None).unwrap();
        let grad = loss.grad(&w).unwrap();
        assert_eq!(grad.data(), &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
        let grad_x = loss.grad(&x).unwrap();
        assert_eq!(grad_x.data(), &[1.0, 1.0, 1.0]);
    }

    #[test]
    fn softmax_and_gather_have_correct_gradients() {
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 1.0, 1.0, 1.0], vec![2, 3], DType::F64)
            .unwrap()
            .as_leaf();
        let probs = x.softmax(1).unwrap();
        assert!((probs.data()[0..3].iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let loss = probs.sum(None).unwrap();
        let grad = loss.grad(&x).unwrap();
        assert!(grad.data().iter().all(|value| value.abs() < 1e-9));

        let table = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], DType::F64)
            .unwrap()
            .as_leaf();
        let rows = table.gather_rows(&[1, 1]).unwrap();
        assert_eq!(rows.data(), &[3.0, 4.0, 3.0, 4.0]);
        let grad = rows.sum(None).unwrap().grad(&table).unwrap();
        assert_eq!(grad.data(), &[0.0, 0.0, 2.0, 2.0]);
    }

    #[test]
    fn mean_max_and_argmax_reduce_every_axis() {
        let tensor = Tensor::new((1..=6).map(f64::from).collect(), vec![2, 3], DType::F64).unwrap();
        assert_eq!(tensor.mean(None).unwrap().scalar_value(), Some(3.5));
        assert_eq!(tensor.mean(Some(0)).unwrap().data(), &[2.5, 3.5, 4.5]);
        assert_eq!(tensor.mean(Some(1)).unwrap().data(), &[2.0, 5.0]);
        assert_eq!(tensor.mean(Some(1)).unwrap().shape(), &[2]);

        assert_eq!(tensor.max(None).unwrap().scalar_value(), Some(6.0));
        assert_eq!(tensor.max(Some(0)).unwrap().data(), &[4.0, 5.0, 6.0]);
        assert_eq!(tensor.max(Some(1)).unwrap().data(), &[3.0, 6.0]);

        let argmax = tensor.argmax(None).unwrap();
        assert_eq!(argmax.dtype(), DType::I64);
        assert_eq!(argmax.scalar_value(), Some(5.0));
        assert!(!argmax.requires_grad());
        assert_eq!(tensor.argmax(Some(0)).unwrap().data(), &[1.0, 1.0, 1.0]);
        assert_eq!(tensor.argmax(Some(1)).unwrap().data(), &[2.0, 2.0]);

        let ties = Tensor::new(vec![1.0, 4.0, 4.0, 2.0], vec![2, 2], DType::F64).unwrap();
        assert_eq!(ties.max(Some(1)).unwrap().data(), &[4.0, 4.0]);
        assert_eq!(ties.argmax(Some(1)).unwrap().data(), &[1.0, 0.0]);
    }

    #[test]
    fn reductions_reject_bad_axes_and_empty_dimensions() {
        let tensor = Tensor::new((1..=6).map(f64::from).collect(), vec![2, 3], DType::F64).unwrap();
        for result in [
            tensor.mean(Some(2)),
            tensor.max(Some(2)),
            tensor.argmax(Some(2)),
        ] {
            assert!(result.is_err());
        }
        let empty = Tensor::new(Vec::new(), vec![0, 3], DType::F64).unwrap();
        assert!(empty.mean(None).is_err());
        assert!(empty.mean(Some(0)).is_err());
        assert!(empty.max(None).is_err());
        assert!(empty.max(Some(0)).is_err());
        assert!(empty.argmax(None).is_err());
        assert!(empty.argmax(Some(0)).is_err());
        assert_eq!(empty.max(Some(1)).unwrap().shape(), &[0]);
        assert_eq!(empty.mean(Some(1)).unwrap().shape(), &[0]);
        assert_eq!(empty.argmax(Some(1)).unwrap().shape(), &[0]);
    }

    #[test]
    fn mean_max_and_softmax_have_correct_gradients() {
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], DType::F64)
            .unwrap()
            .as_leaf();
        let row_mean = x.mean(Some(1)).unwrap();
        assert_eq!(row_mean.data(), &[1.5, 3.5]);
        assert_eq!(
            row_mean.sum(None).unwrap().grad(&x).unwrap().data(),
            &[0.5, 0.5, 0.5, 0.5]
        );
        assert_eq!(
            x.mean(None).unwrap().grad(&x).unwrap().data(),
            &[0.25, 0.25, 0.25, 0.25]
        );

        let row_max = x.max(Some(1)).unwrap();
        assert_eq!(row_max.data(), &[2.0, 4.0]);
        assert_eq!(
            row_max.sum(None).unwrap().grad(&x).unwrap().data(),
            &[0.0, 1.0, 0.0, 1.0]
        );

        let ties = Tensor::new(vec![3.0, 3.0, 1.0], vec![1, 3], DType::F64)
            .unwrap()
            .as_leaf();
        assert_eq!(
            ties.max(None).unwrap().grad(&ties).unwrap().data(),
            &[0.5, 0.5, 0.0]
        );

        let logits = Tensor::new(vec![0.0, 0.0], vec![1, 2], DType::F64)
            .unwrap()
            .as_leaf();
        let weights = Tensor::new(vec![1.0, 3.0], vec![1, 2], DType::F64).unwrap();
        let weighted = logits
            .softmax(1)
            .unwrap()
            .broadcast_binary(&weights, "mul")
            .unwrap()
            .sum(None)
            .unwrap();
        assert_eq!(weighted.scalar_value(), Some(2.0));
        let grad = weighted.grad(&logits).unwrap();
        assert!((grad.data()[0] + 0.5).abs() < 1e-12);
        assert!((grad.data()[1] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn autograd_broadcast_and_relu() {
        let x = Tensor::new(vec![-1.0, 2.0], vec![1, 2], DType::F64)
            .unwrap()
            .as_leaf();
        let b = Tensor::new(vec![1.0, 1.0], vec![2], DType::F64)
            .unwrap()
            .as_leaf();
        let loss = x
            .broadcast_binary(&b, "add")
            .unwrap()
            .relu()
            .sum(None)
            .unwrap();
        assert_eq!(loss.grad(&b).unwrap().data(), &[0.0, 1.0]);
        assert_eq!(loss.grad(&x).unwrap().data(), &[0.0, 1.0]);
    }

    #[test]
    fn dtype_names_parse_and_cast() {
        for (alias, dtype) in [
            ("bf16", DType::BF16),
            ("bfloat16", DType::BF16),
            ("F32", DType::F32),
            ("float32", DType::F32),
            ("f64", DType::F64),
            ("float", DType::F64),
            ("int", DType::I64),
            ("int64", DType::I64),
        ] {
            assert_eq!(DType::parse(alias), Some(dtype), "alias {alias}");
        }
        assert_eq!(DType::parse("complex128"), None);
        assert_eq!(DType::BF16.name(), "bf16");
        assert_eq!(DType::F32.name(), "f32");
        assert_eq!(DType::F64.name(), "f64");
        assert_eq!(DType::I64.name(), "i64");

        let floats = Tensor::new(vec![1.9, -2.7], vec![2], DType::F64).unwrap();
        let ints = floats.clone().with_dtype(DType::I64);
        assert_eq!(ints.dtype(), DType::I64);
        assert_eq!(ints.data(), &[1.0, -2.0]);
        let same = ints.clone().with_dtype(DType::I64);
        assert_eq!(same.data(), ints.data());
        let narrow = floats.with_dtype(DType::F32);
        assert_eq!(narrow.dtype(), DType::F32);
        assert!((narrow.data()[0] - 1.9).abs() < 1e-6);
    }

    #[test]
    fn reshape_rejects_impossible_shapes() {
        let tensor = Tensor::new((0..6).map(f64::from).collect(), vec![2, 3], DType::F64).unwrap();
        assert!(tensor.reshape(&[1, 1, 1, 1, 1, 1, 1, 1, 1]).is_err());
        assert!(tensor.reshape(&[-1, -1]).is_err());
        assert!(tensor.reshape(&[-2, 3]).is_err());
        assert!(tensor.reshape(&[4, -1]).is_err());
        assert!(tensor.reshape(&[2, 2]).is_err());
        assert!(tensor.reshape(&[isize::MAX, isize::MAX]).is_err());
        assert_eq!(tensor.reshape(&[-1]).unwrap().shape(), &[6]);
    }

    #[test]
    fn permute_reorders_axes_and_validates_them() {
        let tensor =
            Tensor::new((0..24).map(f64::from).collect(), vec![2, 3, 4], DType::F64).unwrap();
        let permuted = tensor.permute(&[2, 0, 1]).unwrap();
        assert_eq!(permuted.shape(), &[4, 2, 3]);
        assert_eq!(permuted.get(&[0, 0, 0]).unwrap().scalar_value(), Some(0.0));
        assert_eq!(permuted.get(&[1, 0, 0]).unwrap().scalar_value(), Some(1.0));
        assert_eq!(permuted.get(&[0, 1, 0]).unwrap().scalar_value(), Some(12.0));
        assert_eq!(permuted.get(&[0, 0, 1]).unwrap().scalar_value(), Some(4.0));
        assert!(tensor.permute(&[0, 1]).is_err());
        assert!(tensor.permute(&[0, 1, 3]).is_err());
        assert!(tensor.permute(&[0, 0, 1]).is_err());
    }

    #[test]
    fn broadcast_rejects_bad_shapes_and_unknown_ops() {
        let matrix = Tensor::new(vec![1.0; 6], vec![2, 3], DType::F64).unwrap();
        let column = Tensor::new(vec![1.0; 2], vec![2], DType::F64).unwrap();
        assert!(matrix.broadcast_binary(&column, "add").is_err());
        assert!(matrix.broadcast_binary(&matrix, "matrix_power").is_err());
        let modulo = matrix.broadcast_binary(&matrix, "mod").unwrap();
        assert_eq!(modulo.data(), &[0.0; 6]);
    }

    #[test]
    fn matmul_handles_vector_shapes_and_mismatches() {
        let row = Tensor::new(vec![1.0, 2.0, 3.0], vec![3], DType::F64).unwrap();
        let column = Tensor::new(vec![1.0, 1.0, 1.0], vec![3], DType::F64).unwrap();
        assert_eq!(row.matmul(&column).unwrap().scalar_value(), Some(6.0));

        let matrix =
            Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3], DType::F64).unwrap();
        let tall = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2], DType::F64).unwrap();
        assert_eq!(row.matmul(&tall).unwrap().data(), &[22.0, 28.0]);
        assert!(row.matmul(&matrix).is_err());
        assert_eq!(matrix.matmul(&column).unwrap().data(), &[6.0, 15.0]);

        assert!(
            row.matmul(&Tensor::new(vec![1.0, 2.0], vec![2], DType::F64).unwrap())
                .is_err()
        );
        assert!(matrix.matmul(&matrix).is_err());
        let cube = Tensor::new((0..8).map(f64::from).collect(), vec![2, 2, 2], DType::F64).unwrap();
        let batched = cube.matmul(&cube).unwrap();
        assert_eq!(batched.shape(), &[2, 2, 2]);
        assert_eq!(
            batched.data(),
            &[2.0, 3.0, 6.0, 11.0, 46.0, 55.0, 66.0, 79.0]
        );
    }

    #[test]
    fn matmul_broadcasts_batch_dimensions() {
        let left = Tensor::new(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1.0, 0.0, 1.0],
            vec![2, 2, 3],
            DType::F64,
        )
        .unwrap();
        let identity = Tensor::new(
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            vec![2, 3, 2],
            DType::F64,
        )
        .unwrap();
        let flat = Tensor::new(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], vec![3, 2], DType::F64).unwrap();
        let batched = left.matmul(&identity).unwrap();
        assert_eq!(batched.shape(), &[2, 2, 2]);
        assert_eq!(
            batched.data(),
            &[4.0, 5.0, 10.0, 11.0, 24.0, 24.0, 2.0, 2.0]
        );
        let shared = left.matmul(&flat).unwrap();
        assert_eq!(shared.shape(), &[2, 2, 2]);
        assert_eq!(shared.data(), &[4.0, 5.0, 10.0, 11.0, 16.0, 17.0, 2.0, 1.0]);

        let plane =
            Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3], DType::F64).unwrap();
        let trailing = plane.matmul(&identity).unwrap();
        assert_eq!(trailing.shape(), &[2, 2, 2]);
        assert_eq!(
            trailing.data(),
            &[4.0, 5.0, 10.0, 11.0, 6.0, 6.0, 15.0, 15.0]
        );

        let stacked = Tensor::new(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            vec![2, 1, 2, 2],
            DType::F64,
        )
        .unwrap();
        let shared = Tensor::new(
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            vec![1, 2, 2, 2],
            DType::F64,
        )
        .unwrap();
        let broadcast = stacked.matmul(&shared).unwrap();
        assert_eq!(broadcast.shape(), &[2, 2, 2, 2]);
        assert_eq!(
            broadcast.data(),
            &[
                1.0, 2.0, 3.0, 4.0, 3.0, 3.0, 7.0, 7.0, 5.0, 6.0, 7.0, 8.0, 11.0, 11.0, 15.0, 15.0
            ]
        );

        let vector = Tensor::new(vec![1.0, 2.0], vec![2], DType::F64).unwrap();
        let unit = Tensor::new(
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            vec![2, 2, 2],
            DType::F64,
        )
        .unwrap();
        let rows = vector.matmul(&unit).unwrap();
        assert_eq!(rows.shape(), &[2, 2]);
        assert_eq!(rows.data(), &[1.0, 2.0, 3.0, 3.0]);
        let ones = Tensor::new(vec![1.0; 3], vec![3], DType::F64).unwrap();
        let columns = left.matmul(&ones).unwrap();
        assert_eq!(columns.shape(), &[2, 2]);
        assert_eq!(columns.data(), &[6.0, 15.0, 24.0, 2.0]);
        let batch = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], DType::F64).unwrap();
        let reduced = batch.matmul(&vector).unwrap();
        assert_eq!(reduced.shape(), &[2]);
        assert_eq!(reduced.data(), &[5.0, 11.0]);
    }

    #[test]
    fn matmul_rejects_incompatible_shapes() {
        let inner = Tensor::new(vec![0.0; 6], vec![2, 3], DType::F64).unwrap();
        let other = Tensor::new(vec![0.0; 8], vec![4, 2], DType::F64).unwrap();
        let error = inner.matmul(&other).unwrap_err();
        assert_eq!(error, "matmul shape mismatch: [2, 3] @ [4, 2]");

        let batched = Tensor::new(vec![0.0; 12], vec![2, 2, 3], DType::F64).unwrap();
        let clash = Tensor::new(vec![0.0; 18], vec![3, 3, 2], DType::F64).unwrap();
        let error = batched.matmul(&clash).unwrap_err();
        assert_eq!(
            error,
            "matmul batch shapes are not broadcastable: [2, 2, 3] @ [3, 3, 2]"
        );

        let vector = Tensor::new(vec![0.0; 3], vec![3], DType::F64).unwrap();
        assert!(vector.matmul(&inner).is_err());
        assert!(Tensor::scalar(1.0).matmul(&vector).is_err());
    }

    #[test]
    fn reductions_and_slices_validate_axes() {
        let tensor = Tensor::new((0..6).map(f64::from).collect(), vec![2, 3], DType::F64).unwrap();
        assert!(tensor.sum(Some(2)).is_err());
        assert!(tensor.slice_axis(2, 0, 1).is_err());
        let sliced = tensor.slice_axis(1, 1, 3).unwrap();
        assert_eq!(sliced.shape(), &[2, 2]);
        assert_eq!(sliced.data(), &[1.0, 2.0, 4.0, 5.0]);
        assert_eq!(tensor.slice_axis(0, 1, 1).unwrap().shape(), &[0, 3]);
        assert_eq!(
            tensor.slice_axis(0, -1, 2).unwrap().data(),
            &[3.0, 4.0, 5.0]
        );
    }

    #[test]
    fn pooling_and_convolution_validate_geometry() {
        let image =
            Tensor::new((0..16).map(f64::from).collect(), vec![4, 4, 1], DType::F64).unwrap();
        let pooled = image.max_pool2d(2, 2, 0).unwrap();
        assert_eq!(pooled.shape(), &[2, 2, 1]);
        assert_eq!(pooled.data(), &[5.0, 7.0, 13.0, 15.0]);
        let average = image.avg_pool2d(2, 2, 0).unwrap();
        assert_eq!(average.data(), &[2.5, 4.5, 10.5, 12.5]);
        assert!(image.max_pool2d(0, 1, 0).is_err());
        assert!(image.avg_pool2d(2, 0, 0).is_err());
        assert!(image.max_pool2d(2, 2, 5000).is_err());
        assert!(image.avg_pool2d(8, 2, 0).is_err());
        let flat = Tensor::new(vec![0.0; 4], vec![4], DType::F64).unwrap();
        assert!(flat.max_pool2d(2, 2, 0).is_err());

        let input = Tensor::new(vec![0.0; 9], vec![3, 3, 1], DType::F64).unwrap();
        let weight = Tensor::new(vec![1.0; 4], vec![2, 2, 1, 1], DType::F64).unwrap();
        assert_eq!(
            input.conv2d(&weight, None, 1, 0).unwrap().shape(),
            &[2, 2, 1]
        );
        assert!(input.conv2d(&weight, None, 0, 0).is_err());
        let bias = Tensor::new(vec![1.0, 2.0], vec![2], DType::F64).unwrap();
        assert!(input.conv2d(&weight, Some(&bias), 1, 0).is_err());
        let wrong_channels = Tensor::new(vec![1.0; 8], vec![2, 2, 2, 1], DType::F64).unwrap();
        assert!(input.conv2d(&wrong_channels, None, 1, 0).is_err());
        let not_square = Tensor::new(vec![1.0; 6], vec![2, 3, 1, 1], DType::F64).unwrap();
        assert!(input.conv2d(&not_square, None, 1, 0).is_err());
    }

    #[test]
    fn gather_and_softmax_validate_arguments() {
        let table = Tensor::new((0..6).map(f64::from).collect(), vec![3, 2], DType::F64).unwrap();
        assert!(table.gather_rows(&[3]).is_err());
        assert!(Tensor::scalar(1.0).gather_rows(&[0]).is_err());
        assert_eq!(
            table.gather_rows(&[2, 0]).unwrap().data(),
            &[4.0, 5.0, 0.0, 1.0]
        );
        assert!(table.softmax(2).is_err());
        assert_eq!(table.softmax(0).unwrap().shape(), &[3, 2]);
        let column = table.softmax(0).unwrap();
        assert!((column.data()[0] + column.data()[2] + column.data()[4] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn indexing_rejects_too_many_axes() {
        let matrix = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2], DType::F64).unwrap();
        assert!(matrix.get(&[0, 0, 0]).is_err());
        assert_eq!(matrix.get(&[-1, -1]).unwrap().scalar_value(), Some(4.0));
        assert_eq!(matrix.numel(), 4);
        assert_eq!(matrix.ndim(), 2);
        assert!(matrix.heap_bytes() > 0);
        assert!(!matrix.requires_grad());
        assert!(!matrix.is_scalar());
        assert!(Tensor::scalar(2.0).is_scalar());
    }

    #[test]
    fn tensor_new_rejects_bad_buffers() {
        assert!(Tensor::new(vec![1.0, 2.0], vec![3], DType::F64).is_err());
        assert!(Tensor::new(vec![1.0; 9], vec![1, 1, 1, 1, 1, 1, 1, 1, 1], DType::F64).is_err());
        assert!(Tensor::new(vec![1.0], vec![usize::MAX, 2], DType::F64).is_err());
    }

    #[test]
    fn no_grad_suppresses_graph_recording() {
        assert!(!no_grad_active());
        let previous = set_no_grad(true);
        assert!(no_grad_active());
        let leaf = Tensor::new(vec![1.0, 2.0], vec![2], DType::F64)
            .unwrap()
            .as_leaf();
        let sum = leaf
            .broadcast_binary(&leaf, "add")
            .unwrap()
            .sum(None)
            .unwrap();
        assert!(!sum.requires_grad());
        assert!(sum.grad(&leaf).is_none());
        set_no_grad(previous);
        assert!(!no_grad_active());
    }

    /// Compare an analytic gradient against central finite differences.
    ///
    /// `build` must return `(scalar_loss, leaf)` so the same graph shape is
    /// rebuilt for every perturbation.
    fn assert_numeric_gradient<F>(build: F, data: &[f64], tolerance: f64)
    where
        F: Fn(&[f64]) -> (Tensor, Tensor),
    {
        let (loss, leaf) = build(data);
        let analytic = loss
            .grad(&leaf)
            .expect("leaf should receive a gradient")
            .data()
            .to_vec();
        assert!(
            analytic.iter().any(|value| value.abs() > 1e-3),
            "gradient is trivially zero; the check would prove nothing"
        );
        let eps = 1e-6;
        for index in 0..data.len() {
            let mut forward = data.to_vec();
            forward[index] += eps;
            let mut backward = data.to_vec();
            backward[index] -= eps;
            let up = build(&forward).0.scalar_value().unwrap();
            let down = build(&backward).0.scalar_value().unwrap();
            let numeric = (up - down) / (2.0 * eps);
            assert!(
                (numeric - analytic[index]).abs() <= tolerance,
                "element {index}: numeric {numeric} vs analytic {}",
                analytic[index]
            );
        }
    }

    #[test]
    fn numeric_gradient_matches_matmul_softmax_loss() {
        let weight =
            Tensor::new(vec![0.4, -0.8, 1.2, 0.6, -0.5, 0.9], vec![3, 2], DType::F64).unwrap();
        let bias = Tensor::new(vec![0.1, -0.2], vec![2], DType::F64).unwrap();
        let target = Tensor::new(vec![1.0, -0.5, 0.3, 0.8], vec![2, 2], DType::F64).unwrap();
        let data = [0.5, -1.2, 2.0, 1.1, 0.3, -0.7];
        assert_numeric_gradient(
            |values| {
                let x = Tensor::new(values.to_vec(), vec![2, 3], DType::F64)
                    .unwrap()
                    .as_leaf();
                let logits = x
                    .matmul(&weight)
                    .unwrap()
                    .broadcast_binary(&bias, "add")
                    .unwrap();
                let loss = logits
                    .softmax(1)
                    .unwrap()
                    .broadcast_binary(&target, "mul")
                    .unwrap()
                    .sum(None)
                    .unwrap();
                (loss, x)
            },
            &data,
            1e-5,
        );
    }

    #[test]
    fn matmul_gradients_reduce_batch_broadcasts() {
        let weight = Tensor::new(
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            vec![2, 3, 2],
            DType::F64,
        )
        .unwrap();
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1.0, 0.0, 1.0];
        let input = Tensor::new(data.to_vec(), vec![2, 2, 3], DType::F64)
            .unwrap()
            .as_leaf();
        let loss = input.matmul(&weight).unwrap().sum(None).unwrap();
        let grad = loss.grad(&input).unwrap();
        assert_eq!(grad.shape(), &[2, 2, 3]);
        assert_eq!(
            grad.data(),
            &[1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
        );
        let weight_leaf = weight.as_leaf();
        let loss = input
            .detach()
            .matmul(&weight_leaf)
            .unwrap()
            .sum(None)
            .unwrap();
        let grad = loss.grad(&weight_leaf).unwrap();
        assert_eq!(grad.shape(), &[2, 3, 2]);
        assert_eq!(
            grad.data(),
            &[5.0, 5.0, 7.0, 7.0, 9.0, 9.0, 8.0, 8.0, 8.0, 8.0, 10.0, 10.0]
        );

        let flat = Tensor::new(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], vec![3, 2], DType::F64)
            .unwrap()
            .as_leaf();
        let loss = input.detach().matmul(&flat).unwrap().sum(None).unwrap();
        let grad = loss.grad(&flat).unwrap();
        assert_eq!(grad.shape(), &[3, 2]);
        assert_eq!(grad.data(), &[13.0, 13.0, 15.0, 15.0, 19.0, 19.0]);

        let stacked = Tensor::new(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            vec![2, 1, 2, 2],
            DType::F64,
        )
        .unwrap()
        .as_leaf();
        let shared = Tensor::new(
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            vec![1, 2, 2, 2],
            DType::F64,
        )
        .unwrap()
        .as_leaf();
        let loss = stacked.matmul(&shared).unwrap().sum(None).unwrap();
        let grad = loss.grad(&stacked).unwrap();
        assert_eq!(grad.shape(), &[2, 1, 2, 2]);
        assert_eq!(grad.data(), &[3.0; 8]);
        let grad = loss.grad(&shared).unwrap();
        assert_eq!(grad.shape(), &[1, 2, 2, 2]);
        assert_eq!(
            grad.data(),
            &[16.0, 16.0, 20.0, 20.0, 16.0, 16.0, 20.0, 20.0]
        );

        let vector = Tensor::new(vec![1.0, 2.0], vec![2], DType::F64)
            .unwrap()
            .as_leaf();
        let unit = Tensor::new(
            vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            vec![2, 2, 2],
            DType::F64,
        )
        .unwrap();
        let loss = vector.matmul(&unit).unwrap().sum(None).unwrap();
        let grad = loss.grad(&vector).unwrap();
        assert_eq!(grad.shape(), &[2]);
        assert_eq!(grad.data(), &[3.0, 3.0]);

        let ones = Tensor::new(vec![1.0; 3], vec![3], DType::F64)
            .unwrap()
            .as_leaf();
        let loss = input.detach().matmul(&ones).unwrap().sum(None).unwrap();
        let grad = loss.grad(&ones).unwrap();
        assert_eq!(grad.shape(), &[3]);
        assert_eq!(grad.data(), &[13.0, 15.0, 19.0]);
    }

    #[test]
    fn numeric_gradient_matches_batched_matmul() {
        let weights = [
            1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 1.5, 0.25, -0.5, 1.0, 2.0, 0.5, -1.5, 4.0, 0.75, -0.25,
        ];
        let right = Tensor::new(
            vec![1.0, 0.5, -0.5, 2.0, 0.25, 1.0, -1.0, 0.5],
            vec![1, 2, 2, 2],
            DType::F64,
        )
        .unwrap();
        let weight = Tensor::new(weights.to_vec(), vec![2, 2, 2, 2], DType::F64).unwrap();
        let data = [1.0, -2.0, 0.5, 3.0, -1.5, 0.25, 2.0, 1.0];
        assert_numeric_gradient(
            |values| {
                let left = Tensor::new(values.to_vec(), vec![2, 1, 2, 2], DType::F64)
                    .unwrap()
                    .as_leaf();
                let product = left.matmul(&right).unwrap();
                let loss = product
                    .broadcast_binary(&weight, "mul")
                    .unwrap()
                    .sum(None)
                    .unwrap();
                (loss, left)
            },
            &data,
            1e-5,
        );
        assert_numeric_gradient(
            |values| {
                let right = Tensor::new(values.to_vec(), vec![1, 2, 2, 2], DType::F64)
                    .unwrap()
                    .as_leaf();
                let left = Tensor::new(data.to_vec(), vec![2, 1, 2, 2], DType::F64).unwrap();
                let product = left.matmul(&right).unwrap();
                let loss = product
                    .broadcast_binary(&weight, "mul")
                    .unwrap()
                    .sum(None)
                    .unwrap();
                (loss, right)
            },
            &[1.0, 0.5, -0.5, 2.0, 0.25, 1.0, -1.0, 0.5],
            1e-5,
        );
    }

    #[test]
    fn numeric_gradient_matches_relu_composite() {
        let weight = Tensor::new(vec![1.0, 0.5, -0.7, 1.3], vec![2, 2], DType::F64).unwrap();
        let bias = Tensor::new(vec![0.1, -0.2], vec![2], DType::F64).unwrap();
        let data = [0.8, -1.1, 1.4, 0.6];
        assert_numeric_gradient(
            |values| {
                let x = Tensor::new(values.to_vec(), vec![2, 2], DType::F64)
                    .unwrap()
                    .as_leaf();
                let hidden = x
                    .matmul(&weight)
                    .unwrap()
                    .broadcast_binary(&bias, "add")
                    .unwrap()
                    .relu();
                let loss = hidden
                    .broadcast_binary(&hidden, "mul")
                    .unwrap()
                    .sum(None)
                    .unwrap();
                (loss, x)
            },
            &data,
            1e-5,
        );
    }
}
