use assert_cmd::Command;
use predicates::prelude::*;

#[test]
fn tensors_build_broadcast_matmul_and_reduce() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("tensor.cortex");
    std::fs::write(
        &file,
        r#"set x to tensor([[1, 2], [3, 4]])
set y to tensor([[5, 6], [7, 8]])
show type(x)
show tensor_shape(x)
show tensor_ndim(x)
show tensor_dtype(x)
show tensor_to_list(x @ y)
show tensor_to_list(x + 1)
show tensor_to_list(x + tensor([10, 20]))
show tensor_to_list(tensor_reshape(x, [4]))
show tensor_to_list(tensor_transpose(x))
show tensor_to_list(tensor_sum(x, 0))
show tensor_to_list(x[0:1])
show tensor_to_list(x[-1:])
show tensor_to_list(tensor_relu(tensor([[-1, 2]])))
show x[0]
show x[[1, 0]]
show tensor_to_list(tensor([1, 2], null, "i64"))
show tensor_dtype(tensor([1, 2], null, "f32"))
show tensor_dtype(tensor([1.1], null, "bf16"))
show to_fixed(tensor_to_list(tensor([1.1], null, "bf16"))[0], 4)
show len(x)
for row in x {
  show len(row)
}
show x == x
show x == y
"#,
    )
    .unwrap();
    let mut cmd = Command::cargo_bin("cortex").unwrap();
    cmd.args(["run", file.to_str().unwrap()]);
    cmd.assert().success().stdout(
        "tensor\n[2, 2]\n2\nf64\n[[19.0, 22.0], [43.0, 50.0]]\n[[2.0, 3.0], [4.0, 5.0]]\n[[11.0, 22.0], [13.0, 24.0]]\n[1.0, 2.0, 3.0, 4.0]\n[[1.0, 3.0], [2.0, 4.0]]\n[4.0, 6.0]\n[[1.0, 2.0]]\n[[3.0, 4.0]]\n[[0.0, 2.0]]\ntensor(shape=[2], dtype=f64, data=[1.0, 2.0])\n3.0\n[1, 2]\nf32\nbf16\n1.1016\n2\n2\n2\ntrue\nfalse\n",
    );
}

#[test]
fn tensor_shape_errors_raise_ctx302() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("errors.cortex");
    std::fs::write(
        &file,
        r#"set x to tensor([[1, 2], [3, 4]])
try {
  tensor([[1, 2], [3]])
} catch e {
  show error_code(e)
}
try {
  x @ tensor([1, 2, 3])
} catch e {
  show error_code(e)
}
try {
  tensor_reshape(x, [3])
} catch e {
  show error_code(e)
}
try {
  x + tensor([1, 2, 3])
} catch e {
  show error_code(e)
}
"#,
    )
    .unwrap();
    let mut cmd = Command::cargo_bin("cortex").unwrap();
    cmd.args(["run", file.to_str().unwrap()]);
    cmd.assert()
        .success()
        .stdout(predicate::eq("CTX302\nCTX302\nCTX302\nCTX302\n"));
}

#[test]
fn autograd_returns_gradients_for_tensor_graphs() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("grad.cortex");
    std::fs::write(
        &file,
        r#"set x to tensor([[1, 2, 3]], null, null, true)
set w to tensor([1, 0, -1, 2, 1, 0], [3, 2], null, true)
set loss to tensor_sum(x @ w)
show tensor_requires_grad(loss)
show tensor_requires_grad(x)
show tensor_to_list(tensor_grad(loss, w))
show tensor_to_list(tensor_grad(loss, x))
set y to tensor([[-1, 2]], null, null, true)
set b to tensor([1, 1], null, null, true)
set l2 to tensor_sum(tensor_relu(y + b))
show tensor_to_list(tensor_grad(l2, b))
show tensor_to_list(tensor_grad(l2, y))
show tensor_requires_grad(tensor_detach(loss))
try {
  tensor_grad(tensor([1, 2]), tensor([1, 2]))
} catch e {
  show error_code(e)
}
"#,
    )
    .unwrap();
    let mut cmd = Command::cargo_bin("cortex").unwrap();
    cmd.args(["run", file.to_str().unwrap()]);
    cmd.assert().success().stdout(predicate::eq(
        "true\ntrue\n[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]\n[[1.0, 1.0, 1.0]]\n[0.0, 1.0]\n[[0.0, 1.0]]\nfalse\nCTX302\n",
    ));
}

#[test]
fn tensor_matmul_broadcasts_batches_and_vectors() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("batched.cortex");
    std::fs::write(
        &file,
        r#"set a to tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [1, 0, 1]]])
set b to tensor([[[1, 0], [0, 1], [1, 1]], [[1, 1], [1, 1], [1, 1]]])
show tensor_shape(a @ b)
show tensor_to_list(a @ b)
show tensor_to_list(a @ tensor([[1, 0], [0, 1], [1, 1]]))
set plane to tensor([[1, 2, 3], [4, 5, 6]])
show tensor_shape(plane @ b)
show tensor_to_list(plane @ b)
set stacked to tensor([[[[1, 2], [3, 4]]], [[[5, 6], [7, 8]]]])
set shared to tensor([[[[1, 0], [0, 1]], [[1, 1], [1, 1]]]])
show tensor_shape(stacked @ shared)
show tensor_to_list(stacked @ shared)
set v to tensor([1, 2])
set unit to tensor([[[1, 0], [0, 1]], [[1, 1], [1, 1]]])
show tensor_shape(v @ unit)
show tensor_to_list(v @ unit)
show tensor_to_list(tensor([1, 1, 1]) @ b)
show tensor_to_list(tensor([[1, 2], [3, 4]]) @ v)
show tensor_to_list(v @ tensor([[1, 2], [3, 4]]))
show tensor_to_list(v @ v)
"#,
    )
    .unwrap();
    let mut cmd = Command::cargo_bin("cortex").unwrap();
    cmd.args(["run", file.to_str().unwrap()]);
    cmd.assert().success().stdout(predicate::eq(
        "[2, 2, 2]\n\
[[[4.0, 5.0], [10.0, 11.0]], [[24.0, 24.0], [2.0, 2.0]]]\n\
[[[4.0, 5.0], [10.0, 11.0]], [[16.0, 17.0], [2.0, 1.0]]]\n\
[2, 2, 2]\n\
[[[4.0, 5.0], [10.0, 11.0]], [[6.0, 6.0], [15.0, 15.0]]]\n\
[2, 2, 2, 2]\n\
[[[[1.0, 2.0], [3.0, 4.0]], [[3.0, 3.0], [7.0, 7.0]]], [[[5.0, 6.0], [7.0, 8.0]], [[11.0, 11.0], [15.0, 15.0]]]]\n\
[2, 2]\n\
[[1.0, 2.0], [3.0, 3.0]]\n\
[[2.0, 2.0], [3.0, 3.0]]\n\
[5.0, 11.0]\n\
[7.0, 10.0]\n\
5.0\n",
    ));
}

#[test]
fn tensor_matmul_batch_gradients_follow_operand_shapes() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("batched_grad.cortex");
    std::fs::write(
        &file,
        r#"set x to tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [1, 0, 1]]], null, null, true)
set w to tensor([[[1, 0], [0, 1], [1, 1]], [[1, 1], [1, 1], [1, 1]]])
show tensor_to_list(tensor_grad(tensor_sum(x @ w), x))
set s to tensor([[[[1, 2], [3, 4]]], [[[5, 6], [7, 8]]]], null, null, true)
set r to tensor([[[[1, 0], [0, 1]], [[1, 1], [1, 1]]]], null, null, true)
set loss to tensor_sum(s @ r)
show tensor_to_list(tensor_grad(loss, s))
show tensor_to_list(tensor_grad(loss, r))
set v to tensor([1, 2], null, null, true)
set unit to tensor([[[1, 0], [0, 1]], [[1, 1], [1, 1]]])
show tensor_shape(tensor_grad(tensor_sum(v @ unit), v))
show tensor_to_list(tensor_grad(tensor_sum(v @ unit), v))
set k to tensor([1, 1, 1], null, null, true)
show tensor_shape(tensor_grad(tensor_sum(x @ k), k))
show tensor_to_list(tensor_grad(tensor_sum(x @ k), k))
"#,
    )
    .unwrap();
    let mut cmd = Command::cargo_bin("cortex").unwrap();
    cmd.args(["run", file.to_str().unwrap()]);
    cmd.assert().success().stdout(predicate::eq(
        "[[[1.0, 1.0, 2.0], [1.0, 1.0, 2.0]], [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]]\n\
[[[[3.0, 3.0], [3.0, 3.0]]], [[[3.0, 3.0], [3.0, 3.0]]]]\n\
[[[[16.0, 16.0], [20.0, 20.0]], [[16.0, 16.0], [20.0, 20.0]]]]\n\
[2]\n\
[3.0, 3.0]\n\
[3]\n\
[13.0, 15.0, 19.0]\n",
    ));
}

#[test]
fn tensor_matmul_rejects_incompatible_batch_shapes() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("batched_errors.cortex");
    std::fs::write(
        &file,
        r#"set a to tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [1, 0, 1]]])
try { a @ tensor([[[1, 2], [3, 4]]]) } catch e { show error_code(e) }
try { a @ tensor([[[1, 2], [3, 4]]]) } catch e { show error_message(e) }
set clash to tensor([[[1, 2], [3, 4], [5, 6]], [[1, 2], [3, 4], [5, 6]], [[1, 2], [3, 4], [5, 6]]])
try { a @ clash } catch e { show error_code(e) }
try { a @ clash } catch e { show error_message(e) }
try { tensor([1, 2, 3]) @ a } catch e { show error_message(e) }
"#,
    )
    .unwrap();
    let mut cmd = Command::cargo_bin("cortex").unwrap();
    cmd.args(["run", file.to_str().unwrap()]);
    cmd.assert().success().stdout(predicate::eq(
        "CTX302\n\
matmul shape mismatch: [2, 2, 3] @ [1, 2, 2]\n\
CTX302\n\
matmul batch shapes are not broadcastable: [2, 2, 3] @ [3, 3, 2]\n\
matmul shape mismatch: [3] @ [2, 2, 3]\n",
    ));
}

#[test]
fn astype_converts_dtype_and_rejects_unknown() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("astype.cortex");
    std::fs::write(
        &file,
        r#"show tensor_dtype(tensor_astype(tensor([1.5]), "f32"))
show tensor_dtype(tensor_astype(tensor([1.5]), "bf16"))
show tensor_to_list(tensor_astype(tensor([1.7]), "i64"))
show tensor_to_list(tensor_astype(tensor([1]), "f64"))
try { tensor_astype(tensor([1.0]), "nope") } catch e { show error_code(e) }
"#,
    )
    .unwrap();
    let mut cmd = Command::cargo_bin("cortex").unwrap();
    cmd.args(["run", file.to_str().unwrap()]);
    cmd.assert()
        .success()
        .stdout(predicate::eq("f32\nbf16\n[1]\n[1.0]\nCTX302\n"));
}

#[test]
fn tensor_reductions_mean_max_and_argmax() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("reduce.cortex");
    std::fs::write(
        &file,
        r#"set x to tensor([[1, 2, 3], [4, 5, 6]])
show tensor_to_list(tensor_mean(x))
show tensor_to_list(tensor_mean(x, 0))
show tensor_to_list(tensor_mean(x, 1))
show tensor_to_list(tensor_mean(x, null))
show tensor_to_list(tensor_max(x))
show tensor_to_list(tensor_max(x, 0))
show tensor_to_list(tensor_max(x, 1))
show tensor_to_list(tensor_argmax(x))
show tensor_dtype(tensor_argmax(x))
show tensor_to_list(tensor_argmax(x, 0))
show tensor_to_list(tensor_argmax(x, 1))
show tensor_shape(tensor_argmax(x, 1))
set t to tensor([[1, 4, 4], [2, 2, 1]])
show tensor_to_list(tensor_max(t, 1))
show tensor_to_list(tensor_argmax(t, 1))
show tensor_to_list(tensor_mean(tensor([1, 2], null, "i64")))
"#,
    )
    .unwrap();
    let mut cmd = Command::cargo_bin("cortex").unwrap();
    cmd.args(["run", file.to_str().unwrap()]);
    cmd.assert().success().stdout(predicate::eq(
        "3.5\n[2.5, 3.5, 4.5]\n[2.0, 5.0]\n3.5\n6.0\n[4.0, 5.0, 6.0]\n[3.0, 6.0]\n5\ni64\n[1, 1, 1]\n[2, 2]\n[2]\n[4.0, 2.0]\n[1, 0]\n1.5\n",
    ));
}

#[test]
fn tensor_softmax_slice_and_gather_are_exposed() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("kernels.cortex");
    std::fs::write(
        &file,
        r#"set x to tensor([[1, 2, 3], [4, 5, 6]])
set s to tensor_softmax(x, 1)
show tensor_shape(s)
set first to tensor_to_list(s)[0]
show to_fixed(first[0] + first[1] + first[2], 6)
show to_fixed(first[2], 6)
show to_fixed(tensor_to_list(s)[1][0], 6)
set t to tensor([[0, 1], [2, 3], [4, 5]])
show tensor_to_list(tensor_slice(t, 0, 1, 3))
show tensor_to_list(tensor_slice(t, 0, -2, 3))
show tensor_to_list(tensor_slice(t, 1, -1, 2))
show tensor_to_list(tensor_slice(t, 0, 0, 5))
show tensor_to_list(tensor_gather(t, [2, 0]))
show tensor_to_list(tensor_gather(t, [2, 2]))
show tensor_shape(tensor_gather(t, [1]))
"#,
    )
    .unwrap();
    let mut cmd = Command::cargo_bin("cortex").unwrap();
    cmd.args(["run", file.to_str().unwrap()]);
    cmd.assert().success().stdout(predicate::eq(
        "[2, 3]\n1.000000\n0.665241\n0.090031\n[[2.0, 3.0], [4.0, 5.0]]\n[[2.0, 3.0], [4.0, 5.0]]\n[[1.0], [3.0], [5.0]]\n[[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]\n[[4.0, 5.0], [0.0, 1.0]]\n[[4.0, 5.0], [4.0, 5.0]]\n[1, 2]\n",
    ));
}

#[test]
fn tensor_reductions_and_kernels_carry_gradients() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("kernel_grad.cortex");
    std::fs::write(
        &file,
        r#"set x to tensor([[0, 0]], null, null, true)
set w to tensor([1, 3])
set loss to tensor_sum(tensor_softmax(x, 1) * w)
show tensor_to_list(tensor_grad(loss, x))
set m to tensor([[1, 2], [3, 4]], null, null, true)
show tensor_to_list(tensor_grad(tensor_sum(tensor_mean(m, 1)), m))
show tensor_to_list(tensor_grad(tensor_mean(m), m))
set p to tensor([[1, 5], [2, 4]], null, null, true)
show tensor_to_list(tensor_grad(tensor_max(p, 1), p))
set q to tensor([[2, 2, 1]], null, null, true)
show tensor_to_list(tensor_grad(tensor_max(q, 1), q))
set g to tensor([[1, 2], [3, 4]], null, null, true)
show tensor_to_list(tensor_grad(tensor_sum(tensor_gather(g, [1, 1])), g))
set h to tensor([[1, 2], [3, 4]], null, null, true)
show tensor_to_list(tensor_grad(tensor_sum(tensor_slice(h, 0, 1, 2)), h))
set tracked to tensor([[1, 2]], null, null, true)
show tensor_requires_grad(tensor_argmax(tracked, 1))
"#,
    )
    .unwrap();
    let mut cmd = Command::cargo_bin("cortex").unwrap();
    cmd.args(["run", file.to_str().unwrap()]);
    cmd.assert().success().stdout(predicate::eq(
        "[[-0.5, 0.5]]\n[[0.5, 0.5], [0.5, 0.5]]\n[[0.25, 0.25], [0.25, 0.25]]\n[[0.0, 1.0], [0.0, 1.0]]\n[[0.5, 0.5, 0.0]]\n[[0.0, 0.0], [2.0, 2.0]]\n[[0.0, 0.0], [1.0, 1.0]]\nfalse\n",
    ));
}

#[test]
fn tensor_reductions_reject_invalid_arguments() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("kernel_errors.cortex");
    std::fs::write(
        &file,
        r#"set x to tensor([[1, 2], [3, 4]])
try { tensor_mean(x, 5) } catch e { show error_code(e) }
try { tensor_max(x, 5) } catch e { show error_code(e) }
try { tensor_argmax(x, 5) } catch e { show error_code(e) }
try { tensor_softmax(x, 5) } catch e { show error_code(e) }
try { tensor_softmax(x) } catch e { show error_code(e) }
try { tensor_slice(x, 5, 0, 1) } catch e { show error_code(e) }
try { tensor_slice(x, 0, 0.5, 1) } catch e { show error_code(e) }
try { tensor_gather(x, 2) } catch e { show error_code(e) }
try { tensor_gather(x, [1.5]) } catch e { show error_code(e) }
try { tensor_gather(x, [-1]) } catch e { show error_code(e) }
try { tensor_gather(x, [3]) } catch e { show error_code(e) }
set empty to tensor([], [0, 2])
try { tensor_mean(empty) } catch e { show error_code(e) }
try { tensor_mean(empty, 0) } catch e { show error_code(e) }
try { tensor_max(empty, 0) } catch e { show error_code(e) }
try { tensor_argmax(empty, 0) } catch e { show error_code(e) }
try { tensor_argmax(empty) } catch e { show error_code(e) }
"#,
    )
    .unwrap();
    let mut cmd = Command::cargo_bin("cortex").unwrap();
    cmd.args(["run", file.to_str().unwrap()]);
    cmd.assert()
        .success()
        .stdout(predicate::eq("CTX302\n".repeat(16)));
}
