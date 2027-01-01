use assert_cmd::Command;
use std::path::{Path, PathBuf};

fn project() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    Command::cargo_bin("cortex")
        .unwrap()
        .current_dir(dir.path())
        .args(["new", "app"])
        .assert()
        .success();
    let project = dir.path().join("app");
    Command::cargo_bin("cortex")
        .unwrap()
        .current_dir(&project)
        .args(["pkg", "install", "harness"])
        .assert()
        .success();
    (dir, project)
}

fn run(project: &Path, source: &str) -> std::process::Output {
    std::fs::write(project.join("main.cortex"), source).unwrap();
    Command::cargo_bin("cortex")
        .unwrap()
        .current_dir(project)
        .args(["run", "main.cortex"])
        .output()
        .unwrap()
}

fn assert_guard(output: &std::process::Output, prefix: &str, case: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "{case} should have failed, stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        stderr.contains("CTX307"),
        "{case} expected CTX307, got: {stderr}"
    );
    assert!(
        stderr.contains(prefix),
        "{case} expected error starting '{prefix}', got: {stderr}"
    );
}

#[test]
fn harness_subagent_dir_rejects_unsafe_ids() {
    for id in ["../pwn", "/abs", "", "../../../../pwn"] {
        let (dir, project) = project();
        let output = run(
            &project,
            &format!("use harness\nharness_subagent_dir(\".\", \"{id}\")\n"),
        );
        assert_guard(&output, "harness_subagent_dir:", id);
        assert!(!dir.path().join("pwn").exists(), "{id}: escaped root");
        assert!(!project.join("pwn").exists(), "{id}: escaped project");
        assert!(
            !project.join(".cortex/harness/pwn").exists(),
            "{id}: escaped harness root"
        );
    }
}

#[test]
fn harness_walk_rejects_unsafe_relative_paths() {
    let cases = [
        ("../", "../"),
        ("/abs", "/abs"),
        ("a/../../b", "a/../../b"),
        ("a/./b", "a/./b"),
        ("..", ".."),
        ("a//b", "a//b"),
        ("a\\\\b", "a\\b"),
        ("a\\0b", "a<NUL>b"),
    ];
    for (literal, label) in cases {
        let (_dir, project) = project();
        let output = run(
            &project,
            &format!("use harness\nharness_walk(\".\", \"{literal}\", {{}})\n"),
        );
        assert_guard(&output, "harness_walk:", label);
    }
}

#[test]
fn harness_walk_and_subagent_dir_accept_safe_paths() {
    let (_dir, project) = project();
    let output = run(
        &project,
        r#"use harness
set root to "."
make_dir_all(root + "/sub/deep")
write_file(root + "/sub/deep/one.txt", "x")
write_file(root + "/sub/two.txt", "y")
make_dir_all(root + "/sub/dir with space/naïve")
write_file(root + "/sub/dir with space/naïve/three.txt", "z")
show len(harness_walk(root, "sub", {}))
show len(harness_walk(root, "sub/dir with space", {}))
show has_key(harness_walk(root, "", {}), "sub/dir with space/naïve/three.txt")
show harness_subagent_dir(root, "agent-1")
"#,
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.starts_with("3\n1\ntrue\n"), "stdout: {stdout}");
    assert!(
        stdout.contains(".cortex/harness/subagents/agent-1"),
        "stdout: {stdout}"
    );
}

#[test]
fn harness_package_exports_no_unchecked_walk_helper() {
    let (_dir, project) = project();
    let output = run(
        &project,
        "use harness\nshow harness_walk_into(\".\", \"../\", {})\n",
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "harness_walk_into must not be callable: stdout {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        stderr.contains("harness_walk_into"),
        "expected the unresolved helper to be named, got: {stderr}"
    );
    assert!(
        output.stdout.is_empty(),
        "the unchecked walk produced a manifest: {}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[test]
fn harness_snapshot_and_rollback_still_work_with_normal_label() {
    let (_dir, project) = project();
    let output = run(
        &project,
        r#"use harness
set root to "."
write_file(root + "/a.txt", "one")
harness_snapshot(root, "s-1")
write_file(root + "/a.txt", "two")
harness_rollback(root, "s-1")
show read_file(root + "/a.txt")
show harness_snapshot_load(root, "s-1")["label"]
"#,
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "one\ns-1\n",
        "unexpected stdout"
    );
}

#[test]
fn harness_rollback_rejects_tampered_manifest_keys() {
    let (dir, project) = project();
    let output = run(
        &project,
        "use harness\nset root to \".\"\nwrite_file(root + \"/notes.txt\", \"one\")\nharness_snapshot(root, \"before\")\n",
    );
    assert!(
        output.status.success(),
        "snapshot failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest = project.join(".cortex/harness/snapshots/before/manifest.json");
    std::fs::write(
        &manifest,
        r#"{"label":"before","created":0,"files":{"notes.txt":"00","../escape.txt":"11"}}"#,
    )
    .unwrap();
    let output = run(
        &project,
        "use harness\nharness_rollback(\".\", \"before\")\n",
    );
    assert_guard(&output, "harness_walk:", "tampered manifest");
    assert!(
        !dir.path().join("escape.txt").exists(),
        "tampered manifest escaped root"
    );
}
