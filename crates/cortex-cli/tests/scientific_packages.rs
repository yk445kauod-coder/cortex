use std::path::PathBuf;

use assert_cmd::Command;
use tempfile::{TempDir, tempdir};

const PACKAGES: [&str; 7] = [
    "echo",
    "hpc",
    "impulse",
    "mathx",
    "nova",
    "reagent",
    "robot_kinematics",
];

fn project_with_scientific_packages() -> (TempDir, PathBuf) {
    let dir = tempdir().unwrap();
    Command::cargo_bin("cortex")
        .unwrap()
        .current_dir(dir.path())
        .args(["new", "app"])
        .assert()
        .success();
    let project = dir.path().join("app");
    for package in PACKAGES {
        Command::cargo_bin("cortex")
            .unwrap()
            .current_dir(&project)
            .args(["pkg", "install", package])
            .assert()
            .success();
    }
    (dir, project)
}

fn use_lines() -> String {
    PACKAGES
        .iter()
        .map(|package| format!("use {package}\n"))
        .collect()
}

fn run(project: &PathBuf, source: &str) -> String {
    std::fs::write(project.join("main.cortex"), source).unwrap();
    let output = Command::cargo_bin("cortex")
        .unwrap()
        .current_dir(project)
        .args(["run", "main.cortex"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn scientific_packages_reject_degenerate_input_with_typed_errors() {
    let cases = [
        ("max_of: values must not be empty", "max_of([])"),
        (
            "echo_envelope: attack must be positive",
            "echo_envelope(0, 0, 0, 0, 0, 0)",
        ),
        (
            "echo_envelope: decay must be positive",
            "echo_envelope(0, 1, 0, 0.5, 1, 4)",
        ),
        (
            "echo_envelope: release must be positive",
            "echo_envelope(0, 1, 1, 0.5, 0, 4)",
        ),
        (
            "echo_envelope: duration must be positive",
            "echo_envelope(0, 1, 1, 0.5, 1, 0)",
        ),
        ("hpc_rank: size must be positive", "hpc_rank(0, 0)"),
        ("hpc_rank: size must be positive", "hpc_rank(3, 0 - 2)"),
        (
            "impulse_escape_velocity: radius must be positive",
            "impulse_escape_velocity(0, 0)",
        ),
        (
            "impulse_escape_velocity: radius must be positive",
            "impulse_escape_velocity(5.972e24, 0 - 1)",
        ),
        (
            "nova_escape_velocity: radius must be positive",
            "nova_escape_velocity(0, 0)",
        ),
        (
            "reagent_ideal_gas: volume must be positive",
            "reagent_ideal_gas(0, 0, 0)",
        ),
        (
            "reagent_ideal_gas: temperature must be positive",
            "reagent_ideal_gas(1, 22.4, 0)",
        ),
        (
            "robot_kinematics_wheel_turns: radius must be positive",
            "robot_kinematics_wheel_turns(0, 0)",
        ),
        (
            "robot_kinematics_ticks_to_distance: per_rev must be positive",
            "robot_kinematics_ticks_to_distance(0, 0, 0)",
        ),
        (
            "robot_kinematics_distance_to_ticks: radius must be positive",
            "robot_kinematics_distance_to_ticks(0, 0, 0)",
        ),
    ];
    let (_dir, project) = project_with_scientific_packages();
    let mut source = use_lines();
    for (index, (_, expression)) in cases.iter().enumerate() {
        source.push_str(&format!(
            "try {{\n  show {expression}\n}} catch e {{\n  show \"{index}\\t\" + error_code(e) + \"\\t\" + error_message(e)\n}}\n"
        ));
    }
    let stdout = run(&project, &source);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines.len(),
        cases.len(),
        "expected one result line per case, got:\n{stdout}"
    );
    for (index, ((message, expression), line)) in cases.iter().zip(&lines).enumerate() {
        assert_eq!(
            *line,
            format!("{index}\tCTX307\t{message}"),
            "{expression} should raise a typed error"
        );
    }
}

#[test]
fn scientific_packages_keep_valid_results() {
    let cases = [
        ("max_of([3, 1, 2])", "3"),
        ("max_of([0 - 5])", "-5"),
        ("echo_envelope(0.5, 1, 1, 0.5, 1, 4)", "0.5"),
        ("echo_envelope(3, 1, 1, 0.5, 1, 4)", "0.5"),
        ("hpc_rank(7, 4)", "3"),
        ("hpc_rank(0 - 1, 4)", "3"),
        ("impulse_escape_velocity(0, 1)", "0"),
        ("nova_escape_velocity(0, 1)", "0"),
        ("reagent_ideal_gas(0, 1, 1)", "0"),
        ("robot_kinematics_wheel_turns(6.283185307179586, 1)", "1"),
        (
            "robot_kinematics_ticks_to_distance(100, 100, 0.5)",
            "3.141592653589793",
        ),
        (
            "robot_kinematics_distance_to_ticks(6.283185307179586, 100, 1)",
            "100",
        ),
    ];
    let (_dir, project) = project_with_scientific_packages();
    let mut source = use_lines();
    for (expression, _) in cases {
        source.push_str(&format!("show {expression}\n"));
    }
    let stdout = run(&project, &source);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), cases.len(), "got:\n{stdout}");
    for ((expression, expected), actual) in cases.iter().zip(&lines) {
        if let (Ok(actual_number), Ok(expected_number)) =
            (actual.parse::<f64>(), expected.parse::<f64>())
        {
            assert!(
                (actual_number - expected_number).abs() < 1e-6,
                "{expression} expected {expected}, got {actual}"
            );
        } else {
            assert_eq!(actual, expected, "{expression}");
        }
    }
}
