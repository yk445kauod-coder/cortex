use std::path::PathBuf;

use assert_cmd::Command;
use tempfile::{TempDir, tempdir};

fn project_with_ai_packages() -> (TempDir, PathBuf) {
    let dir = tempdir().unwrap();
    Command::cargo_bin("cortex")
        .unwrap()
        .current_dir(dir.path())
        .args(["new", "app"])
        .assert()
        .success();
    let project = dir.path().join("app");
    for package in ["ai_knn", "ai_metrics"] {
        Command::cargo_bin("cortex")
            .unwrap()
            .current_dir(&project)
            .args(["pkg", "install", package])
            .assert()
            .success();
    }
    (dir, project)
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
fn ai_packages_reject_bad_input_with_typed_errors() {
    let cases = [
        (
            "ai_knn_euclidean: vectors must have the same length",
            "ai_knn_euclidean([1, 2], [1])",
        ),
        (
            "ai_knn_manhattan: vectors must have the same length",
            "ai_knn_manhattan([1, 2], [1])",
        ),
        ("ai_knn_vote: labels must not be empty", "ai_knn_vote([])"),
        (
            "ai_knn_nearest: training data must not be empty",
            "ai_knn_nearest([], [], [1])",
        ),
        (
            "ai_knn_nearest: train_x and train_y must have the same length",
            "ai_knn_nearest([[0, 0]], [], [1, 1])",
        ),
        (
            "ai_knn_nearest: query must not be empty",
            "ai_knn_nearest([[0, 0]], [\"a\"], [])",
        ),
        (
            "ai_knn_classify: training data must not be empty",
            "ai_knn_classify([], [], [1], 1)",
        ),
        (
            "ai_knn_classify: train_x and train_y must have the same length",
            "ai_knn_classify([[0, 0]], [], [1, 1], 1)",
        ),
        (
            "ai_knn_classify: k must be a positive integer",
            "ai_knn_classify([[0, 0]], [\"a\"], [1, 1], 0)",
        ),
        (
            "ai_knn_accuracy: training data must not be empty",
            "ai_knn_accuracy([], [], [[0, 0]], [\"a\"], 1)",
        ),
        (
            "ai_knn_accuracy: test_x and test_y must have the same length",
            "ai_knn_accuracy([[0, 0]], [\"a\"], [[0, 0]], [], 1)",
        ),
        (
            "ai_knn_accuracy: k must be a positive integer",
            "ai_knn_accuracy([[0, 0]], [\"a\"], [[0, 0]], [\"a\"], -1)",
        ),
        (
            "ai_metrics_accuracy: predicted and actual must not be empty",
            "ai_metrics_accuracy([], [])",
        ),
        (
            "ai_metrics_accuracy: predicted and actual must have the same length",
            "ai_metrics_accuracy([1], [1, 2])",
        ),
        (
            "ai_metrics_confusion: predicted and actual must not be empty",
            "ai_metrics_confusion([], [], 1)",
        ),
        (
            "ai_metrics_confusion: predicted and actual must have the same length",
            "ai_metrics_confusion([1], [1, 2], 1)",
        ),
        (
            "ai_metrics_precision: predicted and actual must not be empty",
            "ai_metrics_precision([], [], 1)",
        ),
        (
            "ai_metrics_recall: predicted and actual must have the same length",
            "ai_metrics_recall([1], [1, 2], 1)",
        ),
        (
            "ai_metrics_f1: predicted and actual must not be empty",
            "ai_metrics_f1([], [], 1)",
        ),
        (
            "ai_metrics_mse: predicted and actual must not be empty",
            "ai_metrics_mse([], [])",
        ),
        (
            "ai_metrics_mse: predicted and actual must have the same length",
            "ai_metrics_mse([1], [1, 2])",
        ),
        (
            "ai_metrics_mae: predicted and actual must not be empty",
            "ai_metrics_mae([], [])",
        ),
        (
            "ai_metrics_rmse: predicted and actual must not be empty",
            "ai_metrics_rmse([], [])",
        ),
        (
            "ai_metrics_r2: predicted and actual must not be empty",
            "ai_metrics_r2([], [])",
        ),
        (
            "ai_metrics_r2: predicted and actual must have the same length",
            "ai_metrics_r2([1], [1, 2])",
        ),
    ];
    let (_dir, project) = project_with_ai_packages();
    let mut source = String::from("use ai_knn\nuse ai_metrics\n");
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
fn ai_packages_keep_valid_results() {
    let cases = [
        ("ai_knn_euclidean([0, 0], [3, 4])", "5"),
        ("ai_knn_manhattan([0, 0], [3, 4])", "7"),
        ("ai_knn_vote([\"a\", \"b\", \"a\"])", "a"),
        (
            "ai_knn_nearest([[0, 0], [10, 10]], [\"near\", \"far\"], [1, 1])",
            "near",
        ),
        (
            "ai_knn_classify([[0, 0], [10, 10]], [\"near\", \"far\"], [1, 1], 1)",
            "near",
        ),
        (
            "ai_knn_accuracy([[0, 0], [10, 10]], [\"near\", \"far\"], [[0, 1], [9, 9]], [\"near\", \"far\"], 1)",
            "1",
        ),
        (
            "ai_metrics_accuracy([1, 0, 1], [1, 0, 0])",
            "0.6666666666666666",
        ),
        ("ai_metrics_mse([1, 2], [1, 4])", "2"),
        ("ai_metrics_mae([1, 2], [1, 4])", "1"),
        ("ai_metrics_rmse([1, 2], [1, 4])", "1.4142135623730951"),
        ("ai_metrics_r2([1, 2, 3], [1, 2, 3])", "1"),
        ("ai_metrics_precision([1, 0, 1], [1, 0, 0], 1)", "0.5"),
        ("ai_metrics_recall([1, 0, 1], [1, 0, 0], 1)", "1"),
        (
            "ai_metrics_f1([1, 0, 1], [1, 0, 0], 1)",
            "0.6666666666666666",
        ),
        (
            "ai_metrics_confusion([1, 0, 1], [1, 0, 0], 1)",
            "{\"tp\": 1, \"fp\": 1, \"tn\": 1, \"fneg\": 0}",
        ),
    ];
    let (_dir, project) = project_with_ai_packages();
    let mut source = String::from("use ai_knn\nuse ai_metrics\n");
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
