use std::path::PathBuf;

use assert_cmd::Command;
use tempfile::{TempDir, tempdir};

const PACKAGES: [&str; 5] = ["cadenza", "cache", "kairos", "prism", "system_path"];

fn project_with_data_packages() -> (TempDir, PathBuf) {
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

fn assert_lines(cases: &[(&str, &str)], stdout: &str) {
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

#[test]
fn data_packages_reject_invalid_input_with_typed_errors() {
    let cases = [
        (
            r##"prism_parse: expected 3 or 6 hex digits, got """##,
            r##"prism_parse("")"##,
        ),
        (
            r##"prism_parse: expected 3 or 6 hex digits, got "12""##,
            r##"prism_parse("#12")"##,
        ),
        (
            r##"prism_parse: expected 3 or 6 hex digits, got "1234567""##,
            r##"prism_parse("#1234567")"##,
        ),
        (
            r##"prism_parse: invalid hex digit "z""##,
            r##"prism_parse("zzz")"##,
        ),
        (
            r##"prism_parse: invalid hex digit "g""##,
            r##"prism_parse("#12345g")"##,
        ),
        (
            r##"prism_parse: expected 3 or 6 hex digits, got """##,
            r##"prism_hsl("")"##,
        ),
        (
            "kairos_parse_interval: interval text must not be empty",
            r##"kairos_parse_interval("")"##,
        ),
        (
            "kairos_parse_interval: interval text must not be empty",
            r##"kairos_parse_interval("   ")"##,
        ),
        (
            r##"cadenza_scale: unknown mode "nope""##,
            r##"cadenza_scale("C4", "nope")"##,
        ),
        (
            r##"cadenza_chord: unknown quality "nope""##,
            r##"cadenza_chord("C4", "nope")"##,
        ),
    ];
    let (_dir, project) = project_with_data_packages();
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
fn data_packages_keep_valid_results() {
    let cases = [
        (r##"prism_parse("#f00")["r"]"##, "255"),
        (r##"prism_parse("#00ff00")["g"]"##, "255"),
        (r##"prism_parse("  #AbCdEf  ")["b"]"##, "239"),
        (r##"prism_parse("#abc")["r"]"##, "170"),
        (r##"prism_hsl("#ff0000")["h"]"##, "0"),
        (r##"kairos_parse_interval("2h")"##, "7200"),
        (r##"kairos_parse_interval("30m")"##, "1800"),
        (r##"kairos_parse_interval("45s")"##, "45"),
        (r##"kairos_parse_interval("1d")"##, "86400"),
        (r##"kairos_parse_interval(" 90 ")"##, "90"),
        (r##"len(cadenza_scale("C4", "major"))"##, "7"),
        (r##"len(cadenza_scale("C4", "minor"))"##, "7"),
        (r##"cadenza_scale("C4", "minor")[2]"##, "D#4"),
        (r##"cadenza_chord("C4", "major")[1]"##, "E4"),
        (r##"len(cadenza_chord("C4", "maj7"))"##, "4"),
    ];
    let (_dir, project) = project_with_data_packages();
    let mut source = use_lines();
    for (expression, _) in cases {
        source.push_str(&format!("show {expression}\n"));
    }
    let stdout = run(&project, &source);
    assert_lines(&cases, &stdout);
}

#[test]
fn cache_touch_missing_key_returns_false_without_moving_the_clock() {
    let (_dir, project) = project_with_data_packages();
    let source = format!(
        "{}set c to cache_new(3)\ncache_set(c, \"a\", 1, 0)\ncache_set(c, \"b\", 2, 0)\n\
         show str(cache_touch(c, \"missing\"))\nshow str(c[\"clock\"])\nshow str(c[\"order\"])\n\
         show str(cache_touch(c, \"a\"))\nshow str(c[\"clock\"])\nshow str(c[\"order\"])\n\
         show str(cache_size(c))\n",
        use_lines()
    );
    let stdout = run(&project, &source);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines,
        [
            "false",
            "2",
            r##"["a", "b"]"##,
            "null",
            "3",
            r##"["b", "a"]"##,
            "2"
        ],
        "got:\n{stdout}"
    );
}

#[test]
fn system_path_uses_last_extension_and_normalizes_lexically() {
    let cases = [
        (r##"system_path_ext("foo.tar.gz")"##, "[.gz]"),
        (r##"system_path_ext(".bashrc")"##, "[]"),
        (r##"system_path_ext("foo.")"##, "[]"),
        (r##"system_path_ext("README")"##, "[]"),
        (r##"system_path_ext("dir/foo.tar.gz")"##, "[.gz]"),
        (r##"system_path_ext("café.tar.gz")"##, "[.gz]"),
        (r##"system_path_strip_ext("foo.tar.gz")"##, "[foo.tar]"),
        (r##"system_path_strip_ext(".bashrc")"##, "[.bashrc]"),
        (
            r##"system_path_strip_ext("dir/foo.tar.gz")"##,
            "[dir/foo.tar]",
        ),
        (r##"system_path_strip_ext("a/b/README")"##, "[a/b/README]"),
        (r##"system_path_strip_ext("dir/foo.")"##, "[dir/foo.]"),
        (r##"system_path_normalize_path("a/../b")"##, "[b]"),
        (r##"system_path_normalize_path("/a/./b/../c")"##, "[/a/c]"),
        (r##"system_path_normalize_path("a/..")"##, "[.]"),
        (r##"system_path_normalize_path("../a")"##, "[../a]"),
        (r##"system_path_normalize_path("a//b//c")"##, "[a/b/c]"),
        (r##"system_path_normalize_path("/../a")"##, "[/a]"),
        (r##"system_path_normalize_path("a/b/")"##, "[a/b]"),
    ];
    let (_dir, project) = project_with_data_packages();
    let mut source = use_lines();
    for (expression, _) in cases {
        source.push_str(&format!("show \"[\" + {expression} + \"]\"\n"));
    }
    let stdout = run(&project, &source);
    let expected: Vec<(&str, &str)> = cases.to_vec();
    assert_lines(&expected, &stdout);
}
