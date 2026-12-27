use assert_cmd::Command;
use predicates::prelude::*;

fn run_source(source: &str) -> assert_cmd::assert::Assert {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("case.cortex");
    std::fs::write(&file, source).unwrap();
    Command::cargo_bin("cortex")
        .unwrap()
        .args(["run", file.to_str().unwrap()])
        .assert()
}

#[test]
fn finally_runs_after_normal_completion_and_catch() {
    run_source(
        "try {\n  show \"body\"\n} catch e {\n  show \"caught\"\n} finally {\n  show \"cleanup\"\n}\n",
    )
    .success()
    .stdout("body\ncleanup\n");
}

#[test]
fn finally_runs_without_catch_and_after_a_caught_error() {
    run_source(
        "try {\n  show 1 / 0\n} catch e {\n  show error_code(e)\n} finally {\n  show \"cleanup\"\n}\nshow \"done\"\n",
    )
    .success()
    .stdout("CTX301\ncleanup\ndone\n");
}

#[test]
fn try_finally_without_catch_propagates_the_error() {
    run_source("try {\n  show 1 / 0\n} finally {\n  show \"cleanup\"\n}\n")
        .failure()
        .stdout("cleanup\n")
        .stderr(predicate::str::contains("error[CTX301]: division by zero"));
}

#[test]
fn finally_runs_before_reraising_from_catch() {
    run_source(
        "try {\n  show 1 / 0\n} catch e {\n  throw e\n} finally {\n  show \"cleanup\"\n}\nshow \"unreachable\"\n",
    )
    .failure()
    .stdout("cleanup\n")
    .stderr(predicate::str::contains("error[CTX301]: division by zero"));
}

#[test]
fn reraise_preserves_code_kind_and_payload() {
    run_source(
        "try {\n  try {\n    char_at(\"abc\", 99)\n  } catch inner {\n    throw inner\n  }\n} catch outer {\n  show error_code(outer)\n  show error_kind(outer)\n}\n",
    )
    .success()
    .stdout("CTX304\nIndexError\n");
}

#[test]
fn error_kind_separates_value_and_type_errors() {
    run_source(
        "try {\n  show \"a\" + 1\n} catch e {\n  show error_kind(e)\n}\ntry {\n  show 1 / 0\n} catch e {\n  show error_kind(e)\n}\n",
    )
    .success()
    .stdout("TypeError\nValueError\n");
}

#[test]
fn runtime_error_data_is_available_to_catch() {
    run_source(
        "try {\n  char_at(\"abc\", 99)\n} catch IndexError e {\n  show type(e)\n  show error_code(e)\n  show error_kind(e)\n  show error_data(e)[\"index\"]\n  show error_data(e)[\"length\"]\n}\n",
    )
    .success()
    .stdout("dict\nCTX304\nIndexError\n99\n3\n");
}

#[test]
fn runtime_error_data_survives_an_inner_finally() {
    run_source(
        "try {\n  try {\n    char_at(\"abc\", 99)\n  } finally {\n    show \"cleanup\"\n  }\n} catch e {\n  show error_data(e)[\"length\"]\n}\n",
    )
    .success()
    .stdout("cleanup\n3\n");
}

#[test]
fn reraise_preserves_runtime_error_data() {
    run_source(
        "try {\n  try {\n    char_at(\"abc\", 99)\n  } catch inner {\n    throw inner\n  }\n} catch outer {\n  show error_data(outer)[\"index\"]\n}\n",
    )
    .success()
    .stdout("99\n");
}

#[test]
fn thrown_dict_keeps_code_kind_and_data() {
    run_source(
        "try {\n  throw {\"code\": \"CTX304\", \"message\": \"missing row\", \"data\": [4, 2]}\n} catch e {\n  show error_code(e)\n  show error_kind(e)\n  show error_data(e)\n}\n",
    )
    .success()
    .stdout("CTX304\nIndexError\n[4, 2]\n");
}

#[test]
fn finally_still_requires_catch_or_finally() {
    run_source("try {\n  show 1\n}\n")
        .failure()
        .stderr(predicate::str::contains("CTX002"));
}

#[test]
fn finally_runs_before_return() {
    run_source(
        "func f() {\n  try {\n    return 1\n  } finally {\n    show \"cleanup\"\n  }\n  return 99\n}\nshow f()\n",
    )
    .success()
    .stdout("cleanup\n1\n");
}

#[test]
fn finally_runs_on_break_and_continue() {
    run_source(
        "set i to 0\nwhile i < 3 {\n  set i to i + 1\n  try {\n    if i == 2 { continue }\n    show \"body \" + str(i)\n  } finally {\n    show \"cleanup \" + str(i)\n  }\n}\n",
    )
    .success()
    .stdout("body 1\ncleanup 1\ncleanup 2\nbody 3\ncleanup 3\n");
}

#[test]
fn finally_runs_before_return_from_catch() {
    run_source(
        "func g() {\n  try {\n    show 1 / 0\n  } catch e {\n    return 5\n  } finally {\n    show \"cg\"\n  }\n}\nshow g()\n",
    )
    .success()
    .stdout("cg\n5\n");
}

#[test]
fn nested_finally_runs_innermost_first() {
    run_source(
        "func h() {\n  try {\n    try {\n      return 7\n    } finally {\n      show \"inner\"\n    }\n  } finally {\n    show \"outer\"\n  }\n}\nshow h()\n",
    )
    .success()
    .stdout("inner\nouter\n7\n");
}

#[test]
fn error_in_finally_is_not_caught_by_its_own_catch() {
    run_source(
        "func k() {\n  try {\n    return 1\n  } catch e {\n    show \"caught\"\n  } finally {\n    show 1 / 0\n  }\n}\nshow k()\n",
    )
    .failure()
    .stdout("")
    .stderr(predicate::str::contains("error[CTX301]: division by zero"));
}

#[test]
fn else_runs_only_when_no_error_was_caught() {
    run_source(
        "try {\n  show \"ok\"\n} catch e {\n  show \"caught\"\n} else {\n  show \"else\"\n}\ntry {\n  show 1 / 0\n} catch e {\n  show \"caught2\"\n} else {\n  show \"never\"\n}\n",
    )
    .success()
    .stdout("ok\nelse\ncaught2\n");
}

#[test]
fn else_runs_before_finally() {
    run_source(
        "try {\n  show \"ok\"\n} catch e {\n  show \"caught\"\n} else {\n  show \"else\"\n} finally {\n  show \"fin\"\n}\n",
    )
    .success()
    .stdout("ok\nelse\nfin\n");
}

#[test]
fn raise_from_attaches_a_cause() {
    run_source(
        "try {\n  try {\n    show 1 / 0\n  } catch e {\n    throw \"wrapper\" from e\n  }\n} catch outer {\n  show error_message(outer)\n  show error_kind(error_cause(outer))\n  show error_message(error_cause(outer))\n}\n",
    )
    .success()
    .stdout("wrapper\nValueError\ndivision by zero\n");
}

#[test]
fn thrown_exit_code_string_cannot_stop_the_process() {
    run_source(
        "try {\n  throw \"CTX000:42\"\n} catch e {\n  show error_code(e)\n}\nshow \"after\"\n",
    )
    .success()
    .stdout("CTX307\nafter\n");
}

#[test]
fn thrown_exit_code_dict_cannot_stop_the_process() {
    run_source(
        "try {\n  throw {\"code\": \"CTX000\", \"message\": \"0\"}\n} catch e {\n  show error_code(e)\n}\nshow \"after\"\n",
    )
    .success()
    .stdout("CTX307\nafter\n");
}

#[test]
fn uncaught_thrown_exit_code_exits_with_one() {
    run_source("throw \"CTX000:42\"\n")
        .failure()
        .code(1)
        .stderr(predicate::str::contains("error[CTX307]"));
}

#[test]
fn test_command_does_not_pass_a_thrown_exit_code() {
    let dir = tempfile::tempdir().unwrap();
    let tests = dir.path().join("tests");
    std::fs::create_dir(&tests).unwrap();
    std::fs::write(tests.join("forged.cortex"), "throw \"CTX000:0\"\n").unwrap();
    Command::cargo_bin("cortex")
        .unwrap()
        .current_dir(dir.path())
        .arg("test")
        .assert()
        .failure();
}

#[test]
fn typed_catch_binds_only_its_kind() {
    run_source(
        "try {\n  show 1 / 0\n} catch ValueError e {\n  show error_code(e)\n  show error_kind(e)\n}\n",
    )
    .success()
    .stdout("CTX301\nValueError\n");
}

#[test]
fn typed_catch_mismatch_propagates_to_an_outer_handler() {
    run_source(
        "try {\n  try {\n    show \"a\" + 1\n  } catch ValueError e {\n    show \"wrong\"\n  }\n} catch TypeError e {\n  show \"outer \" + error_code(e)\n}\n",
    )
    .success()
    .stdout("outer CTX302\n");
}

#[test]
fn typed_catch_matches_a_thrown_dict_kind() {
    run_source(
        "try {\n  throw {\"kind\": \"ValueError\", \"message\": \"m\", \"code\": \"CTX301\"}\n} catch ValueError e {\n  show \"dict\"\n}\n",
    )
    .success()
    .stdout("dict\n");
}

#[test]
fn user_error_class_is_caught_by_its_builtin_base() {
    run_source(
        "class MyError inherit ValueError {\n  func init m {\n    me.message = m\n    me.data = [4, 2]\n  }\n}\ntry {\n  throw MyError(\"boom\")\n} catch ValueError e {\n  show error_kind(e)\n  show error_message(e)\n  show error_data(e)\n}\n",
    )
    .success()
    .stdout("ValueError\nboom\n[4, 2]\n");
}

#[test]
fn user_error_class_is_caught_by_an_ancestor_class() {
    run_source(
        "class Base inherit Error {\n}\nclass Child inherit Base {\n}\ntry {\n  throw Child()\n} catch Base e {\n  show \"base\"\n}\n",
    )
    .success()
    .stdout("base\n");
}

#[test]
fn reraised_error_object_keeps_its_class() {
    run_source(
        "class MyError inherit ValueError {\n}\ntry {\n  try {\n    throw MyError()\n  } catch Error e {\n    throw e\n  }\n} catch MyError e {\n  show \"still MyError\"\n}\n",
    )
    .success()
    .stdout("still MyError\n");
}

#[test]
fn typed_catch_mismatch_still_runs_finally() {
    run_source(
        "try {\n  show \"a\" + 1\n} catch ValueError e {\n  show \"wrong\"\n} else {\n  show \"else\"\n} finally {\n  show \"cleanup\"\n}\n",
    )
    .failure()
    .stdout("cleanup\n")
    .stderr(predicate::str::contains("error[CTX302]"));
}

#[test]
fn typed_catch_rejects_an_unknown_error_class() {
    run_source("try {\n  show 1\n} catch Nope e {\n  show \"x\"\n}\n")
        .failure()
        .stderr(predicate::str::contains("CTX003"));
}

#[test]
fn bare_typed_catch_accepts_a_builtin_class() {
    run_source(
        "try {\n  throw ValueError(\"bare\")\n} catch ValueError {\n  show \"bare builtin\"\n}\n",
    )
    .success()
    .stdout("bare builtin\n");
}

#[test]
fn bare_typed_catch_accepts_a_user_class() {
    run_source(
        "class MyError inherit ValueError {\n}\ntry {\n  throw MyError()\n} catch MyError {\n  show \"bare user\"\n}\n",
    )
    .success()
    .stdout("bare user\n");
}

#[test]
fn a_non_class_global_as_a_kind_compiles_and_then_mismatches() {
    run_source("set Nope to 5\ntry {\n  show 1 / 0\n} catch Nope e {\n  show \"wrong\"\n}\n")
        .failure()
        .stderr(
            predicate::str::contains("error[CTX301]").and(predicate::str::contains("CTX003").not()),
        );
}

#[test]
fn builtin_error_class_cache_survives_gc_between_catches() {
    run_source(
        "try {\n  throw ValueError(\"first\")\n} catch {\n  show \"first\"\n}\nset junk to []\nrepeat 5000 times {\n  set junk to [1, 2, 3]\n}\ntry {\n  throw ValueError(\"second\")\n} catch ValueError e {\n  show error_message(e)\n}\n",
    )
    .success()
    .stdout("first\nsecond\n");
}
