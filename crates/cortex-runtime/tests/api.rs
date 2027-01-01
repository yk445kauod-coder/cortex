use cortex_runtime::{
    CallArg, ReplSession, RunOptions, compile_source, run_module, run_module_capture,
    run_module_stdin, run_module_stdin_with, run_module_with_host, run_source, run_source_capture,
    run_source_repl, run_source_stdin, run_source_stdin_with, run_source_with_host,
};
use cortex_vm::Host;

struct NullHost;

impl Host for NullHost {
    fn write(&mut self, _text: &str) {}
    fn read_line(&mut self, _prompt: &str) -> Option<String> {
        None
    }
}

#[test]
fn every_public_run_entry_point_agrees() {
    let source = "show 2 + 2\n";
    let options = RunOptions::default();

    assert_eq!(run_source(source, "main").unwrap().output, "4\n");
    assert_eq!(run_source_capture(source, "main").unwrap().output, "4\n");
    assert_eq!(run_source_stdin(source, "main").unwrap().output, "4\n");
    assert_eq!(
        run_source_stdin_with(source, "main", options.clone())
            .unwrap()
            .output,
        "4\n"
    );

    let module = compile_source(source, "main").unwrap();
    assert_eq!(run_module(module.clone()).unwrap().output, "4\n");
    assert_eq!(run_module_capture(module.clone()).unwrap().output, "4\n");
    assert_eq!(run_module_stdin(module.clone()).unwrap().output, "4\n");
    assert_eq!(
        run_module_stdin_with(module.clone(), options.clone())
            .unwrap()
            .output,
        "4\n"
    );
    assert!(run_source_with_host(source, "main", Box::new(NullHost), options.clone()).is_ok());
    assert!(run_module_with_host(module, Box::new(NullHost), options).is_ok());
}

#[test]
fn repl_session_keeps_heap_limit_and_reports_values_and_errors() {
    let options = RunOptions {
        max_heap_bytes: 64 * 1024,
        ..RunOptions::default()
    };
    let mut session = ReplSession::with_options("<repl>", options);

    let result = session.eval("1 + 1", "<repl>").unwrap();
    assert_eq!(result.value.as_deref(), Some("2"));

    let failure = session
        .eval("set s to \"x\" * 100000", "<repl>")
        .unwrap_err();
    assert!(failure.diagnostics.iter().any(|d| d.code == "CTX310"));

    session.clear();
    assert_eq!(session.eval("show 3", "<repl>").unwrap().output, "3\n");

    assert!(run_source_repl("1 + 2", "<repl>").unwrap().value.is_some());
}

#[test]
fn repl_session_calls_a_function_with_primitive_arguments() {
    let mut session = ReplSession::new("<repl>");
    session
        .eval("func add(a, b) {\n  return a + b\n}", "<repl>")
        .unwrap();

    let result = session
        .call("add", &[CallArg::Int(2), CallArg::Int(3)])
        .unwrap();
    assert_eq!(result.value.as_deref(), Some("5"));
    assert_eq!(result.output, "");

    // Definitions persist, so the same function is callable again.
    let result = session
        .call("add", &[CallArg::Float(1.5), CallArg::Int(2)])
        .unwrap();
    assert_eq!(result.value.as_deref(), Some("3.5"));

    // Arguments are values, not source: a string is a string, not an expression.
    session
        .eval("func echo(text) {\n  return \"got \" + text\n}", "<repl>")
        .unwrap();
    let result = session
        .call("echo", &[CallArg::String("1 + 1".to_string())])
        .unwrap();
    assert_eq!(result.value.as_deref(), Some("got 1 + 1"));

    let result = session.call("echo", &[CallArg::Null]).unwrap_err();
    assert!(
        result.diagnostics.iter().any(|d| d.code.starts_with("CTX")),
        "a type error needs a diagnostic: {:?}",
        result.diagnostics
    );
    assert!(!result.diagnostics[0].message_en.is_empty());
}

#[test]
fn repl_session_runs_compiled_bytecode_and_replaces_its_definitions() {
    let source = "func add(a, b) {\n  return a + b\n}\nshow add(2, 3)\n";
    let module = compile_source(source, "bytecode").unwrap();
    let bytes = cortex_bytecode::serialize(&module);

    let mut session = ReplSession::new("<repl>");
    session.eval("set stale to 1", "<repl>").unwrap();

    let result = session.eval_bytecode(&bytes).unwrap();
    assert_eq!(result.output, "5\n");
    assert_eq!(result.value, None);

    // Bytecode replaces the session instead of merging into it.
    assert!(session.eval("show stale", "<repl>").is_err());

    // Top-level functions are back in the name table, so hosts can call them.
    let result = session
        .call("add", &[CallArg::Int(40), CallArg::Int(2)])
        .unwrap();
    assert_eq!(result.value.as_deref(), Some("42"));
}

#[test]
fn repl_session_rejects_broken_bytecode_and_stays_usable() {
    let module = compile_source("show 2 + 2\n", "bytecode").unwrap();
    let bytes = cortex_bytecode::serialize(&module);

    let mut session = ReplSession::new("<repl>");

    let truncated = &bytes[..bytes.len() - 4];
    let failure = session.eval_bytecode(truncated).unwrap_err();
    assert_eq!(failure.diagnostics[0].code, "CTX204");
    assert!(failure.output.is_empty());

    // A container that deserializes but fails verification is a diagnostic too.
    let mut broken = module.clone();
    broken.functions[0].code.clear();
    broken.functions[0].lines.clear();
    let failure = session
        .eval_bytecode(&cortex_bytecode::serialize(&broken))
        .unwrap_err();
    assert_eq!(failure.diagnostics[0].code, "CTX204");

    assert_eq!(session.eval("show 2 + 2", "<repl>").unwrap().output, "4\n");
}

#[test]
fn repl_session_call_reports_unknown_functions_and_keeps_the_session_usable() {
    let mut session = ReplSession::new("<repl>");
    let failure = session.call("missing_function", &[]).unwrap_err();
    assert_eq!(failure.diagnostics.len(), 1);
    assert_eq!(failure.diagnostics[0].code, "CTX003");
    assert!(
        failure.diagnostics[0]
            .message_en
            .contains("missing_function"),
        "the message should name the function: {}",
        failure.diagnostics[0].message_en
    );

    // A failed call leaves no frames behind, so the next eval still runs.
    assert_eq!(session.eval("show 2 + 2", "<repl>").unwrap().output, "4\n");
}
