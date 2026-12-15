## Summary

<!-- What changes and why. Link the issue if there is one. -->

## Type of change

- [ ] Bug fix
- [ ] Feature or improvement
- [ ] Performance (say which platform and attach before/after numbers: `tools/bench_cpu_tts.py` on desktop, the sample apps' timing output on Android/iOS; see CONTRIBUTING.md)
- [ ] Documentation / examples
- [ ] Build / packaging

## Testing

<!-- Which of these you ran and on what platform. -->

- [ ] `cd runtime && cargo test --release`
- [ ] `pytest bindings/python/tests` (installed wheel)
- [ ] `pytest tests/test_ref_goldens.py` with `LINNET_WEIGHTS` pointing at the `weights-v1` fp32 file and `LINNET_TOKENIZER` set (PyTorch package against `tests/goldens/ref`; skipped without the variables)
- [ ] Platform build (Android AAR / iOS xcframework / Linux C library), if the change touches a binding

## Checklist

- [ ] `tests/goldens/` is unchanged (the Rust runtime and the PyTorch package must still agree on `hello` and `meeting`; goldens are regenerated only with a weights release)
- [ ] `CHANGELOG.md` has an entry under "Unreleased" for user-visible changes
- [ ] Public API changes are reflected in the README and the binding READMEs
- [ ] Commits are signed off (`git commit -s`, see CONTRIBUTING.md)
