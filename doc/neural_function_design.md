# Neural Function design journal

## Scope and semantics

Neural Function depends on ANN and Function, not Symbolic or Set. The immutable snapshot's finite binary64 coefficients denote exact dyadic real numbers. Bounds use outward-rounded arithmetic; direct Taylor propagation retains input parameter dependence and remainders. ReLU uses the existing validated max enclosure, without activation branching. All five ANN activations are supported. These operations enclose the mathematical network, not the floating-point execution of an ANN backend.

## Initial extraction (P01)

Source: [Neural Set at 55cfe2e4](https://github.com/ariadne-cps/neural-set/tree/55cfe2e49876b47be785a4438f40d21df9b2f589). Preserve the bounds and direct Taylor algorithms, functional C++ tests and Python bounds tests; add Python Taylor and snapshot coverage. Constrained images and explicit branches remain in Neural Set. This transitional independent copy must not be linked simultaneously with the old evaluator definition; resolve ownership before integrating the modules.

## Future work (P02)

Native Function adapter, loading factory, shared mathematical primitives, derivatives and dispatch across numerical domains. None is claimed implemented in P01. Validation requires successful CI and semantic regression tests.
