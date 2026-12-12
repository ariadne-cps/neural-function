# Neural Function design journal

## Scope and semantics

Neural Function depends on ANN and Function, not Symbolic or Set. The immutable snapshot's finite binary64 coefficients denote exact dyadic real numbers. Bounds use outward-rounded arithmetic; direct Taylor propagation retains input parameter dependence and remainders. ReLU uses the existing validated max enclosure, without activation branching. All five ANN activations are supported. These operations enclose the mathematical network, not the floating-point execution of an ANN backend.

## Initial extraction (P01)

Source: [Neural Set at 55cfe2e4](https://github.com/ariadne-cps/neural-set/tree/55cfe2e49876b47be785a4438f40d21df9b2f589). Preserve the bounds and direct Taylor algorithms, functional C++ tests and Python bounds tests; add Python Taylor and snapshot coverage. Constrained images and explicit branches remain in Neural Set. This transitional independent copy must not be linked simultaneously with the old evaluator definition; resolve ownership before integrating the modules.

## Future work (P02)

Native Function adapter, loading factory, shared mathematical primitives, derivatives and dispatch across numerical domains. None is claimed implemented in P01. Validation requires successful CI and semantic regression tests.


## P02a — Effective function adapter and shared affine traversal

The native representation owns an immutable snapshot shared by copied function
handles and component views. A prebuilt exact-coefficient Formula DAG supplies
the generic Function call and derivative contracts; DP bounds and direct DP
Taylor calls dispatch to the previously validated specialized evaluator.
The same affine traversal is reused by both evaluators and Formula construction,
with numerical-domain-specific callbacks preserving operation order and checks.
The public affine-neuron primitive is available to future relational adapters.
ANN loading is reused without changing the serialized format.

Global ReLU differentiation is rejected by Function's existing max derivative
policy; no artificial derivative at a kink is supplied. This first adapter
does not yet claim specialized MP evaluation, optimized CPU dispatch, local
ReLU derivatives or proven dispatch preservation through Symbolic.
Implementation and new tests must be validated by CI before acceptance.


## P02b — Shared activation policy and numerical-domain acceptance tests

`neural_activate` shares Identity, ReLU and Tanh and dispatches Sigmoid and
Softplus to explicit kernels. `neural_activate_elementary` shares their
elementary definitions for Formula and Taylor; the DP bounds evaluator
retains its native stable kernels and all finite-value checks. The affine
and activation primitives are reusable independently of Formula expansion.
The tests add affine MP point/bounds/derivative oracles, DP/MP approximate,
validated, bounds-coefficient and interval-coefficient Taylor variants,
input-remainder checks, ReLU boundary and crossing checks, and a two-layer
smooth chain rule including the second derivative. Approximate Taylor
is not treated as a rigorous enclosure; unsupported nonsmooth operations
retain the underlying Function algebra contract. No claim is made that
all nonlinear networks remain finite in every arithmetic domain.
CI validation pending; maintainer formatting remains separate.
