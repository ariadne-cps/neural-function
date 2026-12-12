# Ariadne Neural Function

[![Format Status](https://github.com/ariadne-cps/neural-function/actions/workflows/format.yml/badge.svg)](https://github.com/ariadne-cps/neural-function/actions/workflows/format.yml)
[![macOS Status](https://github.com/ariadne-cps/neural-function/actions/workflows/macos.yml/badge.svg)](https://github.com/ariadne-cps/neural-function/actions/workflows/macos.yml)
[![Ubuntu Status](https://github.com/ariadne-cps/neural-function/actions/workflows/ubuntu.yml/badge.svg)](https://github.com/ariadne-cps/neural-function/actions/workflows/ubuntu.yml)
[![Windows Status](https://github.com/ariadne-cps/neural-function/actions/workflows/win.yml/badge.svg)](https://github.com/ariadne-cps/neural-function/actions/workflows/win.yml)
[![Sanitizers Status](https://github.com/ariadne-cps/neural-function/actions/workflows/sanitizers.yml/badge.svg)](https://github.com/ariadne-cps/neural-function/actions/workflows/sanitizers.yml)
[![Coverage Status](https://github.com/ariadne-cps/neural-function/actions/workflows/coverage.yml/badge.svg)](https://github.com/ariadne-cps/neural-function/actions/workflows/coverage.yml)
[![codecov](https://codecov.io/gh/ariadne-cps/neural-function/branch/main/graph/badge.svg)](https://codecov.io/gh/ariadne-cps/neural-function)

Ariadne Neural Function provides rigorous bounds and validated Taylor-model evaluation for immutable ANN snapshots.

## Dependencies

```text
neural-function
  +-- ann           (network snapshots and native evaluation)
  |    +-- threading
  +-- function      (mathematical functions and Taylor models)
```

The direct production dependencies are `ann` and `function`. Shared Build and
Testing submodule revisions are checked by CMake.

## Validated operations

`NeuralValidatedEvaluator` owns an immutable `NeuralParameterSnapshot`.
It supports these operations, using the existing Ariadne types:

- `bounds(FloatDPExactBox)` -> `FloatDPUpperBox`.
- `bounds(FloatDPBoundsVector)` and `bounds(FloatDPBallVector)` ->
  `FloatDPBoundsVector` (outward-rounded bounds, including ball radii).
- `taylor(Vector<ValidatedTaylorModelDP>)` -> the same vector type,
  preserving shared parameter dependence.
- `neural_validated_bounds(snapshot, input_box)` is a convenience wrapper.

All five ANN activations (Identity, ReLU, Tanh, Sigmoid, Softplus) are
supported. Frozen binary64 parameters are interpreted as exact dyadic
real coefficients by validated operations; results are mathematical
inclusions, not bitwise representations of approximate CPU inference.


```cpp
NeuralValidatedEvaluator evaluator(snapshot);
auto outputs = evaluator.bounds(input_box);
auto direct = evaluator.taylor(taylor_inputs);
```

## Effective functions

`make_function(snapshot)` constructs an effective vector function retaining the
immutable neural snapshot. It can be composed and evaluated through Function;
`neural_function_snapshot(f)` recovers the original snapshot from a direct
neural representation. `load_neural_function(manifest, safetensors)` and
`load_neural_function(directory)` reuse ANN's strict model loaders.
Validated DP bounds and direct DP Taylor calls retain the dedicated evaluator;
other calls delegate to a mathematically equivalent Formula representation.
Global symbolic differentiation of ReLU follows Function's nonsmooth rejection
policy. See the design journal for the remaining validation requirements.

The shared layer primitives in `neural-function/layers.hpp` expose affine
preactivations and activation policies for future relational adapters.
The DP bounds path retains stable native Sigmoid and Softplus kernels;
Formula and Taylor share elementary definitions. Unsupported operations
in an underlying Function algebra (including nonsmooth derivatives)
are not replaced with fabricated numerical results.

## Build and test

```sh
git clone --recurse-submodules https://github.com/ariadne-cps/neural-function.git
cd neural-function
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug \
  -DBUILD_PYTHON_BINDINGS=ON -DWARNINGS_AS_ERRORS=ON
cmake --build build --target tests
ctest --test-dir build --output-on-failure
```

The C++ umbrella header is `ariadne-neural-function.hpp`; the installed library
is `ariadne-neural-function`, the interface target is `neural_function`, and the
standalone Python module is `pyariadne_neural_function`.
Standalone C++ and Python examples are in [tutorial/](tutorial/README.md).
See the [design journal](doc/neural_function_design.md) for mathematical contracts,
implementation details and the migration history.
