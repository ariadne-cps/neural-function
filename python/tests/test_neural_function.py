# /***************************************************************************
#  *            python/tests/test_neural_function.py
#  *
#  *  Copyright  2026  Luca Geretti
#  *
#  ****************************************************************************/

# /*
#  *  This file is part of Ariadne Neural Function.
#  *
#  *  Ariadne Neural Function is free software: you can redistribute it and/or
#  *  modify it under the terms of the GNU General Public License as published
#  *  by the Free Software Foundation, either version 3 of the License, or
#  *  (at your option) any later version.
#  *
#  *  Ariadne Neural Function is distributed in the hope that it will be useful,
#  *  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#  *  GNU General Public License for more details.
#  *
#  *  You should have received a copy of the GNU General Public License
#  *  along with Ariadne Neural Function. If not, see <https://www.gnu.org/licenses/>.
#  */

import math

import pytest

from pyariadne_neural_function import (
    NeuralActivation,
    NeuralDenseLayerSpec,
    NeuralNetwork,
    NeuralParameterSnapshot,
    FloatDPExactBox,
    FloatDPExactInterval,
    FloatDP,
    FloatDPBounds,
    FloatDPBall,
    FloatDPBoundsVector,
    FloatDPBallVector,
    DoublePrecision,
    NeuralValidatedEvaluator,
    neural_validated_bounds,
    neural_function_version,
    NeuralExecutionSession,
)


def box(*pairs):
    dp = DoublePrecision()
    return FloatDPExactBox([
        FloatDPExactInterval(FloatDP(left, dp), FloatDP(right, dp))
        for left, right in pairs
    ])


def endpoints(interval):
    return float(interval.lower_bound().raw().get_d()), float(interval.upper_bound().raw().get_d())


def model(activation):
    return NeuralParameterSnapshot(
        NeuralNetwork(1, [NeuralDenseLayerSpec(1, activation)]),
        [1.25, -0.5],
    )


def test_version():
    assert neural_function_version() == "0.1.0"


def test_exact_affine_corner_oracle():
    snap = NeuralParameterSnapshot(
        NeuralNetwork(2, [NeuralDenseLayerSpec(1, NeuralActivation.Identity)]),
        [2, -3, 0.5],
    )
    result = NeuralValidatedEvaluator(snap).bounds(
        box((-1, 2), (4, 5)))
    assert result.dimension() == 1
    low, high = endpoints(result[0])
    assert -17 < low <= -16.5
    assert -7.5 <= high < -7


@pytest.mark.parametrize("activation", [
    NeuralActivation.Identity,
    NeuralActivation.Relu,
    NeuralActivation.Tanh,
    NeuralActivation.Sigmoid,
    NeuralActivation.Softplus,
])
def test_all_activations_contain_points(activation):
    snap = model(activation)
    bounds = neural_validated_bounds(
        snap, box((-3, 4)))[0]
    cpu = NeuralExecutionSession(snap)
    low, high = endpoints(bounds)
    assert math.isfinite(low)
    assert math.isfinite(high)
    for x in (-3, -2, -1, 0, 1, 2, 3, 4):
        y = cpu.infer([x])[0]
        # Sampling is falsification support, not a proof of enclosure.
        assert low <= y <= high


def test_bad_input_box():
    snap = model(NeuralActivation.Identity)

    # Construct a zero-dimensional box using the dimension constructor.
    # A list-based FloatDPExactBox([]) cannot infer interval precision.
    with pytest.raises(ValueError):
        neural_validated_bounds(snap, FloatDPExactBox(0))

    # Wrong dimension must be rejected even for a valid, nonempty box.
    with pytest.raises(ValueError):
        neural_validated_bounds(snap, box((0, 1), (0, 1)))

    # The evaluator must reject reversed endpoints, not normalize them.
    with pytest.raises(ValueError):
        neural_validated_bounds(snap, box((2, 1)))


def test_bounds_and_ball_vector_inputs():
    snap = model(NeuralActivation.Identity)
    evaluator = NeuralValidatedEvaluator(snap)
    dp = DoublePrecision()
    interval = FloatDPBounds(FloatDP(-2, dp), FloatDP(3, dp))
    bounds = evaluator.bounds(FloatDPBoundsVector([interval]))
    balls = evaluator.bounds(FloatDPBallVector([FloatDPBall(interval)]))
    assert len(bounds) == 1
    assert len(balls) == 1
    assert bounds[0].lower().raw().get_d() <= -3.0
    assert bounds[0].upper().raw().get_d() >= 3.25
    assert balls[0].lower().raw().get_d() <= bounds[0].lower().raw().get_d()
    assert balls[0].upper().raw().get_d() >= bounds[0].upper().raw().get_d()


def test_taylor_affine_and_snapshot():
    from pyariadne_neural_function import (
        SweeperDP, ThresholdSweeperDP, ValidatedTaylorModelDP,
    )
    dp = DoublePrecision()
    snap = model(NeuralActivation.Identity)
    evaluator = NeuralValidatedEvaluator(snap)
    sweeper = SweeperDP(ThresholdSweeperDP(dp, 1e-12))
    x = ValidatedTaylorModelDP.coordinate(1, 0, sweeper)
    output = evaluator.taylor([x])
    assert len(output) == 1
    lo, hi = endpoints(output[0].range())
    assert lo <= -1.75 and hi >= 0.75
    assert hi - lo < 2.51
    assert isinstance(evaluator.snapshot(), NeuralParameterSnapshot)
    with pytest.raises(ValueError):
        evaluator.taylor([])


def test_function_adapter_and_loading(tmp_path):
    from pyariadne_neural_function import (
        make_function, load_neural_function, neural_function_snapshot,
        neural_save_snapshot, neural_save_snapshot_atomic, neural_snapshot_sha256,
        FloatDPApproximationVector, EffectiveVectorMultivariateFunction, compose,
        derivative,
    )
    snap = model(NeuralActivation.Identity)
    dp = DoublePrecision()
    point = FloatDPApproximationVector([2], dp)
    f = make_function(snap)
    assert f.argument_size() == 1
    assert f.result_size() == 1
    assert abs(f(point)[0].raw().get_d() - 2.0) < 1e-12
    assert abs(derivative(f, 0)(point)[0].raw().get_d() - 1.25) < 1e-12
    identity = EffectiveVectorMultivariateFunction.identity(1)
    assert abs(compose(f, identity)(point)[0].raw().get_d() - 2.0) < 1e-12
    assert neural_snapshot_sha256(neural_function_snapshot(f)) == neural_snapshot_sha256(snap)
    with pytest.raises(ValueError):
        neural_function_snapshot(identity)
    manifest, tensors = str(tmp_path / "model.json"), str(tmp_path / "model.safetensors")
    neural_save_snapshot(snap, manifest, tensors)
    loaded = load_neural_function(manifest, tensors)
    assert neural_snapshot_sha256(neural_function_snapshot(loaded)) == neural_snapshot_sha256(snap)
    directory = str(tmp_path / "checkpoint")
    neural_save_snapshot_atomic(snap, directory)
    assert abs(load_neural_function(directory)(point)[0].raw().get_d() - 2.0) < 1e-12
    with pytest.raises((RuntimeError, ValueError)):
        load_neural_function(str(tmp_path / "missing"))
