/***************************************************************************
 *            test_function.cpp
 *
 *  Copyright  2026  Luca Geretti
 *
 ****************************************************************************/

/*
 *  This file is part of Ariadne Neural Function.
 *
 *  Ariadne Neural Function is free software: you can redistribute it and/or
 *  modify it under the terms of the GNU General Public License as published
 *  by the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  Ariadne Neural Function is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Neural Function. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file tests/test_function.cpp
 *  @brief Check the effective neural function adapter against mathematical oracles.
 */

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "ann/serialization.hpp"
#include "function/symbolic_function.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-neural-function.hpp"
#include "ariadne-testing.hpp"
#include "neural-function/layers.hpp"

using namespace Ariadne;

class TestFunction : public Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    void test_affine_composition_and_identity() {
        const NeuralParameterSnapshot snapshot(NeuralNetwork(2, {
                                                                    {2, NeuralActivation::Identity},
                                                                    {1, NeuralActivation::Identity}
        }),
                                               {2.0, -3.0, 1.0, 4.0, 0.5, -0.5, 2.0, -1.0, 0.25});
        const auto f = make_function(snapshot);
        ARIADNE_TESTING_EXPECT_EQUAL(f.domain().dimension(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(f.argument_size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(f.result_size(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(neural_snapshot_sha256(neural_function_snapshot(f)), neural_snapshot_sha256(snapshot));
        const Vector<FloatDPApproximation> point({3, 2}, dp);
        // Hidden outputs 0.5 and 10.5; final output -9.25.
        // Keep vector owners alive across the assertion's operand callbacks.
        const auto value = f(point);
        const auto dx = f.derivative(0u)(point);
        const auto dy = f.derivative(1u)(point);
        ARIADNE_TESTING_EXPECT_SAME(value[0], FloatDPApproximation(-9.25, dp));
        ARIADNE_TESTING_EXPECT_SAME(f[0](point), value[0]);
        ARIADNE_TESTING_EXPECT_SAME(dx[0], FloatDPApproximation(3, dp));
        ARIADNE_TESTING_EXPECT_SAME(dy[0], FloatDPApproximation(-10, dp));
        const auto identity = EffectiveVectorMultivariateFunction::identity(2u);
        const auto composed = compose(f, identity)(point);
        const auto expanded = evaluate(make_formula(f), point);
        ARIADNE_TESTING_EXPECT_SAME(composed[0], value[0]);
        ARIADNE_TESTING_EXPECT_SAME(expanded[0], value[0]);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, (void)neural_function_snapshot(identity));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      (void)neural_function_snapshot(EffectiveVectorMultivariateFunction()));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, (void)f.derivative(2u));
        std::ostringstream description;
        description << f;
        const auto expected = "NeuralFunction(2->1,sha256=" + neural_snapshot_sha256(snapshot) + ")";
        ARIADNE_TESTING_EXPECT_EQUAL(description.str(), expected);
    }

    void test_load_saved_function() {
        const NeuralParameterSnapshot snapshot(NeuralNetwork(1, {
                                                                    {1, NeuralActivation::Identity}
        }),
                                               {2.0, 0.5});
        const auto& work_directory = ctx().work_directory();
        const auto manifest = (work_directory / "model.json").string();
        const auto tensors = (work_directory / "model.safetensors").string();
        const auto checkpoint = (work_directory / "checkpoint").string();
        neural_save_snapshot(snapshot, manifest, tensors);
        neural_save_snapshot_atomic(snapshot, checkpoint);

        const Vector<FloatDPApproximation> point({3}, dp);
        for (const auto& restored: {load_neural_function(manifest, tensors), load_neural_function(checkpoint)}) {
            ARIADNE_TESTING_EXPECT_EQUAL(neural_function_snapshot(restored).values(), snapshot.values());
            ARIADNE_TESTING_EXPECT_EQUAL(restored.argument_size(), 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(restored.result_size(), 1u);
            const auto value = restored(point);
            ARIADNE_TESTING_EXPECT_SAME(value[0], FloatDPApproximation(6.5_x, dp));
        }
    }

    void test_layer_input_contracts() {
        const NeuralParameterSnapshot snapshot(NeuralNetwork(1, {
                                                                    {1, NeuralActivation::Identity}
        }),
                                               {2.0, 0.5});
        const std::vector<FloatDPBounds> input{FloatDPBounds(3, dp)}, no_input;
        const auto constant = [](const FloatDPBounds&, double value) {
            return FloatDPBounds(ExactDouble(value), dp);
        };
        const auto accumulate = [](FloatDPBounds& sum, double weight, const FloatDPBounds& value) {
            sum += FloatDPBounds(ExactDouble(weight), dp) * value;
        };
        const auto activate = [&constant](const FloatDPBounds& value, NeuralActivation activation) {
            return neural_activate(value, activation, constant, [](const FloatDPBounds& x) { return sigmoid(x); }, [](const FloatDPBounds& x) { return softplus(x); });
        };

        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      (void)neural_affine_neuron(snapshot, 0u, 0u, no_input, constant, accumulate));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      (void)neural_affine_neuron(snapshot, 0u, 1u, input, constant, accumulate));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      (void)neural_evaluate_layers(snapshot, no_input, constant, accumulate, activate));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      (void)activate(input[0], static_cast<NeuralActivation>(-1)));

        const auto output = neural_evaluate_layers(snapshot, input, constant, accumulate, activate);
        ARIADNE_TESTING_REQUIRE(output.size() == 1u);
        ARIADNE_TESTING_EXPECT_SAME(output[0], FloatDPBounds(6.5_x, dp));

        const auto negative = FloatDPBounds(-2, dp);
        const auto exp_negative = std::exp(-2.0);
        for (const auto& [activation, expected]: {
                 std::pair{NeuralActivation::Identity,                                -2.0},
                 std::pair{    NeuralActivation::Relu,                                 0.0},
                 std::pair{    NeuralActivation::Tanh,                     std::tanh(-2.0)},
                 std::pair{ NeuralActivation::Sigmoid, exp_negative / (1.0 + exp_negative)},
                 std::pair{NeuralActivation::Softplus,            std::log1p(exp_negative)}
        }) {
            const auto actual = activate(negative, activation);
            ARIADNE_TESTING_PROVE(std::abs(actual.lower_raw().get_d() - expected) < 1e-12);
            ARIADNE_TESTING_PROVE(std::abs(actual.upper_raw().get_d() - expected) < 1e-12);
        }
    }

    void test_validated_dispatch() {
        const NeuralParameterSnapshot snapshot(NeuralNetwork(1, {
                                                                    {2, NeuralActivation::Identity}
        }),
                                               {2.0, -3.0, 0.5, 0.25});
        const auto f = make_function(snapshot);
        const NeuralValidatedEvaluator evaluator(snapshot);
        const FloatDPBoundsVector box({FloatDPBounds(ExactDouble(-1.0), ExactDouble(2.0), dp)});
        const auto result = f(box);
        const auto expected = evaluator.bounds(box);
        ARIADNE_TESTING_EXPECT_EQUAL(result.size(), 2u);
        for (SizeType i = 0; i < result.size(); ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(result[i].lower_raw().get_d(), expected[i].lower_raw().get_d());
            ARIADNE_TESTING_EXPECT_EQUAL(result[i].upper_raw().get_d(), expected[i].upper_raw().get_d());
        }
        const Sweeper<FloatDP> sweeper = ThresholdSweeper<FloatDP>(dp, 1e-12);
        auto x = ValidatedTaylorModelDP::coordinate(1u, 0u, sweeper);
        x.set_error(1u);
        const Vector<ValidatedTaylorModelDP> input{x};
        const auto models = f(input);
        const auto direct = evaluator.taylor(input);
        for (SizeType i = 0; i < models.size(); ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(models[i].range().lower_bound().raw().get_d(), direct[i].range().lower_bound().raw().get_d());
            ARIADNE_TESTING_EXPECT_EQUAL(models[i].range().upper_bound().raw().get_d(), direct[i].range().upper_bound().raw().get_d());
        }
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, (void)f(Vector<FloatDPApproximation>({1, 2}, dp)));
    }

    template<class M, class F>
    void check_validated_taylor(const EffectiveVectorMultivariateFunction& f,
                                const Sweeper<F>& sweeper) {
        auto x = M::coordinate(1u, 0u, sweeper);
        x.set_error(1u);
        const auto output = f(Vector<M>{x});
        ARIADNE_TESTING_EXPECT_EQUAL(output.size(), 1u);
        const auto range = output[0].range();
        // 2*x + 1/2, x in [-1,1] with independent error [-1,1].
        const auto lo = range.lower_bound().raw().get_d();
        const auto hi = range.upper_bound().raw().get_d();
        ARIADNE_TESTING_PROVE(lo <= -3.5 && hi >= 4.5);
        ARIADNE_TESTING_PROVE(lo > -3.51 && hi < 4.51);
        const Vector<Bounds<F>> center{Bounds<F>(0, sweeper.precision())};
        const auto at_center = evaluate(output[0], center);
        ARIADNE_TESTING_PROVE(refines(std::remove_cv_t<decltype(at_center)>(-1.5_x, 2.5_x, sweeper.precision()), at_center));
    }

    template<class M, class F>
    void check_approximate_taylor(const EffectiveVectorMultivariateFunction& f,
                                  const Sweeper<F>& sweeper) {
        const auto x = M::coordinate(1u, 0u, sweeper);
        const auto output = f(Vector<M>{x});
        const Vector<Approximation<F>> point{Approximation<F>(0.5_x, sweeper.precision())};
        const auto value = evaluate(output[0], point);
        ARIADNE_TESTING_EXPECT_SAME(value, Approximation<F>(1.5_x, sweeper.precision()));
    }

    void test_numeric_domains() {
        const NeuralParameterSnapshot snapshot(NeuralNetwork(1, {
                                                                    {1, NeuralActivation::Identity}
        }),
                                               {2.0, 0.5});
        const auto f = make_function(snapshot);
        const MultiplePrecision mp(128u);
        const Vector<FloatMPApproximation> point{FloatMPApproximation(0.5_x, mp)};
        const auto value = f(point);
        ARIADNE_TESTING_EXPECT_SAME(value[0], FloatMPApproximation(1.5_x, mp));
        const Vector<FloatMPBounds> input{FloatMPBounds(-1, 2, mp)};
        const auto bounds = f(input);
        ARIADNE_TESTING_EXPECT_SAME(bounds[0], FloatMPBounds(-1.5_x, 4.5_x, mp));
        const auto derivative_value = f.derivative(0u)(point);
        ARIADNE_TESTING_EXPECT_SAME(derivative_value[0], FloatMPApproximation(2, mp));

        const Sweeper<FloatDP> dp_sweeper = ThresholdSweeper<FloatDP>(dp, 1e-12);
        const Sweeper<FloatMP> mp_sweeper = ThresholdSweeper<FloatMP>(
            mp, FloatMP(pow(two, -64), mp));
        check_validated_taylor<ValidatedTaylorModelDP>(f, dp_sweeper);
        check_validated_taylor<ValidatedBoundsTaylorModelDP>(f, dp_sweeper);
        check_validated_taylor<ValidatedIntervalTaylorModelDP>(f, dp_sweeper);
        check_validated_taylor<ValidatedTaylorModelMP>(f, mp_sweeper);
        check_validated_taylor<ValidatedBoundsTaylorModelMP>(f, mp_sweeper);
        check_validated_taylor<ValidatedIntervalTaylorModelMP>(f, mp_sweeper);
        check_approximate_taylor<ApproximateTaylorModelDP>(f, dp_sweeper);
        check_approximate_taylor<ApproximateTaylorModelMP>(f, mp_sweeper);
    }

    void test_relu_boundary() {
        const NeuralParameterSnapshot snapshot(NeuralNetwork(1, {
                                                                    {1, NeuralActivation::Relu}
        }),
                                               {2.0, 0.0});
        const auto f = make_function(snapshot);
        for (const double x: {-0.5, -0.125, 0.0, 0.125, 0.5}) {
            const Vector<FloatDPApproximation> point{FloatDPApproximation(ExactDouble(x), dp)};
            const auto value = f(point);
            ARIADNE_TESTING_EXPECT_EQUAL(value[0].raw().get_d(), std::max(0.0, 2.0 * x));
        }
        const FloatDPBoundsVector crossing{FloatDPBounds(-1, 1, dp)};
        const auto bounds = f(crossing);
        ARIADNE_TESTING_EXPECT_SAME(bounds[0], FloatDPBounds(0, 2, dp));
        const Sweeper<FloatDP> sweeper = ThresholdSweeper<FloatDP>(dp, 1e-12);
        const auto x = ValidatedTaylorModelDP::coordinate(1u, 0u, sweeper);
        const auto models = f(Vector<ValidatedTaylorModelDP>{x});
        for (const double p: {-0.5, 0.0, 0.5}) {
            const Vector<FloatDPBounds> point{FloatDPBounds(ExactDouble(p), dp)};
            const auto enclosure = evaluate(models[0], point);
            const auto expected = std::max(0.0, 2.0 * p);
            ARIADNE_TESTING_PROVE(enclosure.lower_raw().get_d() <= expected);
            ARIADNE_TESTING_PROVE(enclosure.upper_raw().get_d() >= expected);
        }
        // Function deliberately rejects a global derivative of nonsmooth max.
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, (void)f.derivative(0u));
    }

    void test_smooth_chain_rule() {
        const NeuralParameterSnapshot snapshot(
            NeuralNetwork(1, {
                                 {1,     NeuralActivation::Tanh},
                                 {1, NeuralActivation::Identity}
        }),
            {2.0, 1.0, 3.0, 0.5});
        const auto f = make_function(snapshot);
        const Vector<FloatDPApproximation> point{FloatDPApproximation(-0.5_x, dp)};
        const auto value = f(point);
        const auto first = f.derivative(0u)(point);
        const auto second = f.derivative(0u).derivative(0u)(point);
        ARIADNE_TESTING_EXPECT_SAME(value[0], FloatDPApproximation(0.5_x, dp));
        ARIADNE_TESTING_EXPECT_SAME(first[0], FloatDPApproximation(6, dp));
        ARIADNE_TESTING_EXPECT_SAME(second[0], FloatDPApproximation(0, dp));
    }

    void test_activations_and_derivatives() {
        for (const auto activation: {NeuralActivation::Identity, NeuralActivation::Relu,
                                     NeuralActivation::Tanh, NeuralActivation::Sigmoid,
                                     NeuralActivation::Softplus}) {
            const NeuralParameterSnapshot snapshot(NeuralNetwork(1, {
                                                                        {1, activation}
            }),
                                                   {2.0, 0.0});
            const auto f = make_function(snapshot);
            const Vector<FloatDPApproximation> point({0}, dp);
            const double expected = activation == NeuralActivation::Sigmoid ? 0.5 : activation == NeuralActivation::Softplus ? std::log(2.0)
                                                                                                                             : 0.0;
            ARIADNE_TESTING_PROVE(std::abs(f(point)[0].raw().get_d() - expected) < 1e-12);
            if (activation == NeuralActivation::Relu) {
                ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, (void)f.derivative(0u));
            } else {
                const double slope = activation == NeuralActivation::Sigmoid ? 0.5 : activation == NeuralActivation::Softplus ? 1.0
                                                                                                                              : 2.0;
                ARIADNE_TESTING_PROVE(std::abs(f.derivative(0u)(point)[0].raw().get_d() - slope) < 1e-12);
            }
        }
    }
};

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("neural_function adapter");
    ARIADNE_TESTING_ADD_TEST(TestFunction, test_affine_composition_and_identity);
    ARIADNE_TESTING_ADD_TEST(TestFunction, test_load_saved_function);
    ARIADNE_TESTING_ADD_TEST(TestFunction, test_layer_input_contracts);
    ARIADNE_TESTING_ADD_TEST(TestFunction, test_validated_dispatch);
    ARIADNE_TESTING_ADD_TEST(TestFunction, test_activations_and_derivatives);
    ARIADNE_TESTING_ADD_TEST(TestFunction, test_numeric_domains);
    ARIADNE_TESTING_ADD_TEST(TestFunction, test_relu_boundary);
    ARIADNE_TESTING_ADD_TEST(TestFunction, test_smooth_chain_rule);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
