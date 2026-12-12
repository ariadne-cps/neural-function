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

#include <cmath>
#include <stdexcept>

#include "ariadne-neural-function.hpp"
#include "ariadne-testing.hpp"
#include "function/symbolic_function.hpp"
#include "logging/test_runner.hpp"

using namespace Ariadne;

class TestFunction : public Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    void test_affine_composition_and_identity() {
        const NeuralParameterSnapshot snapshot(NeuralNetwork(2, {{2, NeuralActivation::Identity}, {1, NeuralActivation::Identity}}),
                                               {2.0, -3.0, 1.0, 4.0, 0.5, -0.5, 2.0, -1.0, 0.25});
        const auto f = make_function(snapshot);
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
    }

    void test_validated_dispatch() {
        const NeuralParameterSnapshot snapshot(NeuralNetwork(1, {{2, NeuralActivation::Identity}}),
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

    void test_activations_and_derivatives() {
        for (const auto activation: {NeuralActivation::Identity, NeuralActivation::Relu,
                                     NeuralActivation::Tanh, NeuralActivation::Sigmoid,
                                     NeuralActivation::Softplus}) {
            const NeuralParameterSnapshot snapshot(NeuralNetwork(1, {{1, activation}}), {2.0, 0.0});
            const auto f = make_function(snapshot);
            const Vector<FloatDPApproximation> point({0}, dp);
            const double expected = activation == NeuralActivation::Sigmoid ? 0.5 :
                                    activation == NeuralActivation::Softplus ? std::log(2.0) : 0.0;
            ARIADNE_TESTING_PROVE(std::abs(f(point)[0].raw().get_d() - expected) < 1e-12);
            if (activation == NeuralActivation::Relu) {
                ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error, (void)f.derivative(0u));
            } else {
                const double slope = activation == NeuralActivation::Sigmoid ? 0.5 :
                                     activation == NeuralActivation::Softplus ? 1.0 : 2.0;
                ARIADNE_TESTING_PROVE(std::abs(f.derivative(0u)(point)[0].raw().get_d() - slope) < 1e-12);
            }
        }
    }
};

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("neural_function adapter");
    ARIADNE_TESTING_ADD_TEST(TestFunction, test_affine_composition_and_identity);
    ARIADNE_TESTING_ADD_TEST(TestFunction, test_validated_dispatch);
    ARIADNE_TESTING_ADD_TEST(TestFunction, test_activations_and_derivatives);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
