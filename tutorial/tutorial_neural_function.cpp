/***************************************************************************
 *            tutorial_neural_function.cpp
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

/** @file tutorial/tutorial_neural_function.cpp
 *  @brief Demonstrate validated neural bounds and Taylor-model evaluation.
 */

#include <iostream>
#include <stdexcept>
#include <vector>

#include "algebra/sweeper.hpp"
#include "numeric/builtin.hpp"
#include "numeric/floats.hpp"

#include "ariadne-neural-function.hpp"

using namespace Ariadne;

int main() {
    std::cout << "NeuralFunction " << neural_function_version() << '\n';

    // 1. A smooth frozen network. Every stored binary64 coefficient denotes
    //    its exact dyadic real value in validated evaluation.
    NeuralParameterSnapshot smooth(
        NeuralNetwork(1, {
                             {1, NeuralActivation::Tanh}
    }),
        {2.0, 0.0});
    NeuralValidatedEvaluator smooth_evaluator(smooth);
    FloatDPExactBox input_box({FloatDPExactInterval(
        FloatDP(ExactDouble(-1.0), dp),
        FloatDP(ExactDouble(1.0), dp))});
    const auto boxed = smooth_evaluator.bounds(input_box);
    std::cout << "Box -> Tanh enclosure: " << boxed << '\n';

    // 2. Both Bounds and Ball inputs work through the same validated
    //    numerical engine. Ball-to-Bounds includes the full ball radius.
    FloatDPBoundsVector bounds_input({FloatDPBounds(ExactDouble(-1.0), ExactDouble(1.0), dp)});
    FloatDPBallVector ball_input({FloatDPBall(bounds_input[0])});
    const auto bounded = smooth_evaluator.bounds(bounds_input);
    const auto balled = smooth_evaluator.bounds(ball_input);
    std::cout << "Bounds -> Tanh enclosure: " << bounded << '\n';
    std::cout << "Ball -> Tanh enclosure: " << balled << '\n';

    // 3. Native Function Taylor models retain parameter dependence.
    const Sweeper<FloatDP> sweeper = ThresholdSweeper<FloatDP>(dp, 1e-12);
    const auto x = ValidatedTaylorModelDP::coordinate(1u, 0u, sweeper);
    const auto smooth_taylor = smooth_evaluator.taylor(
        Vector<ValidatedTaylorModelDP>{x});
    std::cout << "Tanh Taylor enclosure: " << smooth_taylor[0].range() << '\n';

    // 4. All five Neural activations work with validated bounds.
    for (auto activation: {NeuralActivation::Identity, NeuralActivation::Relu,
                           NeuralActivation::Tanh, NeuralActivation::Sigmoid,
                           NeuralActivation::Softplus}) {
        NeuralParameterSnapshot model(
            NeuralNetwork(1, {
                                 {1, activation}
        }),
            {1.0, 0.0});
        const auto outputs = NeuralValidatedEvaluator(model).bounds(bounds_input);
        std::cout << "Activation enclosure: " << outputs << '\n';
    }
    // 5. The same snapshot is a composable effective Function.
    const auto function = make_function(smooth);
    const auto composed = compose(function, EffectiveVectorMultivariateFunction::identity(1u));
    const auto result = composed(FloatDPApproximationVector({0}, dp));
    std::cout << "Composed neural function: " << result << '\n';
    return 0;
}
