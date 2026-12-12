/***************************************************************************
 *            function.hpp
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

/** @file neural-function/function.hpp
 *  @brief Construct composable mathematical functions from frozen networks.
 */
#ifndef ARIADNE_NEURAL_FUNCTION_FUNCTION_HPP
#define ARIADNE_NEURAL_FUNCTION_FUNCTION_HPP

#include <string>

#include "ann/network.hpp"
#include "function/function.hpp"

namespace Ariadne {

/** @brief Construct an effective vector function retaining an immutable snapshot.
 *
 * Coefficients denote exact binary64 reals. Validated DP bounds and direct
 * DP Taylor calls use the neural evaluator. Other calls use the equivalent
 * elementary Formula representation. Global symbolic differentiation of
 * nonsmooth ReLU expressions follows Function's existing rejection policy.
 */
EffectiveVectorMultivariateFunction make_function(const NeuralParameterSnapshot& snapshot);

/** @brief Load a strict ANN manifest and Safetensors pair as a function. */
EffectiveVectorMultivariateFunction load_neural_function(
    const std::string& manifest_path, const std::string& safetensors_path);

/** @brief Load a complete ANN model checkpoint directory as a function. */
EffectiveVectorMultivariateFunction load_neural_function(const std::string& directory);

/** @brief Return a copy of the snapshot owned by an untransformed neural function.
 *  @throws std::invalid_argument for other representations.
 */
NeuralParameterSnapshot neural_function_snapshot(const EffectiveVectorMultivariateFunction& function);

} // namespace Ariadne

#endif // ARIADNE_NEURAL_FUNCTION_FUNCTION_HPP
