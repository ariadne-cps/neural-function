/***************************************************************************
 *            layers.hpp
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

/** @file neural-function/layers.hpp
 *  @brief Shared affine-layer traversal of immutable neural snapshots.
 */
#ifndef ARIADNE_NEURAL_FUNCTION_LAYERS_HPP
#define ARIADNE_NEURAL_FUNCTION_LAYERS_HPP

#include <stdexcept>
#include <utility>
#include <vector>

#include "ann/network.hpp"

namespace Ariadne {

/** @brief Construct one preactivation using a caller-supplied numerical algebra.
 *
 * The constant callback receives an input prototype and an exact binary64
 * parameter. The accumulator receives the partial sum, a binary64 weight
 * and its input. Callers control rounding, operation order and checks.
 */
template<class X, class Constant, class Accumulate>
X neural_affine_neuron(
    const NeuralParameterSnapshot& snapshot, std::size_t layer_index,
    std::size_t neuron, const std::vector<X>& state,
    const Constant& constant, const Accumulate& accumulate) {
    const auto& layer = snapshot.network().layers().at(layer_index);
    if (state.size() != layer.inputs || neuron >= layer.outputs)
        throw std::invalid_argument("Invalid neural affine layer dimensions");
    const auto& values = snapshot.values();
    auto sum = constant(state[0], values[layer.biases_offset + neuron]);
    for (std::size_t i = 0; i < layer.inputs; ++i)
        accumulate(sum, values[layer.weights_offset + neuron * layer.inputs + i], state[i]);
    return sum;
}

/** @brief Apply one activation using domain-specific constant and smooth kernels.
 *
 * The ReLU and Tanh definitions are common. Sigmoid and Softplus callbacks
 * may use specialized stable enclosures instead of elementary expansions.
 */
template<class X, class Constant, class Sigmoid, class Softplus>
X neural_activate(const X& value, NeuralActivation activation,
                  const Constant& constant, const Sigmoid& sigmoid_kernel,
                  const Softplus& softplus_kernel) {
    switch (activation) {
        case NeuralActivation::Identity:
            return value;
        case NeuralActivation::Relu:
            return max(value, constant(value, 0.0));
        case NeuralActivation::Tanh:
            return tanh(value);
        case NeuralActivation::Sigmoid:
            return sigmoid_kernel(value);
        case NeuralActivation::Softplus:
            return softplus_kernel(value);
        default:
            throw std::invalid_argument("Unknown neural activation");
    }
}

/** @brief Apply an activation via elementary operations in a supplied algebra.
 *
 * The constant and one-plus callbacks preserve the algebra's characteristics.
 * For bounded numerical domains prefer stable specialized kernels if available.
 */
template<class X, class Constant, class OnePlus>
X neural_activate_elementary(const X& value, NeuralActivation activation,
                             const Constant& constant, const OnePlus& one_plus) {
    return neural_activate(
        value, activation, constant,
        [&](const X& x) -> X { return rec(one_plus(exp(-x))); },
        [&](const X& x) -> X { return log(one_plus(exp(x))); });
}

/** @brief Evaluate successive affine layers and activations in a supplied algebra.
 *
 * Activation receives a preactivation and the immutable activation kind.
 * The callbacks must preserve the desired mathematical semantics.
 */
template<class X, class Constant, class Accumulate, class Activate>
std::vector<X> neural_evaluate_layers(
    const NeuralParameterSnapshot& snapshot, std::vector<X> state,
    const Constant& constant, const Accumulate& accumulate,
    const Activate& activate) {
    const auto& layers = snapshot.network().layers();
    if (state.size() != snapshot.network().input_dimension())
        throw std::invalid_argument("Wrong number of neural inputs");
    for (std::size_t l = 0; l < layers.size(); ++l) {
        const auto& layer = layers[l];
        std::vector<X> output;
        output.reserve(layer.outputs);
        for (std::size_t o = 0; o < layer.outputs; ++o)
            output.push_back(activate(
                neural_affine_neuron(snapshot, l, o, state, constant, accumulate),
                layer.activation));
        state.swap(output);
    }
    return state;
}

} // namespace Ariadne

#endif // ARIADNE_NEURAL_FUNCTION_LAYERS_HPP
