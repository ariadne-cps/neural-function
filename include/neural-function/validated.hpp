/***************************************************************************
 *            validated.hpp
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

/** @file neural-function/validated.hpp
 *  @brief Rigorous interval output enclosures of frozen neural networks.
 *
 *  Accepts native FloatDPBoundsVector, FloatDPBallVector or FloatDPExactBox.
 *  The outputs are FloatDPBoundsVector or FloatDPUpperBox.
 *  Weights are exact binary64 reals; inputs describe validated sets.
 *  Unlike Neural's NativeCpu backend, this evaluator uses Ariadne Numeric's
 *  outwardly rounded FloatDPBounds operations without approximate fallbacks.
 */
#ifndef ARIADNE_NEURAL_FUNCTION_VALIDATED_HPP
#define ARIADNE_NEURAL_FUNCTION_VALIDATED_HPP

#include "algebra/linear_algebra.decl.hpp"
#include "algebra/vector.hpp"
#include "ann/network.hpp"
#include "function/taylor_model.hpp"
#include "geometry/box.hpp"
#include "numeric/float_ball.hpp"
#include "numeric/float_bounds.hpp"

namespace Ariadne {

/** @brief Validated interval-bound propagation of a frozen dense network.
 *
 *  Supports Identity, ReLU, Tanh, Sigmoid and Softplus. Dependency loss
 *  may cause overestimation. All intermediate results must remain finite.
 *  The mathematical meaning is exact binary64 coefficients and real inputs
 *  within the closed input box (not bitwise CPU inference semantics).
 */
class NeuralValidatedEvaluator {
  public:
    /** @brief Construct a validated evaluator from an immutable network snapshot. */
    explicit NeuralValidatedEvaluator(NeuralParameterSnapshot snapshot);

    /** @brief Immutable snapshot used by the evaluator. */
    const NeuralParameterSnapshot& snapshot() const noexcept;

    /** @brief Enclose every real-valued network output for an input box.
     *
     *  @throws std::invalid_argument for wrong dimension, nonfinite or
     *  reversed input endpoints.
     *  @throws std::overflow_error for nonfinite intermediate enclosures.
     */
    FloatDPUpperBox bounds(const FloatDPExactBox& input_box) const;

    /** @brief Propagate validated bounds through the network. */
    FloatDPBoundsVector bounds(const FloatDPBoundsVector& input) const;

    /** @brief Propagate full balls, including their radii, as bounds. */
    FloatDPBoundsVector bounds(const FloatDPBallVector& input) const;

    /** @brief Propagate validated Taylor models, retaining parameter dependencies.
     *  Each input model must have the same number of independent variables.
     *  ReLU uses Function\'s validated max enclosure, without branch splitting.
     */
    Vector<ValidatedTaylorModelDP> taylor(const Vector<ValidatedTaylorModelDP>& input) const;

  private:
    NeuralParameterSnapshot snapshot_;
};

/** @brief Convenience wrapper for one validated evaluation. */
FloatDPUpperBox neural_validated_bounds(
    const NeuralParameterSnapshot& snapshot,
    const FloatDPExactBox& input_box);

} // namespace Ariadne

#endif // ARIADNE_NEURAL_FUNCTION_VALIDATED_HPP
