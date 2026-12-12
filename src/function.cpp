/***************************************************************************
 *            function.cpp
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

/** @file src/function.cpp
 *  @brief Implement snapshot-owning effective neural functions.
 */

#include "neural-function/function.hpp"

#include <memory>
#include <stdexcept>
#include <typeinfo>
#include <utility>
#include <vector>

#include "ann/serialization.hpp"
#include "function/symbolic_function.hpp"
#include "neural-function/layers.hpp"
#include "neural-function/validated.hpp"
#include "numeric/builtin.hpp"
#include "numeric/real.hpp"

namespace Ariadne {
namespace {

using F = Formula<EffectiveNumber>;

F exact_formula(double value) {
    return F::constant(Real(ExactDouble(value)));
}

F activate_formula(const F& value, NeuralActivation activation) {
    switch (activation) {
        case NeuralActivation::Relu:
            return max(value, exact_formula(0.0));
        case NeuralActivation::Tanh:
            return tanh(value);
        case NeuralActivation::Sigmoid:
            return rec(exact_formula(1.0) + exp(-value));
        case NeuralActivation::Softplus:
            return log(exact_formula(1.0) + exp(value));
        default:
            return value;
    }
}

EffectiveVectorMultivariateFormulaFunction expand(const NeuralParameterSnapshot& snapshot) {
    const auto n = snapshot.network().input_dimension();
    std::vector<F> inputs;
    inputs.reserve(n);
    for (SizeType i = 0; i < n; ++i)
        inputs.push_back(F::coordinate(i));
    const auto outputs = neural_evaluate_layers(
        snapshot, std::move(inputs),
        [](const F&, double coefficient) { return exact_formula(coefficient); },
        [](F& sum, double weight, const F& value) {
            sum = sum + exact_formula(weight) * value;
        },
        activate_formula);
    Vector<F> formulae(outputs.size(), outputs[0]);
    for (SizeType i = 0; i < formulae.size(); ++i)
        formulae[i] = outputs[i];
    return EffectiveVectorMultivariateFormulaFunction(n, formulae);
}

struct NeuralFunctionData {
    NeuralValidatedEvaluator evaluator;
    EffectiveVectorMultivariateFormulaFunction formula;

    explicit NeuralFunctionData(const NeuralParameterSnapshot& snapshot)
        : evaluator(snapshot), formula(expand(snapshot)) {}
};

// The erased Function handle owns this representation. Copies and scalar
// component views share the same immutable data rather than copying weights.
class NeuralFunctionRepresentation {
  public:
    explicit NeuralFunctionRepresentation(const NeuralParameterSnapshot& snapshot)
        : data_(std::make_shared<const NeuralFunctionData>(snapshot)) {}

    SizeType argument_size() const { return data_->formula.argument_size(); }
    SizeType result_size() const { return data_->formula.result_size(); }
    EuclideanDomain domain() const { return data_->formula.domain(); }

    const NeuralParameterSnapshot& snapshot() const { return data_->evaluator.snapshot(); }

    FloatDPBoundsVector operator()(const FloatDPBoundsVector& x) const {
        return data_->evaluator.bounds(x);
    }

    Vector<ValidatedTaylorModelDP> operator()(const Vector<ValidatedTaylorModelDP>& x) const {
        return data_->evaluator.taylor(x);
    }

    template<class X>
    Vector<X> operator()(const Vector<X>& x) const {
        if (x.size() != argument_size())
            throw std::invalid_argument("Wrong number of neural function inputs");
        return data_->formula(x);
    }

    FunctionElement<EffectiveTag, RealVector> operator[](SizeType i) const;

    friend EffectiveVectorMultivariateFormulaFunction derivative(
        const NeuralFunctionRepresentation& f, SizeType j) {
        if (j >= f.argument_size())
            throw std::invalid_argument("Invalid neural function derivative index");
        return derivative(f.data_->formula, j);
    }

    friend OutputStream& operator<<(OutputStream& os, const NeuralFunctionRepresentation& f) {
        return os << "NeuralFunction(" << f.argument_size() << "->" << f.result_size()
                  << ",sha256=" << neural_snapshot_sha256(f.snapshot()) << ")";
    }

  private:
    std::shared_ptr<const NeuralFunctionData> data_;
};

FunctionElement<EffectiveTag, RealVector> NeuralFunctionRepresentation::operator[](SizeType i) const {
    return FunctionElement<EffectiveTag, RealVector>(EffectiveVectorMultivariateFunction(*this), i);
}

} // namespace

EffectiveVectorMultivariateFunction make_function(const NeuralParameterSnapshot& snapshot) {
    return EffectiveVectorMultivariateFunction(NeuralFunctionRepresentation(snapshot));
}

EffectiveVectorMultivariateFunction load_neural_function(
    const std::string& manifest_path, const std::string& safetensors_path) {
    return make_function(neural_load_snapshot(manifest_path, safetensors_path));
}

EffectiveVectorMultivariateFunction load_neural_function(const std::string& directory) {
    return make_function(neural_load_snapshot_atomic(directory));
}

NeuralParameterSnapshot neural_function_snapshot(const EffectiveVectorMultivariateFunction& function) {
    if (function.raw_pointer() == nullptr)
        throw std::invalid_argument("Not a native neural function");
    try {
        return extract<NeuralFunctionRepresentation>(function).snapshot();
    } catch (const std::bad_cast&) {
        throw std::invalid_argument("Not a native neural function");
    }
}

} // namespace Ariadne
