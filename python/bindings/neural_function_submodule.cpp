/***************************************************************************
 *            neural_function_submodule.cpp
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

/** @file python/bindings/neural_function_submodule.cpp
 *  @brief Expose validated neural evaluation and Taylor models to Python.
 */

#include <stdexcept>
#include <vector>

#include "pybind11.hpp"

#include "neural-function/function.hpp"
#include "neural-function/neural_function.hpp"
#include "neural-function/validated.hpp"

using namespace Ariadne;

namespace {

// Function already exposes the scalar ValidatedTaylorModelDP class to Python,
// but not Vector<ValidatedTaylorModelDP>. Cross this boundary using ordinary
// Python lists instead of defining a second, incompatible vector class.
Vector<ValidatedTaylorModelDP> taylor_models_from_python(const pybind11::list& items) {
    if (pybind11::len(items) == 0)
        throw std::invalid_argument("At least one neural Taylor input is required");
    const auto first = items[0].cast<ValidatedTaylorModelDP>();
    Vector<ValidatedTaylorModelDP> result(static_cast<SizeType>(pybind11::len(items)), first);
    for (SizeType i = 1u; i < result.size(); ++i)
        result[i] = items[i].cast<ValidatedTaylorModelDP>();
    return result;
}

pybind11::list taylor_models_to_python(const Vector<ValidatedTaylorModelDP>& models) {
    pybind11::list result;
    for (SizeType i = 0u; i < models.size(); ++i)
        result.append(pybind11::cast(models[i]));
    return result;
}

} // namespace

void neural_function_submodule(pybind11::module& module) {
    module.def("neural_function_version", &neural_function_version);
    module.def("make_function", [](const NeuralParameterSnapshot& snapshot) { return make_function(snapshot); }, pybind11::arg("snapshot"));
    module.def("load_neural_function", pybind11::overload_cast<const std::string&, const std::string&>(&load_neural_function), pybind11::arg("manifest_path"), pybind11::arg("safetensors_path"));
    module.def("load_neural_function", pybind11::overload_cast<const std::string&>(&load_neural_function), pybind11::arg("directory"));
    module.def("neural_function_snapshot", &neural_function_snapshot, pybind11::arg("function"));

    pybind11::class_<NeuralValidatedEvaluator>(module, "NeuralValidatedEvaluator")
        .def(pybind11::init<NeuralParameterSnapshot>(), pybind11::arg("snapshot"))
        .def("snapshot", &NeuralValidatedEvaluator::snapshot, pybind11::return_value_policy::reference_internal)
        .def("bounds", pybind11::overload_cast<const FloatDPExactBox&>(&NeuralValidatedEvaluator::bounds, pybind11::const_), pybind11::arg("input_box"))
        .def("bounds", pybind11::overload_cast<const FloatDPBoundsVector&>(&NeuralValidatedEvaluator::bounds, pybind11::const_), pybind11::arg("input_bounds"))
        .def("bounds", pybind11::overload_cast<const FloatDPBallVector&>(&NeuralValidatedEvaluator::bounds, pybind11::const_), pybind11::arg("input_balls"))
        .def("taylor", [](const NeuralValidatedEvaluator& evaluator, const pybind11::list& inputs) { return taylor_models_to_python(evaluator.taylor(taylor_models_from_python(inputs))); }, pybind11::arg("inputs"));

    module.def("neural_validated_bounds",
               &neural_validated_bounds,
               pybind11::arg("snapshot"), pybind11::arg("input_box"));
}
