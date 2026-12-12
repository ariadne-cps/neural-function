/***************************************************************************
 *            neural_function_module.cpp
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

/** @file python/bindings/neural_function_module.cpp
 *  @brief Register the Neural Function Python module.
 */

#include "pybind11.hpp"

void neural_function_submodule(pybind11::module& module);

void neural_function_module(pybind11::module& module) {
    neural_function_submodule(module);
}
