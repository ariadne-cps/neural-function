find_library(ARIADNE_NEURAL_FUNCTION_LIBRARY
    NAMES ariadne-neural-function)
find_path(ARIADNE_NEURAL_FUNCTION_INCLUDE_DIR
    ariadne-neural-function.hpp
    PATH_SUFFIXES ariadne-neural-function)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(AriadneNeuralFunction DEFAULT_MSG
    ARIADNE_NEURAL_FUNCTION_LIBRARY
    ARIADNE_NEURAL_FUNCTION_INCLUDE_DIR
)

if(AriadneNeuralFunction_FOUND)
    get_filename_component(ARIADNE_NEURAL_FUNCTION_INCLUDE_PARENT_DIR
        "${ARIADNE_NEURAL_FUNCTION_INCLUDE_DIR}" DIRECTORY)
    if(NOT TARGET AriadneNeuralFunction::ariadne-neural-function)
        add_library(AriadneNeuralFunction::ariadne-neural-function UNKNOWN IMPORTED)
        set_target_properties(AriadneNeuralFunction::ariadne-neural-function PROPERTIES
            IMPORTED_LOCATION "${ARIADNE_NEURAL_FUNCTION_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES
                "${ARIADNE_NEURAL_FUNCTION_INCLUDE_PARENT_DIR};${ARIADNE_NEURAL_FUNCTION_INCLUDE_DIR}"
        )
    endif()
endif()
