//
// Created by cartercpp on 11/27/26.
//

#pragma once

#include <vector>
#include <cstddef>
#include "neural_network.hpp"

class hypernetwork
{
public:

    // CONSTRUCTORS

    explicit hypernetwork(
        const std::vector<std::size_t>& targetNetworkLayerSizes,
        const std::vector<ACTIVATION_FUNCTION>& targetNetworkActivationFunctions,
        const std::vector<std::size_t>& parameterNetworkHiddenLayerSizes,
        float learningRate
    );

    // METHODS

    const neural_network& target_network() const noexcept;
    std::vector<float> predict(const std::vector<float>& input);
    void fit(const std::vector<float>& input, const std::vector<float>& target);

private:

    void set_target_parameters(const std::vector<float>& parameters);

    neural_network m_parameterNetwork,
                   m_targetNetwork;
};