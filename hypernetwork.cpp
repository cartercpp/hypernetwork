//
// Created by cartercpp on 11/27/26.
//

#include "hypernetwork.hpp"
#include <vector>
#include <algorithm>
#include <cstddef>
#include "neural_network.hpp"

hypernetwork::hypernetwork(
    const std::vector<std::size_t>& targetNetworkLayerSizes,
    const std::vector<ACTIVATION_FUNCTION>& targetNetworkActivationFunctions,
    const std::vector<std::size_t>& parameterNetworkHiddenLayerSizes,
    float learningRate
)
    : m_targetNetwork{targetNetworkLayerSizes, targetNetworkActivationFunctions, learningRate}
{
    std::size_t targetNetworkParameters = 0;
    for (std::size_t layer = 1; layer < targetNetworkLayerSizes.size(); ++layer)
    {
        const std::size_t layerSize = targetNetworkLayerSizes[layer],
                          prevLayerSize = targetNetworkLayerSizes[layer - 1];

        targetNetworkParameters += layerSize * prevLayerSize + layerSize;
    }

    std::vector<std::size_t> parameterNetworkLayerSizes{parameterNetworkHiddenLayerSizes};
    parameterNetworkLayerSizes.insert(parameterNetworkLayerSizes.begin(), targetNetworkLayerSizes[0]);
    parameterNetworkLayerSizes.push_back(targetNetworkParameters);

    std::vector<ACTIVATION_FUNCTION> parameterNetworkActivationFunctions(
        parameterNetworkHiddenLayerSizes.size() + 1,
        ACTIVATION_FUNCTION::RELU
    );
    parameterNetworkActivationFunctions.back() = ACTIVATION_FUNCTION::LINEAR;

    m_parameterNetwork = neural_network{
        parameterNetworkLayerSizes,
        parameterNetworkActivationFunctions,
        learningRate
    };
}

void hypernetwork::set_target_parameters(const std::vector<float>& parameters)
{
    std::size_t start = 0;
    for (std::size_t layer = 1; layer < m_targetNetwork.layer_sizes().size(); ++layer)
    {
        const std::size_t layerSize = m_targetNetwork.layer_sizes()[layer],
                          prevLayerSize = m_targetNetwork.layer_sizes()[layer - 1];

        std::copy_n(parameters.begin() + start, layerSize * prevLayerSize, m_targetNetwork.weights()[layer - 1].begin());
        start += layerSize * prevLayerSize;

        std::copy_n(parameters.begin() + start, layerSize, m_targetNetwork.biases()[layer - 1].begin());
        start += layerSize;
    }
}

std::vector<float> hypernetwork::predict(const std::vector<float>& input)
{
    set_target_parameters(m_parameterNetwork.forward(input).back());
    return m_targetNetwork.forward(input).back();
}

void hypernetwork::fit(const std::vector<float>& input, const std::vector<float>& target)
{
    const std::vector<std::vector<float>> parameterNetworkActivations{m_parameterNetwork.forward(input)};
    set_target_parameters(parameterNetworkActivations.back());

    const std::vector<std::vector<float>> targetNetworkActivations{m_targetNetwork.forward(input)};
    const std::vector<float>& prediction{targetNetworkActivations.back()};
    const std::vector<float> predictionError = [&]() {
        std::vector<float> error(prediction.size(), 0.0f);
        for (std::size_t i = 0; i < prediction.size(); ++i)
            error[i] = prediction[i] - target[i];

        return error;
    }();

    m_targetNetwork.backward(
        targetNetworkActivations,
        predictionError,
        false
    );

    const std::vector<std::vector<float>>& targetNetworkWeightGradients{m_targetNetwork.weight_gradients()};
    const std::vector<std::vector<float>>& targetNetworkBiasGradients{m_targetNetwork.bias_gradients()};

    std::vector<float> gradient;
    gradient.reserve(parameterNetworkActivations.back().size());

    for (std::size_t i = 0; i < targetNetworkWeightGradients.size(); ++i)
    {
        gradient.insert(gradient.end(), targetNetworkWeightGradients[i].begin(), targetNetworkWeightGradients[i].end());
        gradient.insert(gradient.end(), targetNetworkBiasGradients[i].begin(), targetNetworkBiasGradients[i].end());
    }

    m_parameterNetwork.backward(
        parameterNetworkActivations,
        gradient,
        false
    );
    m_parameterNetwork.update_weights_and_biases();
    m_targetNetwork.zero_gradients();
}

const neural_network& hypernetwork::target_network() const noexcept
{
    return m_targetNetwork;
}