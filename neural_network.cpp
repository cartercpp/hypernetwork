//
// Created by cartercpp on 11/27/26.
//

#include "neural_network.hpp"
#include <vector>
#include <mdspan>
#include <ranges>
#include <utility>
#include <algorithm>
#include <random>
#include <cstddef>
#include <cmath>

float neural_network::Relu(float x) noexcept
{
    return (x > 0.0f) ? x : 0.0f;
}

float neural_network::ReluDerivative(float x) noexcept
{
    return (x > 0.0f) ? 1.0f : 0.0f;
}

float neural_network::Sigmoid(float x) noexcept
{
    return 1.0f / (1.0f + std::exp(-x));
}

float neural_network::SigmoidDerivative(float x) noexcept
{
    return x * (1.0f - x);
}

std::vector<float> neural_network::OuterProduct(const std::vector<float>& lArg, const std::vector<float>& rArg)
{
    const std::size_t rows = lArg.size(),
                      columns = rArg.size();

    std::vector<float> output(rows * columns, 0.0f);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            std::mdspan(output.data(), rows, columns)[row, column] = lArg[row] * rArg[column];

    return output;
}

std::vector<float> neural_network::MatrixMatrix(Matrix lArg, Matrix rArg)
{
    const std::size_t rows = lArg.extent(0),
                      columns = rArg.extent(1),
                      iterCount = lArg.extent(1);

    std::vector<float> output(rows * columns, 0.0f);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            for (std::size_t iter = 0; iter < iterCount; ++iter)
                std::mdspan(output.data(), rows, columns)[row, column] += lArg[row, iter] * rArg[iter, column];

    return output;
}

std::vector<float> neural_network::MatrixVector(Matrix mat, const std::vector<float>& vec)
{
    const std::size_t rows = mat.extent(0),
                      iterCount = vec.size();

    std::vector<float> output(rows, 0.0f);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t iter = 0; iter < iterCount; ++iter)
            output[row] += mat[row, iter] * vec[iter];

    return output;
}

std::vector<float> neural_network::VectorMatrix(const std::vector<float>& vec, Matrix mat)
{
    const std::size_t columns = mat.extent(1),
                      iterCount = vec.size();

    std::vector<float> output(columns, 0.0f);
    for (std::size_t column = 0; column < columns; ++column)
        for (std::size_t iter = 0; iter < iterCount; ++iter)
            output[column] += vec[iter] * mat[iter, column];

    return output;
}

std::vector<std::vector<float>> neural_network::forward(const std::vector<float>& input) const
{
    std::vector<std::vector<float>> activations;
    activations.reserve(m_layerSizes.size());
    activations.push_back(input);

    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
    {
        std::vector<float> layerActivations = MatrixVector(
            Matrix{m_weights[weightIndex].data(), m_layerSizes[weightIndex + 1], m_layerSizes[weightIndex]},
            activations[weightIndex]
        );

        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
            layerActivations[neuron] += m_biases[weightIndex][neuron];

        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
            switch (m_activationFunctions[weightIndex])
            {
                case ACTIVATION_FUNCTION::RELU:
                    layerActivations[neuron] = Relu(layerActivations[neuron]);
                    break;
                case ACTIVATION_FUNCTION::SIGMOID:
                    layerActivations[neuron] = Sigmoid(layerActivations[neuron]);
                    break;
                case ACTIVATION_FUNCTION::TANH:
                    layerActivations[neuron] = std::tanh(layerActivations[neuron]);
                    break;
            }

        activations.emplace_back(std::move(layerActivations));
    }

    return activations;
}

std::vector<float> neural_network::backward(
    const std::vector<std::vector<float>>& activations,
    std::vector<float> gradient,
    bool gradientIsWrtPreactivation
)
{
    for (std::size_t weightIndex = m_weights.size(); weightIndex-- > 0;)
    {
        if ((weightIndex < m_weights.size() - 1) || !gradientIsWrtPreactivation)
            for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
                switch (m_activationFunctions[weightIndex])
                {
                    case ACTIVATION_FUNCTION::RELU:
                        gradient[neuron] *= ReluDerivative(activations[weightIndex + 1][neuron]);
                        break;
                    case ACTIVATION_FUNCTION::TANH:
                        gradient[neuron]
                            *= 1 - activations[weightIndex + 1][neuron] * activations[weightIndex + 1][neuron];
                        break;
                    case ACTIVATION_FUNCTION::SIGMOID:
                        gradient[neuron] *= SigmoidDerivative(activations[weightIndex + 1][neuron]);
                        break;
                }

        const std::vector<float> weightGradient = OuterProduct(
            gradient,
            activations[weightIndex]
        );
        const std::size_t rows = m_layerSizes[weightIndex + 1],
                          columns = m_layerSizes[weightIndex];

        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; ++column)
                std::mdspan(m_weightGradients[weightIndex].data(), rows, columns)[row, column]
                    += std::mdspan(weightGradient.data(), rows, columns)[row, column];

        for (std::size_t neuron = 0; neuron < m_layerSizes[weightIndex + 1]; ++neuron)
            m_biasGradients[weightIndex][neuron] += gradient[neuron];

        gradient = VectorMatrix(
            gradient,
            Matrix{m_weights[weightIndex].data(), rows, columns}
        );
    }

    return gradient;
}

void neural_network::update_weights_and_biases()
{
    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
    {
        const std::size_t rows = m_layerSizes[weightIndex + 1],
                          columns = m_layerSizes[weightIndex];

        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; ++column)
                std::mdspan(m_weights[weightIndex].data(), rows, columns)[row, column]
                -= m_learningRate * std::mdspan(m_weightGradients[weightIndex].data(), rows, columns)[row, column];

        for (std::size_t i = 0; i < rows; ++i)
            m_biases[weightIndex][i] -= m_learningRate * m_biasGradients[weightIndex][i];
    }

    zero_gradients();
}

void neural_network::zero_gradients()
{
    for (std::size_t weightIndex = 0; weightIndex < m_weights.size(); ++weightIndex)
    {
        std::ranges::for_each(m_weightGradients[weightIndex], [](float& gradientRef){gradientRef = 0.0f;});
        std::ranges::for_each(m_biasGradients[weightIndex], [](float& gradientRef){gradientRef = 0.0f;});
    }
}

neural_network::neural_network(
    const std::vector<std::size_t>& layerSizes,
    const std::vector<ACTIVATION_FUNCTION>& activationFunctions,
    float learningRate
)
    : m_layerSizes{layerSizes},
    m_activationFunctions{activationFunctions},
    m_learningRate{learningRate}
{
    m_weights.reserve(m_layerSizes.size() - 1);
    m_weightGradients.reserve(m_layerSizes.size() - 1);
    m_biases.reserve(m_layerSizes.size() - 1);
    m_biasGradients.reserve(m_layerSizes.size() - 1);

    std::mt19937_64 rng{std::random_device{}()};

    for (std::size_t layer = 1; layer < m_layerSizes.size(); ++layer)
    {
        const std::size_t layerSize = m_layerSizes[layer],
                          prevLayerSize = m_layerSizes[layer - 1];

        std::vector<float> weights(layerSize * prevLayerSize, 0.0f);

        switch (m_activationFunctions[layer - 1])
        {
            case ACTIVATION_FUNCTION::RELU:
            {
                std::normal_distribution<float> weightDist(0.0f, std::sqrtf(2.0f / static_cast<float>(prevLayerSize)));
                std::ranges::for_each(weights, [&](float& weightRef){weightRef = weightDist(rng);});
                break;
            }
            case ACTIVATION_FUNCTION::TANH:
            case ACTIVATION_FUNCTION::LINEAR:
            case ACTIVATION_FUNCTION::SIGMOID:
            {
                const float limit = std::sqrtf(6.0f / static_cast<float>(prevLayerSize + layerSize));
                std::uniform_real_distribution<float> weightDist(-limit, limit);
                std::ranges::for_each(weights, [&](float& weightRef){weightRef = weightDist(rng);});
                break;
            }
        }

        m_weights.emplace_back(std::move(weights));
        m_weightGradients.emplace_back(layerSize * prevLayerSize, 0.0f);
        m_biases.emplace_back(layerSize, 0.0f);
        m_biasGradients.emplace_back(layerSize, 0.0f);
    }
}

const std::vector<std::size_t>& neural_network::layer_sizes() const noexcept
{
    return m_layerSizes;
}

std::vector<std::vector<float>>& neural_network::weights() noexcept
{
    return m_weights;
}

const std::vector<std::vector<float>>& neural_network::weights() const noexcept
{
    return m_weights;
}

const std::vector<std::vector<float>>& neural_network::weight_gradients() const noexcept
{
    return m_weightGradients;
}

std::vector<std::vector<float>>& neural_network::biases() noexcept
{
    return m_biases;
}

const std::vector<std::vector<float>>& neural_network::biases() const noexcept
{
    return m_biases;
}

const std::vector<std::vector<float>>& neural_network::bias_gradients() const noexcept
{
    return m_biasGradients;
}