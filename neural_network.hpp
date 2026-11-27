//
// Created by cartercpp on 11/27/26.
//

#pragma once

#include <vector>
#include <mdspan>
#include <cstddef>

enum class ACTIVATION_FUNCTION{RELU, SIGMOID, TANH, LINEAR};

class neural_network
{
public:

    // CONSTRUCTORS

    neural_network() = default;

    explicit neural_network(
        const std::vector<std::size_t>& layerSizes,
        const std::vector<ACTIVATION_FUNCTION>& activationFunctions,
        float learningRate
    );
        //pre(layerSizes.size() >= 3)
        //pre(activationFunctions.size() == layerSizes.size() - 1)
        //pre((learningRate > 0.0f) && (learningRate < 1.0f));

    // METHODS

    std::vector<std::vector<float>> forward(const std::vector<float>& input) const;
        //pre(input.size() == m_layerSizes[0]);

    std::vector<float> backward(
        const std::vector<std::vector<float>>& activations,
        std::vector<float> gradient,
        bool gradientIsWrtPreactivation
    );
        //pre(activations.size() == m_layerSizes.size())
        //pre(gradient.size() == m_layerSizes.back());

    void zero_gradients();
    void update_weights_and_biases();

    const std::vector<std::size_t>& layer_sizes() const noexcept;
    std::vector<std::vector<float>>& weights() noexcept;
    const std::vector<std::vector<float>>& weights() const noexcept;
    const std::vector<std::vector<float>>& weight_gradients() const noexcept;
    std::vector<std::vector<float>>& biases() noexcept;
    const std::vector<std::vector<float>>& biases() const noexcept;
    const std::vector<std::vector<float>>& bias_gradients() const noexcept;

private:

    static float Relu(float x) noexcept;
    static float ReluDerivative(float x) noexcept;
    static float Sigmoid(float x) noexcept;
    static float SigmoidDerivative(float x) noexcept;
    static std::vector<float> OuterProduct(const std::vector<float>& lArg, const std::vector<float>& rArg);

    using Matrix = std::mdspan<const float, std::dextents<std::size_t, 2>>;

    static std::vector<float> MatrixMatrix(Matrix lArg, Matrix rArg);
        //pre(lArg.extent(1) == rArg.extent(0));

    static std::vector<float> MatrixVector(Matrix mat, const std::vector<float>& vec);
        //pre(mat.extent(1) == vec.size());

    static std::vector<float> VectorMatrix(const std::vector<float>& vec, Matrix mat);
        //pre(vec.size() == mat.extent(0));

    std::vector<std::vector<float>> m_weights,
                                    m_weightGradients,
                                    m_biases,
                                    m_biasGradients;
    std::vector<std::size_t> m_layerSizes;
    std::vector<ACTIVATION_FUNCTION> m_activationFunctions;
    float m_learningRate;
};