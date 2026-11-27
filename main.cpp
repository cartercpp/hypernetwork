#include "hypernetwork.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int width = 36;
constexpr int columns = 32;
constexpr int rows = 16;
constexpr int probeColumn = 23;
constexpr int probeRow = 6;
constexpr int hidden = 16;
constexpr int heatmapColumns = 14;
constexpr float pi = std::numbers::pi_v<float>;
constexpr std::array<const char*, 3> shapeNames{"CIRCLE", "SQUARE", "DIAMOND"};
constexpr const char* reset = "\033[0m";
constexpr const char* yellow = "\033[38;2;255;214;90m";
constexpr const char* green = "\033[38;2;53;226;151m";
constexpr const char* white = "\033[38;2;235;242;250m";

struct Sample {
    float x, y, radius;
    int shape;

    std::vector<float> input() const {
        return {x, y, radius, static_cast<float>(shape - 1)};
    }

    float distance() const {
        if (shape == 0) return std::hypot(x, y);
        if (shape == 1) return std::max(std::abs(x), std::abs(y));
        return std::abs(x) + std::abs(y);
    }

    float label() const { return distance() <= radius ? 1.f : 0.f; }
};

Sample grid_point(int col, int row, float radius, int shape) {
    return {-1.f + (col + .5f) * 2.f / columns,
             1.f - (row + .5f) * 2.f / rows, radius, shape};
}

Sample random_sample(std::mt19937& rng, bool training) {
    std::uniform_real_distribution<float> coord(-1.f, 1.f), radius(.30f, .85f), unit(0.f, 1.f);
    std::uniform_int_distribution<int> shapeDist(0, 2);
    const int shape = shapeDist(rng);
    const float r = radius(rng);
    const float mode = training ? unit(rng) : 0.f;
    const bool wantInside = unit(rng) < .5f;

    // Include extra examples near the shape boundary and balance the labels.
    if (mode > .7f) {
        const float angle = coord(rng) * pi;
        Sample p{std::cos(angle), std::sin(angle), r, shape};
        const float factor = (r + .10f * coord(rng)) / p.distance();
        p.x *= factor;
        p.y *= factor;
        return p;
    }
    while (true) {
        Sample p{coord(rng), coord(rng), r, shape};
        if (mode < .3f || (p.label() > .5f) == wantInside) return p;
    }
}

float accuracy(hypernetwork& model, const std::vector<Sample>& test) {
    int correct = 0;
    for (const auto& p : test) {
        const float prediction = model.predict(p.input())[0];
        if (!std::isfinite(prediction))
            throw std::runtime_error("Non-finite prediction; try a lower learning rate.");
        correct += (prediction >= .5f) == (p.label() > .5f);
    }
    return static_cast<float>(correct) / test.size();
}

std::vector<float> generated_parameters(const neural_network& network) {
    std::vector<float> values;
    for (std::size_t layer = 0; layer < network.weights().size(); ++layer) {
        values.insert(values.end(), network.weights()[layer].begin(), network.weights()[layer].end());
        values.insert(values.end(), network.biases()[layer].begin(), network.biases()[layer].end());
    }
    return values;
}

// One fixed color scale for every frame, calibrated on the highlighted point.
float heatmap_scale(hypernetwork& model) {
    std::vector<float> magnitudes;
    for (int shape = 0; shape < 3; ++shape)
        for (int i = 0; i <= 20; ++i) {
            const float radius = .35f + .50f * i / 20.f;
            (void)model.predict(grid_point(probeColumn, probeRow, radius, shape).input());
            for (float value : generated_parameters(model.target_network()))
                magnitudes.push_back(std::abs(value));
        }
    std::sort(magnitudes.begin(), magnitudes.end());
    return std::max(.001f, magnitudes[static_cast<std::size_t>(.95 * (magnitudes.size() - 1))]);
}

std::string number(float x, int precision = 2) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << x;
    return out.str();
}

void center(std::ostream& out, const std::string& text, bool color, const char* style = white) {
    out << std::string(std::max(0, (width - static_cast<int>(text.size())) / 2), ' ');
    if (color) out << style;
    out << text;
    if (color) out << reset;
    out << '\n';
}

void arrow(std::ostream& out, bool color) {
    out << std::string((width - 1) / 2, ' ');
    out << (color ? "\033[38;2;180;192;210m↓\033[0m" : "v") << '\n';
}

void background(std::ostream& out, int r, int g, int b) {
    out << "\033[48;2;" << r << ';' << g << ';' << b << 'm';
}

void weight_cell(std::ostream& out, float value, float scale, bool color) {
    const float t = std::clamp(std::abs(value) / scale, 0.f, 1.f);
    if (!color) {
        out << (value < 0 ? '-' : '+') << "0123456789"[static_cast<int>(9 * t)];
        return;
    }
    if (value < 0) background(out, 19 + int(20*t), 24 + int(112*t), 34 + int(221*t));
    else background(out, 19 + int(236*t), 24 + int(111*t), 34 + int(12*t));
    out << "  " << reset;
}

struct Terminal {
    bool color;
    explicit Terminal(bool enabled) : color(enabled) {
        if (color) std::cout << "\033[2J\033[H\033[?25l" << std::flush;
    }
    ~Terminal() {
        if (color) std::cout << reset << "\033[?25h" << std::flush;
    }
};

void render(hypernetwork& model, int shape, float radius, float scale, bool color) {
    const Sample probe = grid_point(probeColumn, probeRow, radius, shape);
    const float prediction = model.predict(probe.input())[0];
    // Capture the actual generated parameters BEFORE predicting the other pixels.
    const auto parameters = generated_parameters(model.target_network());
    if (!std::isfinite(prediction)) throw std::runtime_error("Non-finite prediction.");

    std::ostringstream out;
    center(out, "H Y P E R N E T W O R K", color, "\033[1;38;2;235;242;250m");
    center(out, "A network that generates networks", color);
    out << '\n';

    center(out, "INPUT", color, yellow);
    center(out, std::string(shapeNames[shape]) + "  |  Radius " + number(radius), color);
    center(out, "Point (" + number(probe.x) + ", " + number(probe.y) + ")", color, yellow);
    arrow(out, color);
    center(out, "PARAMETER GENERATOR", color);
    arrow(out, color);
    center(out, std::to_string(parameters.size()) + " GENERATED WEIGHTS + BIASES", color);

    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (i % heatmapColumns == 0) out << std::string((width - 2*heatmapColumns) / 2, ' ');
        if (!std::isfinite(parameters[i])) throw std::runtime_error("Non-finite generated parameter.");
        weight_cell(out, parameters[i], scale, color);
        if ((i + 1) % heatmapColumns == 0 || i + 1 == parameters.size()) out << '\n';
    }
    out << "     ";
    weight_cell(out, -scale, scale, color); out << " Negative   ";
    weight_cell(out, scale, scale, color); out << " Positive\n";
    arrow(out, color);
    center(out, "TARGET NETWORK + SAME INPUT", color);
    arrow(out, color);
    const bool inside = prediction >= .5f;
    center(out, std::string("PREDICTION: ") + (inside ? "INSIDE" : "OUTSIDE"), color, inside ? green : white);
    center(out, number(prediction * 100.f, 0) + "% probability of being inside", color);
    out << '\n';
    center(out, "PREDICTIONS ACROSS ALL POINTS", color);

    // Each pixel gets its OWN generated parameters. No analytic shape is drawn.
    for (int row = 0; row < rows; ++row) {
        out << std::string((width - columns) / 2, ' ');
        for (int col = 0; col < columns; ++col) {
            const bool selected = col == probeColumn && row == probeRow;
            const float p = selected ? prediction : model.predict(grid_point(col, row, radius, shape).input())[0];
            if (!std::isfinite(p)) throw std::runtime_error("Non-finite prediction.");
            if (!color) {
                out << (selected ? '+' : p >= .5f ? '#' : '.');
            } else if (selected) {
                background(out, 255, 214, 90);
                out << "\033[38;2;15;20;25m+" << reset;
            } else {
                if (p >= .5f) background(out, 39, 208, 139);
                else background(out, 16, 24, 36);
                out << ' ' << reset;
            }
        }
        out << '\n';
    }
    center(out, color ? "Green = inside  |  + = input" : "# = inside  |  + = input", color, yellow);

    if (color) {
        // Overwrite the same screen rather than scrolling or clearing each frame.
        std::string frame = "\033[H";
        for (char c : out.str()) {
            if (c == '\n') frame += "\033[K";
            frame += c;
        }
        std::cout << frame << "\033[J" << std::flush;
    } else {
        std::cout << out.str() << '\n' << std::flush;
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        int steps = 120000, framesPerShape = 80, fps = 15;
        bool color = true, wait = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto value = [&]() {
                if (++i >= argc) throw std::runtime_error("Missing value for " + arg);
                return std::stoi(argv[i]);
            };
            if (arg == "--steps") steps = value();
            else if (arg == "--frames") framesPerShape = value();
            else if (arg == "--fps") fps = value();
            else if (arg == "--wait") wait = true;
            else if (arg == "--no-color") color = false;
            else if (arg == "--help") {
                std::cout << "Usage: ./Hypernetwork [--steps N] [--frames N per shape] [--fps N] [--wait] [--no-color]\n";
                return 0;
            } else throw std::runtime_error("Unknown argument: " + arg);
        }
        if (steps < 0 || framesPerShape < 0 || fps < 0)
            throw std::runtime_error("Arguments must be nonnegative.");

        hypernetwork model({4, hidden, 1},
                           {ACTIVATION_FUNCTION::TANH, ACTIVATION_FUNCTION::SIGMOID},
                           {32, 32}, .001f);
        std::mt19937 trainRng(42), testRng(1729);
        std::vector<Sample> test;
        for (int i = 0; i < 3000; ++i) test.push_back(random_sample(testRng, false));
        std::cerr << "Training hypernetwork...\n";
        for (int i = 1; i <= steps; ++i) {
            const auto p = random_sample(trainRng, true);
            model.fit(p.input(), {p.label()});
            if (i % 10000 == 0 || i == steps)
                std::cerr << '\r' << i << '/' << steps << " training samples" << std::flush;
        }
        std::cerr << "\nHeld-out accuracy: " << number(accuracy(model, test) * 100, 1) << "%\n";
        if (framesPerShape == 0) return 0;
        const float scale = heatmap_scale(model);
        if (wait) {
            std::cerr << "Press Enter to start the demo..." << std::flush;
            std::cin.get();
        }
        Terminal terminal(color);
        for (int shape = 0; shape < 3; ++shape)
            for (int f = 0; f < framesPerShape; ++f) {
                const auto start = std::chrono::steady_clock::now();
                // Change only radius during each scene; the input point stays fixed.
                const float radius = .60f - .25f * std::cos(2.f * pi * f / std::max(1, framesPerShape));
                render(model, shape, radius, scale, color);
                if (fps > 0) std::this_thread::sleep_until(start + std::chrono::duration<double>(1.0 / fps));
            }
    } catch (const std::exception& e) {
        std::cerr << "\nError: " << e.what() << '\n';
        return 1;
    }
}