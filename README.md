# Hypernetwork

A neural network that generates another neural network. The target network is never trained — a second network (the hypernetwork) outputs every one of its weights and biases, and gradients flow back through the generated parameters into the generator.

## How it works

- **The task:** classify whether a point (x, y) lies inside a shape. The shape is an input too: circle (Euclidean distance), square (max norm), or diamond (Manhattan distance), plus a radius. The input is 4 numbers: `x, y, radius, shape` (shape encoded as -1 / 0 / +1).
- **Target network:** 4 → 16 → 1, tanh hidden layer, sigmoid output (probability the point is inside). It has 97 parameters total — and owns none of them.
- **Parameter network (the hypernetwork):** 4 → 32 → 32 → 97, ReLU hidden layers, linear output. Its 97 outputs are copied directly into the target network's weight matrices and bias vectors.
- **Every point gets its own network:** both networks see the same input, so the generator produces a fresh target network for each individual point. There is no single classifier — there is a field of generated classifiers, one per input.
- **Training is backprop through the generated weights:** run the generator, load its output into the target, run the target, backprop the error (prediction - label) through the target to get gradients with respect to its weights and biases, flatten those gradients in the same order the parameters were generated, and use them as the output gradient for the generator. The generator updates; the target's gradients are thrown away. Only the generator learns.
- **Optimization:** online SGD, one sample per step, learning rate 0.001, 120,000 steps by default.
- **Data:** random points in [-1, 1]^2 with radius 0.30-0.85. The training sampler oversamples points near the shape boundary and balances inside/outside labels. After training, accuracy is measured on a held-out set of 3,000 fresh samples and printed.
- **Demo:** an animated terminal visualization. For each shape, the radius breathes in and out while the screen shows the input, a heatmap of the 97 generated parameters, and a 32x16 grid where every cell is classified by its own freshly generated network. Flags: `--steps N`, `--frames N`, `--fps N`, `--wait`, `--no-color`.

## Build and run

```bash
cmake -B build
cmake --build build
./build/Hypernetwork
```

Requires CMake 4.4+ and a C++26 compiler (uses `std::mdspan`).

## Files

- `main.cpp` — data generation, training loop, terminal visualization
- `hypernetwork.cpp` / `hypernetwork.hpp` — wires the generator to the target: parameter counting, loading generated parameters into the target, and the two-stage backprop in `fit()`
- `neural_network.cpp` / `neural_network.hpp` — the underlying MLP (forward, backprop, `std::mdspan` matrix ops, He / Xavier initialization)
