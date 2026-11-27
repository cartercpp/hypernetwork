cmake_minimum_required(VERSION 4.4)
project(Hypernetwork)

set(CMAKE_CXX_STANDARD 26)

add_executable(Hypernetwork main.cpp
        neural_network.hpp
        neural_network.cpp
        hypernetwork.hpp
        hypernetwork.cpp)
