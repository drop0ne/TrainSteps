#include "trainsteps.hpp"
#include <iostream>

int main() {
    trainsteps::Accumulator window(2);
    window.add({1, 4}, 3);
    window.add({5, -4}, 1);
    const auto g = window.mean();
    const auto rate = trainsteps::learning_rate(0, 0.1, 2, 4, 0.01);
    std::cout << "C++ " << g[0] << ' ' << g[1] << ' ' << rate << '\n';
    return g[0] != 2 || g[1] != 2 || rate != 0.05;
}
