#pragma once

#include <vector>

struct ShipHydro {
    double m;
    double izz;
    double width;
    double x_dot_u;
    double y_dot_v;
    double x_u;
    double x_uu;
    double y_v;
    double y_vv;
    double n_r;
    double n_rr;
    double min_thrust;
    double max_thrust;
    double pass_clearance;
};

// Nonlinear MPC solved with CasADi / IPOPT. Kept out of the libtorch
// translation unit because the two headers both define std::operator<< for pairs.
class MpcSolver {
public:
    static constexpr int kMaxObs = 5;
    static constexpr int kMaxVir = 8;

    MpcSolver();
    ~MpcSolver();

    void build(const ShipHydro& model, int horizon, double step);
    int blocks() const;
    void solve(const double* parameters, int count, float& left, float& right,
               double& milliseconds, bool& success);

private:
    struct Impl;
    Impl* impl_;
};
