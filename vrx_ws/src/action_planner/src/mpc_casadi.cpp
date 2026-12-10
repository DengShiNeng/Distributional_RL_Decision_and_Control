#undef _GLIBCXX_USE_CXX11_ABI
#define _GLIBCXX_USE_CXX11_ABI 0

#include "mpc_casadi.hpp"

#include <casadi/casadi.hpp>

#include <algorithm>
#include <chrono>
#include <stdexcept>

struct MpcSolver::Impl {
    casadi::Function solver;
    std::vector<double> warm;
    std::vector<double> lb;
    std::vector<double> ub;
    int blocks = 1;
    bool ready = false;
};

MpcSolver::MpcSolver() : impl_(new Impl) {}

MpcSolver::~MpcSolver() {
    delete impl_;
}

int MpcSolver::blocks() const {
    return impl_->blocks;
}

void MpcSolver::build(const ShipHydro& model, int horizon, double step) {
    const int T = std::max(1, horizon);
    impl_->blocks = std::max(1, std::min(6, T));
    const int n_blocks = impl_->blocks;
    const double dt = step;
    const double Minv_u = 1.0 / (model.m - model.x_dot_u);
    const double Minv_v = 1.0 / (model.m - model.y_dot_v);
    // n_r is the signed yaw-drag coefficient. Mzz = Izz - n_r.
    const double Minv_r = 1.0 / (model.izz - model.n_r);

    casadi::MX U = casadi::MX::sym("U", 2, n_blocks);
    casadi::MX u0 = casadi::MX::sym("u0");
    casadi::MX v0 = casadi::MX::sym("v0");
    casadi::MX r0 = casadi::MX::sym("r0");
    casadi::MX goal = casadi::MX::sym("goal", 2);
    casadi::MX rself = casadi::MX::sym("rself");
    casadi::MX obs = casadi::MX::sym("obs", 6, kMaxObs);
    casadi::MX vir = casadi::MX::sym("vir", 6, kMaxVir);
    casadi::MX thrust0 = casadi::MX::sym("thrust0", 2);

    casadi::MX u = u0;
    casadi::MX v = v0;
    casadi::MX r = r0;
    casadi::MX psi = 0;
    casadi::MX xm = 0;
    casadi::MX ym = 0;
    casadi::MX cost = 0;
    casadi::MX prev = thrust0;
    casadi::MX gx = goal(0);
    casadi::MX gy = goal(1);
    casadi::MX gdist = casadi::MX::fmax(casadi::MX::sqrt(gx * gx + gy * gy), 1e-3);
    casadi::MX ghx = gx / gdist;
    casadi::MX ghy = gy / gdist;
    const double safe = 6.0;
    const double clear = model.pass_clearance;
    const casadi::MX zero = 0;

    for(int k = 0; k < T; k++){
        int b = std::min(k * n_blocks / T, n_blocks - 1);
        casadi::MX lt = U(0, b);
        casadi::MX rt = U(1, b);
        casadi::MX Du = (-model.x_u) * u + (-model.x_uu * casadi::MX::abs(u)) * u;
        casadi::MX Dv = (-model.y_v) * v + (-model.y_vv * casadi::MX::abs(v)) * v
                        + (-model.x_dot_u * u) * r;
        casadi::MX Dr = (-model.n_r) * r + (-model.n_rr * casadi::MX::abs(r)) * r
                        + (model.x_dot_u * u) * v;
        casadi::MX b0 = (model.m * r) * v - Du;
        casadi::MX b1 = -(model.m * r) * u - Dv;
        casadi::MX b2 = -Dr;
        u = u + Minv_u * (b0 + lt + rt) * dt;
        v = v + Minv_v * b1 * dt;
        r = r + Minv_r * (b2 + (lt - rt) * model.width / 2.0) * dt;
        psi = psi + r * dt;
        casadi::MX c = casadi::MX::cos(psi);
        casadi::MX s = casadi::MX::sin(psi);
        xm = xm + (u * c - v * s) * dt;
        ym = ym + (u * s + v * c) * dt;
        casadi::MX rx = xm;
        casadi::MX ry = -ym;
        double tstep = (k + 1) * dt;
        for(int i = 0; i < kMaxObs; i++){
            casadi::MX dx = rx - (obs(0, i) + tstep * obs(2, i));
            casadi::MX dy = ry - (obs(1, i) + tstep * obs(3, i));
            casadi::MX gap = casadi::MX::sqrt(dx * dx + dy * dy + 1e-6) - rself - obs(4, i) - clear;
            casadi::MX viol = casadi::MX::fmax(zero, casadi::MX(safe) - gap);
            casadi::MX hit = casadi::MX::fmax(zero, -gap);
            cost = cost + obs(5, i) * (2.0 * casadi::MX::sq(viol) + 100.0 * casadi::MX::sq(hit));
        }
        for(int i = 0; i < kMaxVir; i++){
            casadi::MX dx = rx - (vir(0, i) + tstep * vir(2, i));
            casadi::MX dy = ry - (vir(1, i) + tstep * vir(3, i));
            casadi::MX gap = casadi::MX::sq(dx) + casadi::MX::sq(dy);
            gap = casadi::MX::sqrt(gap + 1e-6) - rself - vir(4, i);
            casadi::MX hit = casadi::MX::fmax(zero, -gap);
            cost = cost + vir(5, i) * 15.0 * casadi::MX::sq(hit);
        }
        casadi::MX vx = u * c - v * s;
        casadi::MX vy = -(u * s + v * c);
        cost = cost - 4.0 * (ghx * vx + ghy * vy) * dt;
        cost = cost + 6.0 * casadi::MX::sq(casadi::MX::fmax(zero, -u));
        casadi::MX dlt = lt - prev(0);
        casadi::MX drt = rt - prev(1);
        cost = cost + 1e-5 * (casadi::MX::sq(dlt) + casadi::MX::sq(drt));
        prev = casadi::MX::vertcat({lt, rt});
    }

    casadi::MX distN = casadi::MX::sqrt(casadi::MX::sq(gx - xm) + casadi::MX::sq(gy + ym) + 1e-6);
    casadi::MX heading = -psi;
    casadi::MX goal_angle = casadi::MX::atan2(gy, gx);
    casadi::MX ad = casadi::MX::atan2(casadi::MX::sin(heading - goal_angle),
                                      casadi::MX::cos(heading - goal_angle));
    cost = cost + 6.0 * distN + 4.0 * casadi::MX::abs(ad);

    casadi::MX decision = casadi::MX::reshape(U, 2 * n_blocks, 1);
    std::vector<casadi::MX> pieces = {
        u0, v0, r0, goal, rself, thrust0,
        casadi::MX::reshape(obs, 6 * kMaxObs, 1),
        casadi::MX::reshape(vir, 6 * kMaxVir, 1)
    };
    casadi::MXDict nlp;
    nlp["x"] = decision;
    nlp["f"] = cost;
    nlp["p"] = casadi::MX::vertcat(pieces);
    casadi::Dict opts;
    opts["ipopt.print_level"] = 0;
    opts["ipopt.sb"] = "yes";
    opts["print_time"] = false;
    opts["ipopt.max_iter"] = 40;
    opts["ipopt.max_cpu_time"] = 0.12;
    opts["ipopt.tol"] = 1e-3;
    opts["ipopt.acceptable_tol"] = 1e-2;
    opts["ipopt.acceptable_iter"] = 3;
    impl_->solver = casadi::nlpsol("ship_mpc", "ipopt", nlp, opts);
    impl_->lb.assign(2 * n_blocks, model.min_thrust);
    impl_->ub.assign(2 * n_blocks, model.max_thrust);
    impl_->warm.clear();
    for(int b = 0; b < n_blocks; b++){
        impl_->warm.push_back(700.0);
        impl_->warm.push_back(250.0);
    }
    impl_->ready = true;
}

void MpcSolver::solve(const double* parameters, int count, float& left, float& right,
                      double& milliseconds, bool& success) {
    if(!impl_->ready){
        throw std::runtime_error("MPC solver is not built");
    }
    auto t0 = std::chrono::steady_clock::now();
    casadi::DMDict arg;
    arg["x0"] = casadi::DM(impl_->warm);
    arg["lbx"] = casadi::DM(impl_->lb);
    arg["ubx"] = casadi::DM(impl_->ub);
    arg["p"] = casadi::DM(std::vector<double>(parameters, parameters + count));
    casadi::DMDict res = impl_->solver(arg);
    auto sol = res.at("x").get_elements();
    success = false;
    try {
        success = impl_->solver.stats().at("success").to_bool();
    } catch (const std::exception&) {
        success = false;
    }
    if(sol.size() >= 2){
        left = static_cast<float>(sol[0]);
        right = static_cast<float>(sol[1]);
        if(success) impl_->warm = sol;
    }
    milliseconds = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}
