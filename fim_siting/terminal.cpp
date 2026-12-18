// Optional C++17 implementation of Mobility.terminal with the same NumPy stream.
// The Python layer builds grid geometry and scores, and handles exact target ties.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace {
using std::vector;
using index_t = std::int32_t;
using draw_fn = double (*)(void*);
using shuffle_fn = int (*)(std::int64_t*, std::size_t);

constexpr double eps = 1e-8;
constexpr double pi = 3.14159265358979323846;
constexpr int dr[] = {0, 1, 1, 1, 0, -1, -1, -1};
constexpr int dc[] = {1, 1, 0, -1, -1, -1, 0, 1};

struct Vector {
    double row = 0, col = 0;
    double length() const { return std::sqrt(row * row + col * col); }
    void add(const Vector& v) { row += v.row; col += v.col; }
};

struct Options {
    std::array<int, 8> ids{};
    std::array<double, 8> weights{};
    int size = 0;

    void append(int id, double weight) {
        ids[size] = id;
        weights[size++] = weight;
    }

    int sample(double u) const {
        if (size == 1) return ids[0];
        double sum = 0, scale = 0;
        std::array<double, 8> cumulative;
        for (int j = 0; j < size; ++j) sum += weights[j];
        for (int j = 0; j < size; ++j) {
            scale += weights[j] / sum;
            cumulative[j] = scale;
        }
        for (int j = 0; j + 1 < size; ++j)
            if (u < cumulative[j] / scale) return ids[j];
        return ids[size - 1];
    }
};

Options angles(Vector direction) {
    Options result;
    if (direction.length() <= eps) {
        for (int k = 0; k != 8; ++k) result.append(k, 0.125);
    } else {
        double v = std::atan2(direction.row, direction.col);
        if (v < 0.) v += 2 * pi;
        double sector = v / (pi / 4);
        int left = static_cast<int>(std::floor(sector));
        double fraction = sector - left;
        if (fraction < 1e-12) result.append(left % 8, 1.);
        else if (1. - fraction < 1e-12) result.append((left+1) % 8, 1.);
        else {
            result.append(left % 8, 1. - fraction);
            result.append((left+1) % 8, fraction);
        }
    }
    return result;
}

struct Packet {
    int start, cell, previous, radius_index;
    double mass;
    vector<int> visited;
    bool settled = false;
    int key() const { return 2 * cell + radius_index; }
    bool repeated() const {
        return std::count(visited.begin(), visited.end(), cell) > 3;
    }
};

struct Decision {
    int iteration = -1;
    int target = -1;
    Vector base;
    Options initial, final;
};

// Each neighborhood contains up to 25 row-major indices. Return -2 for a tie.
int best_target(int src, int cols, const index_t* cells, const double* score,
                const vector<double>& used, double cap) {
    double best = 0.;
    for (int n = 0; n < 25 && cells[n] >= 0; ++n) {
        int b = cells[n];
        if (b == src || cap - used[b] > eps) best = std::max(best, score[b]);
    }
    if (best <= 0.) return -1;
    int chosen = -1, distance = std::numeric_limits<int>::max();
    for (int n = 0; n < 25 && cells[n] >= 0; ++n) {
        int b = cells[n];
        if (score[b] <= 0. || best - score[b] > 1e-12) continue;
        if (b != src && cap - used[b] <= eps) continue;
        int di = b/cols - src/cols, dj = b%cols - src%cols;
        int cost = di*di + dj*dj;
        if (cost < distance) {
            chosen = b;
            distance = cost;
        } else if (cost == distance) {
            chosen = -2;
        }
    }
    return chosen;
}
}  // namespace

// Arrays are validated, C-contiguous buffers of the sizes documented in native.py.
// 0 = success, 1 = retry with the NumPy reference. Errors never cross the C ABI.
extern "C" int fim_terminal(
    int size, int cols, std::size_t count, const double* values,
    const index_t* edges, const index_t* neighborhoods, const double* repulsion,
    const double* scores, const std::uint8_t* radii, void* state,
    draw_fn draw, shuffle_fn shuffle, double* out) noexcept {
    try {
        if (size < 1 || cols < 1 || size % cols || size > INT32_MAX/50) return -1;
        vector<double> used(values, values + size);
        double cap = *std::max_element(used.begin(), used.end());
        vector<Packet> packets;
        packets.reserve(count);
        for (int a = 0; a < size; ++a) {
            double left = values[a];
            while (left > 0.) {
                if (packets.size() >= count) return -2;
                int radius = radii[packets.size()] - 1;
                if (radius < 0 || radius > 1) return -2;
                double weight = std::min(left, 100.);
                packets.push_back({a, a, -1, radius, weight, {a}});
                left -= weight;
            }
        }
        if (packets.size() != count) return -2;
        vector<Decision> plan(2 * size);
        vector<std::int64_t> active;
        vector<Vector> herd(size);
        vector<double> weight(size);
        for (int round = 0; round < 600; ++round) {
            active.clear();
            std::fill(herd.begin(), herd.end(), Vector{});
            std::fill(weight.begin(), weight.end(), 0.);
            for (std::size_t id = 0; id < packets.size(); ++id) {
                const auto& p = packets[id];
                if (p.settled) continue;
                active.push_back(static_cast<std::int64_t>(id));
                int a = p.cell, key = p.key();
                auto& decision = plan[key];
                if (decision.iteration != round) {
                    decision.iteration = round;
                    int b = best_target(a, cols, neighborhoods + 25*key, scores, used, cap);
                    if (b == -2) return 1;
                    decision.target = b;
                    Vector f{repulsion[2*key], repulsion[2*key+1]};
                    if (b >= 0 && b != a) {
                        int di = b/cols - a/cols, dj = b%cols - a%cols;
                        double length = std::sqrt(di*di + dj*dj);
                        f.add({di/length, dj/length});
                    }
                    decision.base = f;
                    decision.initial = angles(f);
                }
                if (decision.target != a) {
                    int k = decision.initial.sample(draw(state));
                    herd[a].add({p.mass * dr[k], p.mass * dc[k]});
                }
                weight[a] += p.mass;
            }
            if (active.empty()) break;
            for (int a = 0; a < size; ++a) {
                if (weight[a] == 0.) continue;
                Vector v{herd[a].row / weight[a], herd[a].col / weight[a]};
                double scale = v.length();
                herd[a] = scale > eps ? Vector{v.row / scale, v.col / scale} : Vector{};
            }
            for (int k = 0; k < 2 * size; ++k) {
                if (plan[k].iteration != round) continue;
                Vector local;
                const index_t* cells = neighborhoods + 25*k;
                for (int j = 0; j < 25 && cells[j] >= 0; ++j) local.add(herd[cells[j]]);
                local.add(plan[k].base);
                plan[k].final = angles(local);
            }

            if (shuffle(active.data(), active.size()) != 0) return -3;
            for (auto id : active) {
                int a = packets[id].cell;
                const auto& decision = plan[packets[id].key()];
                if (decision.target == a || packets[id].repeated()) {
                    packets[id].settled = true;
                    continue;
                }
                draw(state);  // Retain the draw at exploration probability zero.
                Options moves;
                const auto& final = decision.final;
                const index_t* adjacent = edges + 8*a;
                for (int j = 0; j < final.size; ++j) {
                    int b = adjacent[final.ids[j]];
                    if (b >= 0 && b != packets[id].previous && cap-used[b] > eps)
                        moves.append(b, final.weights[j]);
                }
                if (!moves.size) {
                    for (int k = 0; k < 8; ++k) {
                        int b = adjacent[k];
                        if (b >= 0 && cap-used[b] > eps) moves.append(b, 1.);
                    }
                }
                if (!moves.size) {
                    packets[id].visited.push_back(a);
                    packets[id].settled = packets[id].repeated();
                    continue;
                }
                int dest = moves.sample(draw(state));
                double amount = std::min(packets[id].mass, cap-used[dest]);
                if (amount < packets[id].mass - eps) {
                    Packet split = packets[id];
                    split.mass -= amount;
                    split.visited.push_back(a);
                    packets.push_back(std::move(split));
                    packets[id].mass = amount;
                }
                used[a] -= amount;
                used[dest] += amount;
                auto& p = packets[id];  // Reacquire after possible vector resize.
                p.previous = a;
                p.cell = dest;
                p.visited.push_back(dest);
                p.settled = dest == decision.target;
            }
            for (double x : used) if (x < -eps || x > cap + eps) return -4;
        }
        for (const auto& p : packets) {
            if (!p.settled) return -5;
            out[static_cast<std::size_t>(size) * p.start + p.cell] += p.mass;
        }
        return 0;
    } catch (const std::bad_alloc&) {
        return -6;
    } catch (...) {
        return -7;
    }
}
