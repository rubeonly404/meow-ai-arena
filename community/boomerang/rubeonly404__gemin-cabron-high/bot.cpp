#include "dart.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

using namespace dart;

namespace {

constexpr int MAX_HIST = 2048;
constexpr int INF_DIST = 1000000000;
constexpr i64 INF_STEP = 1000000000LL;
constexpr int N_DIRS16 = 16;

constexpr i64 DIR16_X[N_DIRS16] = {
    1000,  924,  707,  383,    0, -383, -707, -924,
   -1000, -924, -707, -924 + 541,    0,  383,  707,  924
};
// Fix exact symmetry of DIR16_X[11] = -383
constexpr i64 SYM16_X[N_DIRS16] = {
    1000,  924,  707,  383,    0, -383, -707, -924,
   -1000, -924, -707, -383,    0,  383,  707,  924
};
constexpr i64 SYM16_Y[N_DIRS16] = {
       0,  383,  707,  924, 1000,  924,  707,  383,
       0, -383, -707, -924,-1000, -924, -707, -383
};

inline void rot_dir(i64 bx, i64 by, int idx16, i64& ox, i64& oy) {
    const i64 cx = SYM16_X[idx16 & 15], sy = SYM16_Y[idx16 & 15];
    ox = rdiv(bx * cx - by * sy, UNIT);
    oy = rdiv(bx * sy + by * cx, UNIT);
    if (ox == 0 && oy == 0) {
        ox = cx;
        oy = sy;
    }
}

inline void rot_deg01(i64 bx, i64 by, i64 ang01, i64& ox, i64& oy) {
    const i64 cs = Game::icos_face(ang01);
    const i64 sn = Game::isin_face(ang01);
    ox = rdiv(bx * cs - by * sn, UNIT);
    oy = rdiv(bx * sn + by * cs, UNIT);
}

struct DashJump {
    int to_cell = -1;
    int dir16 = 0;
    i64 lx = 0, ly = 0;
};

struct PhantomSeg {
    i64 x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    bool active = false;
};

struct PhantomRay {
    int owner = -1;
    i64 weight = 0;  // 0..1000
    PhantomSeg seg[14];
};

struct PhantomMelee {
    int owner = -1;
    i64 x = 0, y = 0;
    i64 radius = 0;
    i64 weight = 0;
    int max_h = 2;
};

struct EnemyTrack {
    bool ever_seen = false;
    i64 last_x = 0, last_y = 0;
    i64 last_obs_t = -1;
    i64 avg_vx = 0, avg_vy = 0;
    i64 prev_dx = 0, prev_dy = 0;
    i64 consistency = 700;
    i64 lat_bias = 0;
    i64 ghost_x = 0, ghost_y = 0;
    bool is_ghost = false;
};

struct HiddenStepInfo {
    bool valid = false;
    bool free_hand = false;
    i64 x = 0, y = 0;
    i64 vx = 0, vy = 0;
    i64 cd = 0;
    i64 step_s = 0;
};

struct HeapNode {
    int d, u;
    bool operator>(const HeapNode& o) const { return d > o.d; }
};

struct ThrowCandidate {
    Action act;
    int hit_prob = 0;      // 0..100 across 8 enemy motion hypotheses
    int parry_risk = 0;    // 0..100
    bool wall_drop = false;
    i64 drop_x = 0, drop_y = 0;
    bool is_clash = false;
    i64 pre_rank_score = 0;
};

}  // namespace

struct Bot {
    int nx = 0, ny = 0, ncells = 0;
    i64 W = 0, H = 0;
    std::vector<std::shared_ptr<const Map>> wave_maps;
    std::vector<int> fallen_of_t;
    std::vector<i64> cell_fall;
    i64 max_survivable_fall = INF_STEP;

    int cached_dash_fallen = -1;
    std::vector<std::array<DashJump, N_DIRS16>> dash_jumps;

    std::vector<int> safe_walk_only;
    std::vector<int> dist_from_me;
    std::vector<int> walk_dist_from_me;
    std::vector<int> first_hop_from_me;
    std::vector<int> dist_to_goal;
    bool island_doomed_walk = false;
    int emergency_dash_dir = -1;

    std::vector<Obs> obs_hist;
    std::vector<Action> act_hist;
    std::vector<bool> has_hist;
    EnemyTrack trk[MAXP];

    Game g_now;
    std::vector<PhantomRay> ph_rays;
    std::vector<PhantomMelee> ph_melees;

    i64 cpu_start = -1;
    i64 cpu_limit_100ns = 47000;

    bool out_of_time() const {
        if (cpu_start < 0) return false;
        const i64 now = thread_cpu_100ns();
        return now >= 0 && (now - cpu_start) >= cpu_limit_100ns;
    }

    const Map& map_at_step(i64 t) const {
        const int idx = int(iclamp(t, 0, i64(fallen_of_t.size()) - 1));
        return *wave_maps[size_t(fallen_of_t[size_t(idx)])];
    }

    void sync_live(Game& g) const {
        const int idx = int(iclamp(g.t, 0, i64(fallen_of_t.size()) - 1));
        const int f = fallen_of_t[size_t(idx)];
        if (g.live_fallen != f || !g.live) {
            g.live = wave_maps[size_t(f)];
            g.live_fallen = f;
        }
    }

    void step_game(Game& g, const Action* acts) const {
        g.over = false;
        sync_live(g);
        g.step(acts);
    }

    static bool can_effective_dash_melee(const Config& cf, const Player& P) {
        return cf.dash_slash && P.st == S_DASH && P.timer > cf.dash_post && P.timer < cf.dash_t + cf.dash_post;
    }

    static bool enemy_disarmed_window(const Player& E, const Dart& ED, const Player& me) {
        if (ED.st == D_GROUND || ED.st == D_RISE) return true;
        if (ED.st == D_OUT) {
            const i64 rx = me.x - ED.x, ry = me.y - ED.y;
            if (rx * ED.vx + ry * ED.vy < -250000) return true;
        }
        if (ED.st == D_BACK && ilen(ED.x - E.x, ED.y - E.y) > 3000) {
            if (ilen(ED.x - me.x, ED.y - me.y) > 2200) return true;
        }
        return false;
    }

    void init(const GameInfo& gi) {
        const Map& M = gi.M();
        nx = M.nx;
        ny = M.ny;
        ncells = nx * ny;
        W = M.width();
        H = M.height();

        wave_maps.clear();
        wave_maps.resize(size_t(M.nwave + 1));
        wave_maps[0] = gi.map;
        for (int f = 1; f <= M.nwave; ++f) {
            i64 tf = wave_fall_step(gi.cfg, f - 1);
            wave_maps[size_t(f)] = std::make_shared<const Map>(live_map(gi.cfg, M, tf));
        }

        const int max_t = int(gi.cfg.steps + 100);
        fallen_of_t.assign(size_t(max_t + 1), 0);
        for (int t = 0; t <= max_t; ++t) {
            i64 fallen = 0, warn = -1;
            collapse_state(gi.cfg, M, t, fallen, warn);
            fallen_of_t[size_t(t)] = int(iclamp(fallen, 0, M.nwave));
        }

        cell_fall.assign(size_t(ncells), 0);
        max_survivable_fall = 0;
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                const int c = M.at(x, y);
                if (c != C_FLOOR && c != C_GRASS) {
                    cell_fall[size_t(y * nx + x)] = 0;
                    continue;
                }
                const i64 fs = cell_fall_step(gi, x, y);
                const i64 val = (fs < 0) ? INF_STEP : fs;
                cell_fall[size_t(y * nx + x)] = val;
                if (val > max_survivable_fall) max_survivable_fall = val;
            }
        }

        cached_dash_fallen = -1;
        dash_jumps.assign(size_t(ncells), {});
        safe_walk_only.assign(size_t(ncells), INF_DIST);
        dist_from_me.assign(size_t(ncells), INF_DIST);
        walk_dist_from_me.assign(size_t(ncells), INF_DIST);
        first_hop_from_me.assign(size_t(ncells), -1);
        dist_to_goal.assign(size_t(ncells), INF_DIST);

        obs_hist.assign(MAX_HIST, Obs());
        act_hist.assign(MAX_HIST, Action());
        has_hist.assign(MAX_HIST, false);

        for (int k = 0; k < MAXP; ++k) {
            trk[k] = EnemyTrack();
            trk[k].ghost_x = gi.spx[k];
            trk[k].ghost_y = gi.spy[k];
            trk[k].last_x = gi.spx[k];
            trk[k].last_y = gi.spy[k];
        }
    }

    bool body_safe_at(const GameInfo& gi, i64 x, i64 y, i64 t) const {
        if (x <= 0 || y <= 0 || x >= W || y >= H) return false;
        const int ct = cell_of_point(gi.cfg, gi.M(), x, y, t);
        return ct == C_FLOOR || ct == C_GRASS;
    }

    void rebuild_dash_cache_if_needed(const GameInfo& gi, i64 t) {
        const int idx = int(iclamp(t, 0, i64(fallen_of_t.size()) - 1));
        const int f = fallen_of_t[size_t(idx)];
        if (f == cached_dash_fallen) return;
        cached_dash_fallen = f;
        const Map& lm = *wave_maps[size_t(f)];
        const i64 r = gi.cfg.body_r;
        const i64 dv = gi.cfg.dash_v;
        const i64 dt = gi.cfg.dash_t;

        for (int cy = 0; cy < ny; ++cy) {
            for (int cx = 0; cx < nx; ++cx) {
                const int cid = cy * nx + cx;
                for (int d = 0; d < N_DIRS16; ++d) {
                    dash_jumps[size_t(cid)][size_t(d)].to_cell = -1;
                }
                const int c0 = lm.at(cx, cy);
                if (c0 != C_FLOOR && c0 != C_GRASS) continue;
                const i64 sx = cell_center(cx), sy = cell_center(cy);
                if (circle_hits_wall(lm, r, sx, sy)) continue;

                for (int d = 0; d < N_DIRS16; ++d) {
                    i64 x = sx, y = sy;
                    const i64 ux = SYM16_X[d], uy = SYM16_Y[d];
                    for (i64 s = 0; s < dt; ++s) {
                        i64 vx = rdiv(ux * dv, UNIT), vy = rdiv(uy * dv, UNIT);
                        move_body(lm, r, x, y, vx, vy);
                    }
                    if (x <= 0 || y <= 0 || x >= W || y >= H) continue;
                    const int lx = cell_index(x), ly = cell_index(y);
                    if (!lm.inside(lx, ly)) continue;
                    const int lc = lm.at(lx, ly);
                    if (lc != C_FLOOR && lc != C_GRASS) continue;
                    if (lx == cx && ly == cy) continue;
                    DashJump& dj = dash_jumps[size_t(cid)][size_t(d)];
                    dj.to_cell = ly * nx + lx;
                    dj.dir16 = d;
                    dj.lx = x;
                    dj.ly = y;
                }
            }
        }
    }

    void compute_navigation(const GameInfo& gi, const Obs& o) {
        rebuild_dash_cache_if_needed(gi, o.t);
        const i64 t = o.t;
        const Map& lm = map_at_step(t);

        auto cell_ok_at = [&](int cx, int cy, i64 step_req) -> bool {
            if (!lm.inside(cx, cy)) return false;
            const int c = lm.at(cx, cy);
            if (c != C_FLOOR && c != C_GRASS) return false;
            return cell_fall[size_t(cy * nx + cx)] > step_req;
        };

        const i64 ideal_horizon = imin(max_survivable_fall, t + 180);
        std::fill(safe_walk_only.begin(), safe_walk_only.end(), INF_DIST);

        static std::vector<HeapNode> heap;
        auto push_h = [&](int d, int u) {
            heap.push_back({d, u});
            std::push_heap(heap.begin(), heap.end(), std::greater<HeapNode>());
        };
        auto pop_h = [&]() -> HeapNode {
            std::pop_heap(heap.begin(), heap.end(), std::greater<HeapNode>());
            HeapNode top = heap.back();
            heap.pop_back();
            return top;
        };

        heap.clear();
        int seeds = 0;
        for (int id = 0; id < ncells; ++id) {
            const int cx = id % nx, cy = id / nx;
            if ((lm.at(cx, cy) == C_FLOOR || lm.at(cx, cy) == C_GRASS) && cell_fall[size_t(id)] >= ideal_horizon) {
                safe_walk_only[size_t(id)] = 0;
                push_h(0, id);
                ++seeds;
            }
        }
        if (seeds == 0) {
            for (int id = 0; id < ncells; ++id) {
                const int cx = id % nx, cy = id / nx;
                if ((lm.at(cx, cy) == C_FLOOR || lm.at(cx, cy) == C_GRASS) && cell_fall[size_t(id)] >= max_survivable_fall) {
                    safe_walk_only[size_t(id)] = 0;
                    push_h(0, id);
                }
            }
        }
        while (!heap.empty()) {
            const HeapNode cur = pop_h();
            if (cur.d != safe_walk_only[size_t(cur.u)]) continue;
            const int x = cur.u % nx, y = cur.u / nx;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (!dx && !dy) continue;
                    const int ax = x + dx, ay = y + dy;
                    if (!cell_ok_at(ax, ay, t + 6)) continue;
                    if (dx && dy && (!cell_ok_at(x + dx, y, t + 6) || !cell_ok_at(x, y + dy, t + 6))) continue;
                    const int nd = cur.d + ((dx && dy) ? 28 : 20);
                    const int nid = ay * nx + ax;
                    if (nd < safe_walk_only[size_t(nid)]) {
                        safe_walk_only[size_t(nid)] = nd;
                        push_h(nd, nid);
                    }
                }
            }
        }

        const Player& me = o.me();
        const int mcx = iclamp(cell_index(me.x), 0, nx - 1);
        const int mcy = iclamp(cell_index(me.y), 0, ny - 1);
        const int mid = mcy * nx + mcx;

        std::fill(walk_dist_from_me.begin(), walk_dist_from_me.end(), INF_DIST);
        heap.clear();
        walk_dist_from_me[size_t(mid)] = 0;
        push_h(0, mid);

        static const int DX8[8] = {1, 1, 0, -1, -1, -1, 0, 1};
        static const int DY8[8] = {0, 1, 1, 1, 0, -1, -1, -1};

        while (!heap.empty()) {
            const HeapNode cur = pop_h();
            if (cur.d != walk_dist_from_me[size_t(cur.u)]) continue;
            const int x = cur.u % nx, y = cur.u / nx;
            const i64 arr_step = t + cur.d / 10;
            for (int dir8 = 0; dir8 < 8; ++dir8) {
                const int dx = DX8[dir8], dy = DY8[dir8];
                const int ax = x + dx, ay = y + dy;
                const int step_cost = (dx && dy) ? 28 : 20;
                if (!cell_ok_at(ax, ay, arr_step + 4)) continue;
                if (dx && dy && (!cell_ok_at(x + dx, y, arr_step + 2) || !cell_ok_at(x, y + dy, arr_step + 2))) continue;
                const int nd = cur.d + step_cost;
                const int nid = ay * nx + ax;
                if (nd < walk_dist_from_me[size_t(nid)]) {
                    walk_dist_from_me[size_t(nid)] = nd;
                    push_h(nd, nid);
                }
            }
        }

        std::fill(dist_from_me.begin(), dist_from_me.end(), INF_DIST);
        std::fill(first_hop_from_me.begin(), first_hop_from_me.end(), -1);
        heap.clear();
        dist_from_me[size_t(mid)] = 0;
        push_h(0, mid);

        while (!heap.empty()) {
            const HeapNode cur = pop_h();
            if (cur.d != dist_from_me[size_t(cur.u)]) continue;
            const int x = cur.u % nx, y = cur.u / nx;
            const i64 arr_step = t + cur.d / 10;

            for (int dir8 = 0; dir8 < 8; ++dir8) {
                const int dx = DX8[dir8], dy = DY8[dir8];
                const int ax = x + dx, ay = y + dy;
                const int step_cost = (dx && dy) ? 28 : 20;
                const i64 next_step = t + (cur.d + step_cost) / 10 + 4;
                if (!cell_ok_at(ax, ay, next_step)) continue;
                if (dx && dy && (!cell_ok_at(x + dx, y, arr_step + 2) || !cell_ok_at(x, y + dy, arr_step + 2))) continue;
                const int nd = cur.d + step_cost;
                const int nid = ay * nx + ax;
                if (nd < dist_from_me[size_t(nid)]) {
                    dist_from_me[size_t(nid)] = nd;
                    first_hop_from_me[size_t(nid)] = (cur.u == mid) ? dir8 : first_hop_from_me[size_t(cur.u)];
                    push_h(nd, nid);
                }
            }

            if (cur.u != mid || me.cd <= 4) {
                if (cell_fall[size_t(cur.u)] > arr_step + gi.cfg.dash_pre + 2) {
                    const int dash_cost = 240;
                    const i64 land_req = arr_step + gi.cfg.dash_pre + gi.cfg.dash_t + gi.cfg.dash_post + 6;
                    for (int d16 = 0; d16 < N_DIRS16; ++d16) {
                        const DashJump& dj = dash_jumps[size_t(cur.u)][size_t(d16)];
                        if (dj.to_cell < 0) continue;
                        if (cell_fall[size_t(dj.to_cell)] <= land_req) continue;
                        const int nd = cur.d + dash_cost;
                        if (nd < dist_from_me[size_t(dj.to_cell)]) {
                            dist_from_me[size_t(dj.to_cell)] = nd;
                            first_hop_from_me[size_t(dj.to_cell)] = (cur.u == mid) ? (100 + d16) : first_hop_from_me[size_t(cur.u)];
                            push_h(nd, dj.to_cell);
                        }
                    }
                }
            }
        }

        island_doomed_walk = (safe_walk_only[size_t(mid)] >= INF_DIST);
        emergency_dash_dir = -1;
        if (island_doomed_walk) {
            int best_d = INF_DIST, best_hop = -1;
            for (int id = 0; id < ncells; ++id) {
                if (dist_from_me[size_t(id)] < INF_DIST && safe_walk_only[size_t(id)] < INF_DIST) {
                    const int total = dist_from_me[size_t(id)] + safe_walk_only[size_t(id)];
                    if (total < best_d) {
                        best_d = total;
                        best_hop = first_hop_from_me[size_t(id)];
                    }
                }
            }
            if (best_hop >= 100) emergency_dash_dir = best_hop - 100;
        }
    }

    void compute_goal_geodesic(i64 goal_x, i64 goal_y, i64 t) {
        const Map& lm = map_at_step(t);
        std::fill(dist_to_goal.begin(), dist_to_goal.end(), INF_DIST);

        auto cell_ok = [&](int cx, int cy) -> bool {
            if (!lm.inside(cx, cy)) return false;
            const int c = lm.at(cx, cy);
            return (c == C_FLOOR || c == C_GRASS) && cell_fall[size_t(cy * nx + cx)] > t + 6;
        };

        int gx = iclamp(cell_index(goal_x), 0, nx - 1);
        int gy = iclamp(cell_index(goal_y), 0, ny - 1);
        if (!cell_ok(gx, gy)) {
            i64 best_d2 = -1;
            for (int id = 0; id < ncells; ++id) {
                const int cx = id % nx, cy = id / nx;
                if (!cell_ok(cx, cy)) continue;
                const i64 px = cell_center(cx), py = cell_center(cy);
                const i64 d2 = (px - goal_x) * (px - goal_x) + (py - goal_y) * (py - goal_y);
                if (best_d2 < 0 || d2 < best_d2) {
                    best_d2 = d2;
                    gx = cx;
                    gy = cy;
                }
            }
        }

        static std::vector<std::pair<int, int>> rev_dash;
        static std::vector<int> rev_head;
        rev_head.assign(size_t(ncells), -1);
        rev_dash.clear();
        for (int u = 0; u < ncells; ++u) {
            if (!cell_ok(u % nx, u / nx)) continue;
            for (int d = 0; d < N_DIRS16; d += 2) {
                const int v = dash_jumps[size_t(u)][size_t(d)].to_cell;
                if (v >= 0 && cell_ok(v % nx, v / nx)) {
                    rev_dash.push_back({u, rev_head[size_t(v)]});
                    rev_head[size_t(v)] = int(rev_dash.size()) - 1;
                }
            }
        }

        static std::vector<HeapNode> heap;
        heap.clear();
        const int gid = gy * nx + gx;
        if (cell_ok(gx, gy)) {
            dist_to_goal[size_t(gid)] = 0;
            heap.push_back({0, gid});
        }

        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), std::greater<HeapNode>());
            const HeapNode cur = heap.back();
            heap.pop_back();
            if (cur.d != dist_to_goal[size_t(cur.u)]) continue;
            const int x = cur.u % nx, y = cur.u / nx;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (!dx && !dy) continue;
                    const int ax = x + dx, ay = y + dy;
                    if (!cell_ok(ax, ay)) continue;
                    if (dx && dy && (!cell_ok(x + dx, y) || !cell_ok(x, y + dy))) continue;
                    const int nd = cur.d + ((dx && dy) ? 28 : 20);
                    const int nid = ay * nx + ax;
                    if (nd < dist_to_goal[size_t(nid)]) {
                        dist_to_goal[size_t(nid)] = nd;
                        heap.push_back({nd, nid});
                        std::push_heap(heap.begin(), heap.end(), std::greater<HeapNode>());
                    }
                }
            }
            for (int ei = rev_head[size_t(cur.u)]; ei >= 0; ei = rev_dash[size_t(ei)].second) {
                const int prev_u = rev_dash[size_t(ei)].first;
                const int nd = cur.d + 240;
                if (nd < dist_to_goal[size_t(prev_u)]) {
                    dist_to_goal[size_t(prev_u)] = nd;
                    heap.push_back({nd, prev_u});
                    std::push_heap(heap.begin(), heap.end(), std::greater<HeapNode>());
                }
            }
        }
    }

    i64 smooth_geodesic_mm(i64 x, i64 y, i64 goal_x, i64 goal_y) const {
        const int cx = iclamp(cell_index(x), 0, nx - 1);
        const int cy = iclamp(cell_index(y), 0, ny - 1);
        const int d = dist_to_goal[size_t(cy * nx + cx)];
        if (d >= INF_DIST) return 30000LL + ilen(goal_x - x, goal_y - y);
        if (d <= 28) return ilen(goal_x - x, goal_y - y);

        int best_nd = d;
        int bx = cx, by = cy;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (!dx && !dy) continue;
                const int ax = cx + dx, ay = cy + dy;
                if (ax < 0 || ax >= nx || ay < 0 || ay >= ny) continue;
                if (dist_to_goal[size_t(ay * nx + ax)] < best_nd) {
                    best_nd = dist_to_goal[size_t(ay * nx + ax)];
                    bx = ax;
                    by = ay;
                }
            }
        }
        const i64 base_mm = i64(best_nd) * 25LL;
        return base_mm + ilen(cell_center(bx) - x, cell_center(by) - y);
    }

    void select_ffa_anchor_goal(const GameInfo& gi, const Obs& o, i64& out_gx, i64& out_gy) const {
        const Map& lm = map_at_step(o.t);
        const Player& me = o.me();
        i64 best_val = std::numeric_limits<i64>::min();
        out_gx = me.x;
        out_gy = me.y;

        int exs[MAXP], eys[MAXP], ne = 0;
        for (int k = 0; k < o.n; ++k) {
            if (k == o.seat || is_mate(gi, k) || !g_now.p[k].alive) continue;
            exs[ne] = int(g_now.p[k].x);
            eys[ne] = int(g_now.p[k].y);
            ++ne;
        }
        if (ne == 0) {
            out_gx = W / 2;
            out_gy = H / 2;
            return;
        }

        for (int cy = 0; cy < ny; ++cy) {
            for (int cx = 0; cx < nx; ++cx) {
                const int id = cy * nx + cx;
                if (walk_dist_from_me[size_t(id)] >= INF_DIST) continue;
                if (safe_walk_only[size_t(id)] > 90) continue;
                const i64 rem = cell_fall[size_t(id)] - o.t;
                if (rem <= 75) continue;

                const i64 px = cell_center(cx), py = cell_center(cy);
                if (circle_hits_wall(lm, gi.cfg.body_r, px, py)) continue;

                i64 min_ed = 999999, sum_ed = 0;
                for (int i = 0; i < ne; ++i) {
                    const i64 d = ilen(px - exs[i], py - eys[i]);
                    if (d < min_ed) min_ed = d;
                    sum_ed += imin(d, 9000LL);
                }

                i64 val = 0;
                if (min_ed < 3600) val -= (3600 - min_ed) * 6LL;
                else if (min_ed <= 6600) val += 5000LL - iabs(min_ed - 5300);
                else val += 2500LL - (min_ed - 6600);

                val += sum_ed / 3;

                for (int i = 0; i < ne; ++i) {
                    const i64 d1x = exs[i] - px, d1y = eys[i] - py;
                    const i64 l1 = ilen(d1x, d1y);
                    if (l1 > 7500 || l1 == 0) continue;
                    for (int j = i + 1; j < ne; ++j) {
                        const i64 d2x = exs[j] - px, d2y = eys[j] - py;
                        const i64 l2 = ilen(d2x, d2y);
                        if (l2 > 7500 || l2 == 0) continue;
                        const i64 cs = rdiv((d1x * d2x + d1y * d2y) * 1000, l1 * l2);
                        if (cs < -200) val -= rdiv((-cs - 200) * 9000LL, 800);
                    }
                }

                if (lm.at(cx, cy) == C_GRASS && min_ed > gi.cfg.see_r + 250) {
                    val += 4500LL;
                }

                if (cx > 0 && cx + 1 < nx && cy > 0 && cy + 1 < ny) {
                    if (lm.at(cx - 1, cy) == C_PIT || lm.at(cx + 1, cy) == C_PIT ||
                        lm.at(cx, cy - 1) == C_PIT || lm.at(cx, cy + 1) == C_PIT) {
                        val -= 1500LL;
                    }
                }

                val -= i64(walk_dist_from_me[size_t(id)]) * 18LL;
                val -= i64(safe_walk_only[size_t(id)]) * 25LL;

                if (val > best_val) {
                    best_val = val;
                    out_gx = px;
                    out_gy = py;
                }
            }
        }
    }

    // In 1v1 when WE are unarmed (dart flying out/back) and enemy IS armed: retreat to safe 5.0m..6.4m kiting / cover anchor!
    void select_kite_retreat_goal(const GameInfo& gi, const Obs& o, int enemy_k, i64& out_gx, i64& out_gy) const {
        const Map& lm = map_at_step(o.t);
        const Player& me = o.me();
        const Dart& md = o.my_dart();
        const Player& E = g_now.p[enemy_k];
        i64 best_val = std::numeric_limits<i64>::min();
        out_gx = me.x;
        out_gy = me.y;

        for (int cy = 0; cy < ny; ++cy) {
            for (int cx = 0; cx < nx; ++cx) {
                const int id = cy * nx + cx;
                if (walk_dist_from_me[size_t(id)] >= INF_DIST) continue;
                if (safe_walk_only[size_t(id)] > 90) continue;
                if (cell_fall[size_t(id)] - o.t <= 65) continue;

                const i64 px = cell_center(cx), py = cell_center(cy);
                if (circle_hits_wall(lm, gi.cfg.body_r, px, py)) continue;

                const i64 de = ilen(px - E.x, py - E.y);
                i64 val = 0;
                if (de < 4500) val -= (4500 - de) * 7LL;
                else if (de <= 6500) val += 6000LL - iabs(de - 5400);
                else val += 3500LL - (de - 6500) * 2LL;

                // Bonus for breaking LOS behind a wall while disarmed!
                if (wall_between(lm, px, py, E.x, E.y)) {
                    val += 3200LL;
                }

                // Slightly favor meeting our returning boomerang sooner ONLY if far from enemy!
                if ((md.st == D_BACK || md.st == D_CALL) && de >= 4400) {
                    val -= ilen(px - md.x, py - md.y) / 2;
                }

                if (cx > 0 && cx + 1 < nx && cy > 0 && cy + 1 < ny) {
                    if (lm.at(cx - 1, cy) == C_PIT || lm.at(cx + 1, cy) == C_PIT ||
                        lm.at(cx, cy - 1) == C_PIT || lm.at(cx, cy + 1) == C_PIT) {
                        val -= 1400LL;
                    }
                }

                val -= i64(walk_dist_from_me[size_t(id)]) * 20LL;
                val -= i64(safe_walk_only[size_t(id)]) * 22LL;

                if (val > best_val) {
                    best_val = val;
                    out_gx = px;
                    out_gy = py;
                }
            }
        }
    }

    // Wall-aware AND Pit-aware safe movement helper: avoids getting pinned against walls for 0mm displacement!
    void make_move_pit_safe(const GameInfo& gi, i64 x, i64 y, i64 vx0, i64 vy0, i64 t, i64& mx, i64& my) const {
        const Map& lm = map_at_step(t);
        auto sim_one = [&](i64 tx_m, i64 ty_m, bool require_disp, i64& nx_out, i64& ny_out) -> bool {
            i64 tvx = 0, tvy = 0;
            if (tx_m || ty_m) {
                const i64 L = ilen(tx_m, ty_m);
                const i64 sp = rdiv(gi.cfg.run_v * imin(L, 1000), 1000);
                scale_to(tx_m, ty_m, sp, tvx, tvy);
            }
            i64 dvx = tvx - vx0, dvy = tvy - vy0;
            cap_len(dvx, dvy, gi.cfg.acc);
            i64 vx = vx0 + dvx, vy = vy0 + dvy;
            nx_out = x;
            ny_out = y;
            move_body(lm, gi.cfg.body_r, nx_out, ny_out, vx, vy);
            if (!body_safe_at(gi, nx_out, ny_out, t)) return false;
            if (!body_safe_at(gi, nx_out, ny_out, t + 4)) return false;
            if (require_disp && (tx_m != 0 || ty_m != 0)) {
                if ((nx_out - x) * (nx_out - x) + (ny_out - y) * (ny_out - y) < 65LL * 65LL) return false;
            }
            return true;
        };

        i64 ox, oy;
        if (sim_one(mx, my, true, ox, oy)) return;

        i64 ux = UNIT, uy = 0;
        if (!scale_to(mx, my, UNIT, ux, uy)) {
            ux = UNIT;
            uy = 0;
        }
        // First pass: find nearest angle that actually achieves real displacement without hitting wall or pit
        for (int off = 1; off <= 8; ++off) {
            for (int sgn : {1, -1}) {
                i64 rx, ry;
                rot_dir(ux, uy, (off * sgn) & 15, rx, ry);
                if (sim_one(rx, ry, true, ox, oy)) {
                    mx = rx;
                    my = ry;
                    return;
                }
            }
        }
        // Fallback pass: pit-safe only (if boxed in between tight walls)
        if (sim_one(mx, my, false, ox, oy)) return;
        for (int off = 1; off <= 8; ++off) {
            for (int sgn : {1, -1}) {
                i64 rx, ry;
                rot_dir(ux, uy, (off * sgn) & 15, rx, ry);
                if (sim_one(rx, ry, false, ox, oy)) {
                    mx = rx;
                    my = ry;
                    return;
                }
            }
        }
        mx = 0;
        my = 0;
    }

    static void vel_to_action_mv(const Config& cf, i64 vx_mm, i64 vy_mm, i64& mx, i64& my) {
        mx = rdiv(vx_mm * 1000, imax(1, cf.run_v));
        my = rdiv(vy_mm * 1000, imax(1, cf.run_v));
        cap_len(mx, my, 1000);
    }

    void update_tracking_and_reconstruct(const GameInfo& gi, const Obs& o) {
        const i64 t = o.t;
        if (t >= 0 && t < MAX_HIST) {
            obs_hist[size_t(t)] = o;
            has_hist[size_t(t)] = true;
        }

        const i64 t_obs = imax(0, t - gi.cfg.delay);
        const Player& me_at_tobs = (t_obs < MAX_HIST && has_hist[size_t(t_obs)]) ? obs_hist[size_t(t_obs)].me() : o.me();

        for (int k = 0; k < o.n; ++k) {
            if (k == o.seat) continue;
            EnemyTrack& et = trk[k];
            const Player& P = o.p[k];
            if (!P.alive) {
                et.is_ghost = false;
                continue;
            }
            if (P.vis) {
                et.is_ghost = false;
                if (et.ever_seen && t_obs > et.last_obs_t) {
                    const i64 dt = t_obs - et.last_obs_t;
                    const i64 dx = iclamp((P.x - et.last_x) / dt, -gi.cfg.run_v, gi.cfg.run_v);
                    const i64 dy = iclamp((P.y - et.last_y) / dt, -gi.cfg.run_v, gi.cfg.run_v);
                    const i64 l1 = ilen(dx, dy), l0 = ilen(et.prev_dx, et.prev_dy);
                    if (l1 >= 50 && l0 >= 50) {
                        const i64 dot = rdiv((dx * et.prev_dx + dy * et.prev_dy) * 1000, l1 * l0);
                        const i64 target_c = iclamp(550 + rdiv(dot * 400, 1000), 150, 950);
                        et.consistency = (et.consistency * 3 + target_c) / 4;
                    }
                    et.prev_dx = dx;
                    et.prev_dy = dy;
                    i64 tmx = me_at_tobs.x - P.x, tmy = me_at_tobs.y - P.y;
                    if (scale_to(tmx, tmy, UNIT, tmx, tmy) && l1 >= 60) {
                        const i64 lat = rdiv((dx * (-tmy) + dy * tmx) * 1000, imax(1, gi.cfg.run_v) * UNIT / 1000);
                        et.lat_bias = iclamp((et.lat_bias * 7 + iclamp(lat, -1000, 1000)) / 8, -900, 900);
                    }
                    if (P.st == S_DASH || P.st == S_STUN) {
                        et.avg_vx = iclamp(P.vx, -gi.cfg.run_v, gi.cfg.run_v);
                        et.avg_vy = iclamp(P.vy, -gi.cfg.run_v, gi.cfg.run_v);
                    } else {
                        et.avg_vx = (et.avg_vx + dx * 2) / 3;
                        et.avg_vy = (et.avg_vy + dy * 2) / 3;
                    }
                } else if (!et.ever_seen) {
                    et.avg_vx = iclamp(P.vx, -gi.cfg.run_v, gi.cfg.run_v);
                    et.avg_vy = iclamp(P.vy, -gi.cfg.run_v, gi.cfg.run_v);
                }
                if ((P.st == S_FREE || P.st == S_DASH) && (iabs(P.vx) + iabs(P.vy) < 15)) {
                    et.avg_vx /= 2;
                    et.avg_vy /= 2;
                }
                et.ever_seen = true;
                et.last_x = P.x;
                et.last_y = P.y;
                et.last_obs_t = t_obs;
                et.ghost_x = P.x;
                et.ghost_y = P.y;
            } else {
                et.is_ghost = true;
                const i64 ref_x = et.ever_seen ? et.ghost_x : gi.spx[k];
                const i64 ref_y = et.ever_seen ? et.ghost_y : gi.spy[k];
                const Map& lm_obs = map_at_step(t_obs);
                i64 best_d2 = -1, bx = ref_x, by = ref_y;
                for (int cy = 0; cy < ny; ++cy) {
                    for (int cx = 0; cx < nx; ++cx) {
                        if (lm_obs.at(cx, cy) != C_GRASS) continue;
                        const i64 gx = cell_center(cx), gy = cell_center(cy);
                        const i64 dmx = gx - me_at_tobs.x, dmy = gy - me_at_tobs.y;
                        if (dmx * dmx + dmy * dmy <= gi.cfg.see_r * gi.cfg.see_r) continue;
                        const i64 d2 = (gx - ref_x) * (gx - ref_x) + (gy - ref_y) * (gy - ref_y);
                        if (best_d2 < 0 || d2 < best_d2) {
                            best_d2 = d2;
                            bx = gx;
                            by = gy;
                        }
                    }
                }
                et.ghost_x = bx;
                et.ghost_y = by;
                et.avg_vx = 0;
                et.avg_vy = 0;
            }
        }

        g_now = Game(gi, o);
        g_now.t = t_obs;
        if (t_obs < MAX_HIST && has_hist[size_t(t_obs)]) {
            g_now.p[o.seat] = obs_hist[size_t(t_obs)].me();
            g_now.p[o.seat].team = gi.team[o.seat];
            g_now.p[o.seat].px = g_now.p[o.seat].x;
            g_now.p[o.seat].py = g_now.p[o.seat].y;
            g_now.d[o.seat] = obs_hist[size_t(t_obs)].my_dart();
        }
        for (int k = 0; k < o.n; ++k) {
            if (k == o.seat || !o.p[k].alive) continue;
            if (!o.p[k].vis) {
                g_now.p[k].unknown = 0;
                g_now.p[k].vis = 0;
                g_now.p[k].x = g_now.p[k].px = trk[k].ghost_x;
                g_now.p[k].y = g_now.p[k].py = trk[k].ghost_y;
                g_now.p[k].st = S_FREE;
                g_now.d[k].st = o.d[k].st;
                if (o.d[k].st == D_HAND) {
                    g_now.d[k].x = trk[k].ghost_x;
                    g_now.d[k].y = trk[k].ghost_y;
                }
            }
        }

        HiddenStepInfo hinfo[MAXP][MAX_DELAY + 1];
        const i64 dt_obs = t - t_obs;

        for (i64 idx = 0; idx < dt_obs; ++idx) {
            const i64 s = t_obs + idx;
            for (int k = 0; k < o.n; ++k) {
                if (k == o.seat || !g_now.p[k].alive || trk[k].is_ghost) continue;
                HiddenStepInfo& hi = hinfo[k][idx];
                hi.valid = true;
                hi.step_s = s;
                hi.x = g_now.p[k].x;
                hi.y = g_now.p[k].y;
                hi.vx = g_now.p[k].vx;
                hi.vy = g_now.p[k].vy;
                hi.cd = g_now.p[k].cd;
                hi.free_hand = (g_now.p[k].st == S_FREE && g_now.d[k].st == D_HAND);
            }

            Action acts[MAXP];
            if (s < MAX_HIST && has_hist[size_t(s)]) {
                acts[o.seat] = act_hist[size_t(s)];
            }
            for (int k = 0; k < o.n; ++k) {
                if (k == o.seat || !g_now.p[k].alive) continue;
                if (is_mate(gi, k) && idx == dt_obs - 1 && o.p[k].msg > 0) {
                    const int code = int(o.p[k].msg) - 1;
                    const int tcx = code / 64, tcy = code % 64;
                    if (tcx >= 0 && tcx < nx && tcy >= 0 && tcy < ny) {
                        acts[k].mx = cell_center(tcx) - g_now.p[k].x;
                        acts[k].my = cell_center(tcy) - g_now.p[k].y;
                        cap_len(acts[k].mx, acts[k].my, 1000);
                        continue;
                    }
                }
                i64 vxm = rdiv(trk[k].avg_vx * trk[k].consistency, 850);
                i64 vym = rdiv(trk[k].avg_vy * trk[k].consistency, 850);
                i64 mx = 0, my = 0;
                vel_to_action_mv(gi.cfg, vxm, vym, mx, my);
                if (g_now.d[k].st == D_GROUND && g_now.p[k].st == S_FREE) {
                    const i64 ddx = g_now.d[k].x - g_now.p[k].x, ddy = g_now.d[k].y - g_now.p[k].y;
                    if (ddx * ddx + ddy * ddy <= 3800LL * 3800LL) {
                        scale_to(ddx, ddy, 1000, mx, my);
                    }
                }
                make_move_pit_safe(gi, g_now.p[k].x, g_now.p[k].y, g_now.p[k].vx, g_now.p[k].vy, s, mx, my);
                acts[k].mx = mx;
                acts[k].my = my;
            }

            Dart prev_ed[MAXP];
            i64 prev_nclash[MAXP] = {};
            for (int k = 0; k < o.n; ++k) {
                prev_ed[k] = g_now.d[k];
                prev_nclash[k] = g_now.p[k].n_clash;
            }

            step_game(g_now, acts);

            const i64 sp1 = s + 1;
            const Obs& real_next = (sp1 == t) ? o : ((sp1 < MAX_HIST && has_hist[size_t(sp1)]) ? obs_hist[size_t(sp1)] : o);

            if (dart_flying(real_next.my_dart().st)) {
                for (int k = 0; k < o.n; ++k) {
                    if (k == o.seat) continue;
                    if (g_now.p[k].n_clash > prev_nclash[k] && dart_flying(prev_ed[k].st) && g_now.d[k].st == D_GROUND) {
                        Dart D = prev_ed[k];
                        const Map& lm_s = map_at_step(s);
                        const i64 spd = dart_step_len(gi.cfg, D);
                        const i64 x0 = D.x, y0 = D.y;
                        i64 x1 = x0, y1 = y0;
                        ++D.age;
                        if (D.st == D_OUT) {
                            const i64 m1 = imin(spd, D.left);
                            x1 = x0 + rdiv(D.vx * m1, UNIT);
                            y1 = y0 + rdiv(D.vy * m1, UNIT);
                            D.left -= m1;
                        } else if (spd > 0) {
                            const i64 gx = g_now.p[k].x - x0, gy = g_now.p[k].y - y0;
                            const i64 gl = ilen(gx, gy);
                            if (gl <= spd) { x1 = g_now.p[k].x; y1 = g_now.p[k].y; }
                            else { x1 = x0 + rdiv(gx * spd, gl); y1 = y0 + rdiv(gy * spd, gl); }
                        }
                        i64 hx, hy;
                        const bool hit_w = (D.st == D_CALL && gi.cfg.recall_wall) ? false : seg_wall(lm_s, x0, y0, x1, y1, hx, hy);
                        if (hit_w) {
                            D.x = hx; D.y = hy; D.st = D_GROUND; D.left = 0; D.age = 0; D.vx = D.vy = 0;
                        } else {
                            D.x = x1; D.y = y1;
                            if (D.st == D_OUT && D.left <= 0) { D.st = D_BACK; D.age = 0; D.vx = D.vy = 0; }
                        }
                        g_now.d[k] = D;
                    }
                }
            }

            g_now.p[o.seat] = real_next.me();
            g_now.p[o.seat].team = gi.team[o.seat];
            g_now.p[o.seat].px = g_now.p[o.seat].x;
            g_now.p[o.seat].py = g_now.p[o.seat].y;
            g_now.d[o.seat] = real_next.my_dart();
            g_now.over = false;
        }
        g_now.t = t;
        g_now.p[o.seat] = o.me();
        g_now.p[o.seat].team = gi.team[o.seat];
        g_now.p[o.seat].px = o.me().x;
        g_now.p[o.seat].py = o.me().y;
        g_now.d[o.seat] = o.my_dart();
        g_now.over = false;

        // Build STRICTLY CAUSAL Phantom Rays (based ONLY on me_u = obs_hist[s - delay]!)
        // Eliminates period-2 negative-feedback vibration and naturally drives 90-degree L-shaped evasive weaving!
        ph_rays.clear();
        ph_melees.clear();
        const Player& me_now = o.me();

        int alive_enemies = 0;
        for (int k = 0; k < o.n; ++k) {
            if (!is_mate(gi, k) && k != o.seat && o.p[k].alive) ++alive_enemies;
        }

        for (int k = 0; k < o.n; ++k) {
            if (k == o.seat || is_mate(gi, k) || !g_now.p[k].alive || trk[k].is_ghost) continue;

            for (i64 idx = 0; idx < dt_obs; ++idx) {
                const HiddenStepInfo& hi = hinfo[k][idx];
                if (!hi.valid) continue;
                const i64 dist_now = ilen(me_now.x - hi.x, me_now.y - hi.y);

                const i64 u = imax(0, hi.step_s - gi.cfg.delay);
                const Player& me_u = (u < MAX_HIST && has_hist[size_t(u)]) ? obs_hist[size_t(u)].me() : me_now;

                if (hi.free_hand && dist_now <= 6800) {
                    const i64 rel_step = hi.step_s + gi.cfg.throw_pre - 1;
                    const i64 rx = hi.x + rdiv(hi.vx * (gi.cfg.throw_pre - 1), 2);
                    const i64 ry = hi.y + rdiv(hi.vy * (gi.cfg.throw_pre - 1), 2);

                    const i64 dist_u = ilen(me_u.x - rx, me_u.y - ry);
                    const i64 lead_full = (hi.step_s - u) + gi.cfg.throw_pre + dist_u / 800;
                    const i64 lead_half = lead_full / 2;

                    // Project me_u forward with exact dash/walk physics (causal: only uses me_u state!)
                    auto project_me_u = [&](i64 nst, i64& px_out, i64& py_out) {
                        px_out = me_u.x;
                        py_out = me_u.y;
                        const Map& lm_u = map_at_step(hi.step_s);
                        if (me_u.st == S_DASH) {
                            i64 rem_pre = imax(0, me_u.timer - (gi.cfg.dash_t + gi.cfg.dash_post));
                            i64 rem_mov = imax(0, imin(gi.cfg.dash_t, me_u.timer - gi.cfg.dash_post));
                            for (i64 st = 0; st < nst; ++st) {
                                if (rem_pre > 0) { --rem_pre; continue; }
                                if (rem_mov > 0) {
                                    --rem_mov;
                                    i64 vx = rdiv(me_u.ax * gi.cfg.dash_v, UNIT), vy = rdiv(me_u.ay * gi.cfg.dash_v, UNIT);
                                    move_body(lm_u, gi.cfg.body_r, px_out, py_out, vx, vy);
                                }
                            }
                            return;
                        }
                        i64 vx = me_u.vx, vy = me_u.vy;
                        if (vx == 0 && vy == 0) return;
                        for (i64 st = 0; st < nst; ++st) {
                            i64 nx_p = px_out, ny_p = py_out;
                            i64 tvx = vx, tvy = vy;
                            move_body(lm_u, gi.cfg.body_r, nx_p, ny_p, tvx, tvy);
                            if (!body_safe_at(gi, nx_p, ny_p, hi.step_s)) break;
                            px_out = nx_p;
                            py_out = ny_p;
                        }
                    };

                    i64 aim_x[3], aim_y[3];
                    aim_x[0] = me_u.x;
                    aim_y[0] = me_u.y;
                    project_me_u(lead_half, aim_x[1], aim_y[1]);
                    project_me_u(lead_full, aim_x[2], aim_y[2]);

                    i64 used_ux[3] = {}, used_uy[3] = {};
                    int n_used = 0;

                    i64 base_w = (dist_now <= 3400) ? 340 : (dist_now <= 5000 ? 235 : 130);
                    if (alive_enemies >= 2) base_w = (base_w * 7) / 10;

                    for (int ai = 0; ai < 3; ++ai) {
                        i64 ux = 0, uy = 0;
                        if (!scale_to(aim_x[ai] - rx, aim_y[ai] - ry, UNIT, ux, uy)) continue;
                        bool dup = false;
                        for (int j = 0; j < n_used; ++j) {
                            if (ux * used_ux[j] + uy * used_uy[j] >= 995000) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) continue;
                        used_ux[n_used] = ux;
                        used_uy[n_used] = uy;
                        ++n_used;

                        Dart pd;
                        pd.st = D_OUT;
                        pd.x = rx;
                        pd.y = ry;
                        pd.vx = ux;
                        pd.vy = uy;
                        pd.left = gi.cfg.range;
                        pd.age = 0;

                        PhantomRay ray;
                        ray.owner = k;
                        ray.weight = (ai == 1) ? base_w : (base_w * 85) / 100;
                        bool any_future_seg = false;

                        for (i64 sim_s = rel_step + 1; sim_s < t + 12; ++sim_s) {
                            if (!dart_flying(pd.st)) break;
                            const Map& lm_s = map_at_step(sim_s);
                            const i64 spd = dart_step_len(gi.cfg, pd);
                            const i64 x0 = pd.x, y0 = pd.y;
                            i64 x1 = x0, y1 = y0;
                            ++pd.age;
                            if (pd.st == D_OUT) {
                                const i64 m1 = imin(spd, pd.left);
                                x1 = x0 + rdiv(pd.vx * m1, UNIT);
                                y1 = y0 + rdiv(pd.vy * m1, UNIT);
                                pd.left -= m1;
                            } else if (spd > 0) {
                                const i64 gx = g_now.p[k].x - x0, gy = g_now.p[k].y - y0;
                                const i64 gl = ilen(gx, gy);
                                if (gl <= spd) {
                                    x1 = g_now.p[k].x;
                                    y1 = g_now.p[k].y;
                                } else {
                                    x1 = x0 + rdiv(gx * spd, gl);
                                    y1 = y0 + rdiv(gy * spd, gl);
                                }
                            }
                            i64 hx, hy;
                            const bool hit_w = seg_wall(lm_s, x0, y0, x1, y1, hx, hy);
                            if (hit_w) {
                                x1 = hx;
                                y1 = hy;
                            }
                            if (sim_s >= t) {
                                const int h = int(sim_s - t);
                                if (h < 14) {
                                    ray.seg[h] = PhantomSeg{x0, y0, x1, y1, true};
                                    any_future_seg = true;
                                }
                            }
                            pd.x = x1;
                            pd.y = y1;
                            if (hit_w) break;
                            if (pd.st == D_OUT && pd.left <= 0) {
                                pd.st = D_BACK;
                                pd.age = 0;
                            } else if (pd.st == D_BACK) {
                                if (ilen(pd.x - g_now.p[k].x, pd.y - g_now.p[k].y) <= gi.cfg.catch_r) break;
                            }
                        }
                        if (any_future_seg) ph_rays.push_back(ray);
                    }
                }

                if (idx == 0 && hi.free_hand && dist_now <= 4400 && !wall_between(map_at_step(t), hi.x, hi.y, me_now.x, me_now.y)) {
                    if (hi.cd == 0 && gi.cfg.dash_slash && dist_now <= 4200) {
                        i64 ux = 0, uy = 0;
                        if (scale_to(me_u.x - hi.x, me_u.y - hi.y, imin(2250, dist_now), ux, uy)) {
                            ph_melees.push_back(PhantomMelee{k, hi.x + ux, hi.y + uy, gi.cfg.slash_reach - 40, 240, 3});
                        }
                    } else if (dist_now <= 2550) {
                        i64 ux = 0, uy = 0;
                        scale_to(me_u.x - hi.x, me_u.y - hi.y, imin(950, dist_now), ux, uy);
                        ph_melees.push_back(PhantomMelee{k, hi.x + ux, hi.y + uy, gi.cfg.slash_reach - 40, 310, 2});
                    }
                }
            }
        }
    }

    // 36-Angle x 8-Trajectory Exact Envelope Throw Solver!
    // Simulates target enemy's exact state-machine timers (S_DASH, S_STUN, S_RECALL, S_SLASHED...) + 8 distinct movement hypotheses
    // and tests 36 throw angles across full 12-step outbound trajectory with reactive dodge & reactive parry accounting!
    void find_best_throws(const GameInfo& gi, const Obs& o, i64 tmx, i64 tmy, int alive_enemies,
                          const int* targets, int n_targets, std::vector<ThrowCandidate>& out_throws) const {
        out_throws.clear();
        const Player& me = o.me();
        const Map& lm_now = map_at_step(o.t);

        // Compute exact release point at end of step o.t + THROW_PRE - 1
        i64 rel_x = me.x, rel_y = me.y;
        {
            i64 vx = me.vx, vy = me.vy;
            for (i64 s = 0; s < gi.cfg.throw_pre - 1; ++s) {
                i64 tvx = 0, tvy = 0;
                if (tmx || tmy) {
                    const i64 sp = rdiv(gi.cfg.run_v * gi.cfg.throw_move, 100);
                    scale_to(tmx, tmy, sp, tvx, tvy);
                }
                i64 dvx = tvx - vx, dvy = tvy - vy;
                cap_len(dvx, dvy, gi.cfg.acc);
                vx += dvx; vy += dvy;
                move_body(map_at_step(o.t + s), gi.cfg.body_r, rel_x, rel_y, vx, vy);
            }
        }

        // Precompute teammate trajectories over 14 steps to reject friendly fire
        i64 mate_x[MAXP][15], mate_y[MAXP][15];
        bool has_mates = false;
        if (gi.cfg.mode == M_TEAM) {
            for (int k = 0; k < o.n; ++k) {
                if (!is_mate(gi, k) || !g_now.p[k].alive) continue;
                has_mates = true;
                i64 px = g_now.p[k].x, py = g_now.p[k].y, vx = g_now.p[k].vx, vy = g_now.p[k].vy;
                mate_x[k][0] = px; mate_y[k][0] = py;
                for (int h = 1; h <= 14; ++h) {
                    px += vx; py += vy;
                    mate_x[k][h] = px; mate_y[k][h] = py;
                }
            }
        }

        const i64 hit_r = gi.cfg.body_r + gi.cfg.dart_r;
        const bool is_duel_like = (gi.cfg.mode == M_DUEL || alive_enemies <= 1);

        std::vector<ThrowCandidate> all_cands;
        all_cands.reserve(52);

        for (int ti = 0; ti < n_targets; ++ti) {
            const int k = targets[ti];
            if (k < 0) continue;
            const Player& E0 = g_now.p[k];
            const Dart& ED0 = g_now.d[k];
            const bool e_armed = (ED0.st == D_HAND);
            const bool e_disarmed = enemy_disarmed_window(E0, ED0, me);
            const i64 dist_e_now = ilen(E0.x - rel_x, E0.y - rel_y);

            const int bias_shift = int(iclamp(trk[k].lat_bias / 180, -4, 4));
            const int w_hyp[8] = {24, 18, 12, 13 + bias_shift, 13 - bias_shift, 7, 7, 6};

            // Simulate 8 enemy trajectories E_x[b][0..14], E_y[b][0..14], E_free[b][0..14]
            // b=0: full avg_v, b=1: 50% avg_v, b=2: stop, b=3: strafe +90, b=4: strafe -90, b=5: advance, b=6: retreat,
            // b=7: conservative from raw observation o.p[k] (already stopped/backed up during hidden window!)
            i64 Ex[8][15], Ey[8][15];
            bool Efree[8][15];

            i64 to_me_x = me.x - E0.x, to_me_y = me.y - E0.y;
            if (to_me_x == 0 && to_me_y == 0) { to_me_x = UNIT; to_me_y = 0; }
            scale_to(to_me_x, to_me_y, UNIT, to_me_x, to_me_y);

            for (int b = 0; b < 8; ++b) {
                Player P = (b == 7 && o.p[k].vis) ? o.p[k] : E0;
                Ex[b][0] = P.x;
                Ey[b][0] = P.y;
                Efree[b][0] = (P.st == S_FREE);

                i64 des_mx = 0, des_my = 0;
                if (ED0.st == D_GROUND && b <= 1) {
                    scale_to(ED0.x - P.x, ED0.y - P.y, 1000, des_mx, des_my);
                } else if (b == 0) {
                    vel_to_action_mv(gi.cfg, trk[k].avg_vx, trk[k].avg_vy, des_mx, des_my);
                } else if (b == 1) {
                    vel_to_action_mv(gi.cfg, trk[k].avg_vx / 2, trk[k].avg_vy / 2, des_mx, des_my);
                } else if (b == 2) {
                    des_mx = 0; des_my = 0;
                } else if (b == 3) {
                    des_mx = -to_me_y; des_my = to_me_x;
                } else if (b == 4) {
                    des_mx = to_me_y; des_my = -to_me_x;
                } else if (b == 5) {
                    des_mx = to_me_x; des_my = to_me_y;
                } else {
                    des_mx = -to_me_x; des_my = -to_me_y;
                }

                for (int h = 0; h < 14; ++h) {
                    const i64 sim_t = o.t + h;
                    const Map& lm_h = map_at_step(sim_t);
                    if (P.st == S_DASH && g_now.dash_moving(P)) {
                        i64 vx = rdiv(P.ax * gi.cfg.dash_v, UNIT), vy = rdiv(P.ay * gi.cfg.dash_v, UNIT);
                        move_body(lm_h, gi.cfg.body_r, P.x, P.y, vx, vy);
                        if (P.timer == gi.cfg.dash_post + 1) {
                            P.vx = rdiv(vx * gi.cfg.run_v, imax(1, gi.cfg.dash_v));
                            P.vy = rdiv(vy * gi.cfg.run_v, imax(1, gi.cfg.dash_v));
                        } else {
                            P.vx = vx; P.vy = vy;
                        }
                    } else if (P.st == S_STUN) {
                        i64 vx = P.vx, vy = P.vy;
                        move_body(lm_h, gi.cfg.body_r, P.x, P.y, vx, vy);
                        P.vx = rdiv(vx * gi.cfg.kick_keep, 1000);
                        P.vy = rdiv(vy * gi.cfg.kick_keep, 1000);
                    } else {
                        i64 pct = (P.st == S_FREE) ? 100 : ((P.st == S_THROW || P.st == S_THROWN) ? gi.cfg.throw_move : 0);
                        i64 mx = des_mx, my = des_my;
                        if (pct > 0 && (mx || my)) {
                            make_move_pit_safe(gi, P.x, P.y, P.vx, P.vy, sim_t, mx, my);
                        }
                        i64 tvx = 0, tvy = 0;
                        if (pct > 0 && (mx || my)) {
                            const i64 L = ilen(mx, my);
                            const i64 sp = rdiv(gi.cfg.run_v * pct * imin(L, 1000), 100 * 1000);
                            scale_to(mx, my, sp, tvx, tvy);
                        }
                        i64 dvx = tvx - P.vx, dvy = tvy - P.vy;
                        cap_len(dvx, dvy, gi.cfg.acc);
                        P.vx += dvx; P.vy += dvy;
                        move_body(lm_h, gi.cfg.body_r, P.x, P.y, P.vx, P.vy);
                    }
                    if (P.st != S_FREE) {
                        if (--P.timer <= 0) {
                            if (P.st == S_THROW) { P.st = S_THROWN; P.timer = gi.cfg.throw_post; }
                            else if (P.st == S_SLASH) { P.st = S_SLASHED; P.timer = gi.cfg.slash_post; }
                            else if (P.st == S_KICK) { P.st = S_KICKED; P.timer = gi.cfg.kick_post; }
                            else { P.st = S_FREE; P.timer = 0; }
                        }
                    }
                    Ex[b][h + 1] = P.x;
                    Ey[b][h + 1] = P.y;
                    Efree[b][h + 1] = (P.st == S_FREE);
                }
            }

            // Center aim direction toward b=1 (50% lead / exact locked landing point!)
            const i64 approx_d = ilen(E0.x - rel_x, E0.y - rel_y);
            const int aim_h = int(iclamp(gi.cfg.throw_pre + approx_d / 760, 2, 13));
            i64 center_ux = 0, center_uy = 0;
            if (!scale_to(Ex[1][aim_h] - rel_x, Ey[1][aim_h] - rel_y, UNIT, center_ux, center_uy)) {
                if (!scale_to(E0.x - rel_x, E0.y - rel_y, UNIT, center_ux, center_uy)) continue;
            }

            // Scan 25 finely spaced angles (-48 deg .. +48 deg in 4-deg steps) for primary target, 13 for secondary
            const int half_n = (ti == 0) ? 12 : 6;
            for (int si = -half_n; si <= half_n; ++si) {
                i64 ux, uy;
                rot_deg01(center_ux, center_uy, i64(si) * 400LL, ux, uy);

                // Trace full 12-step outbound dart trajectory from (rel_x, rel_y)
                Dart pd;
                pd.st = D_OUT;
                pd.x = rel_x;
                pd.y = rel_y;
                pd.vx = ux;
                pd.vy = uy;
                pd.left = gi.cfg.range;
                pd.age = 0;

                i64 dx0[15] = {}, dy0[15] = {}, dx1[15] = {}, dy1[15] = {};
                bool seg_on[15] = {};
                bool wall_drop = false;
                i64 drop_x = rel_x, drop_y = rel_y;
                int first_flight_h = int(gi.cfg.throw_pre);  // default h = 2

                for (int h = first_flight_h; h < 15 && pd.st == D_OUT; ++h) {
                    const Map& lm_h = map_at_step(o.t + h);
                    const i64 spd = dart_step_len(gi.cfg, pd);
                    const i64 x0 = pd.x, y0 = pd.y;
                    ++pd.age;
                    const i64 m1 = imin(spd, pd.left);
                    i64 x1 = x0 + rdiv(ux * m1, UNIT);
                    i64 y1 = y0 + rdiv(uy * m1, UNIT);
                    pd.left -= m1;
                    i64 hx, hy;
                    if (seg_wall(lm_h, x0, y0, x1, y1, hx, hy)) {
                        x1 = hx; y1 = hy;
                        wall_drop = true;
                        drop_x = hx; drop_y = hy;
                    }
                    dx0[h] = x0; dy0[h] = y0; dx1[h] = x1; dy1[h] = y1;
                    seg_on[h] = true;
                    pd.x = x1; pd.y = y1;
                    if (wall_drop) break;
                    if (pd.left <= 0) break;
                }

                // Reject immediate close wall hit (< 1300 mm) unless point-blank kill
                if (wall_drop && ilen(drop_x - rel_x, drop_y - rel_y) < 1200) continue;

                // Reject friendly fire on outbound path
                if (has_mates) {
                    bool hits_mate = false;
                    for (int mk = 0; mk < o.n && !hits_mate; ++mk) {
                        if (!is_mate(gi, mk) || !g_now.p[mk].alive) continue;
                        for (int h = first_flight_h; h < 14; ++h) {
                            if (!seg_on[h]) continue;
                            if (seg_near_origin(dx0[h] - mate_x[mk][h], dy0[h] - mate_y[mk][h],
                                                dx1[h] - mate_x[mk][h + 1], dy1[h] - mate_y[mk][h + 1], hit_r + 80)) {
                                hits_mate = true;
                                break;
                            }
                        }
                    }
                    if (hits_mate) continue;
                }

                // Evaluate hit coverage & parry risk across the 8 enemy trajectories!
                const int react_h = int(gi.cfg.delay) + 1;  // h = 5: first step enemy observes our S_THROW
                int hit_prob = 0;
                int parry_risk = 0;

                for (int b = 0; b < 8; ++b) {
                    bool hit_b = false;
                    bool parried_b = false;
                    int free_react_steps = 0;

                    for (int h = first_flight_h; h < 14; ++h) {
                        if (!seg_on[h]) break;
                        if (h >= react_h && Efree[b][h]) ++free_react_steps;

                        // Check if armed enemy can PARRY our dart at start of step h (requires A_MELEE given at h - 1 >= react_h!)
                        if (e_armed && gi.cfg.block && (h - 1) >= react_h && Efree[b][h - 1]) {
                            const i64 d_start = ilen(dx0[h] - Ex[b][h], dy0[h] - Ey[b][h]);
                            if (d_start > hit_r && d_start <= gi.cfg.slash_reach - 40 &&
                                !wall_between(map_at_step(o.t + h), Ex[b][h], Ey[b][h], dx0[h], dy0[h])) {
                                parried_b = true;
                                break;
                            }
                        }

                        // Avoid double-counting dodge speed on pre-juking branches (b = 3..6), shrink properly on b = 0,1,2,7
                        i64 eff_r = hit_r;
                        if (b >= 3 && b <= 6) {
                            eff_r = (free_react_steps > 0) ? (hit_r - 85) : hit_r;
                        } else if (free_react_steps > 0) {
                            const i64 px = -uy, py = ux;
                            const i64 rel_side = (Ex[b][h] - dx0[h]) * px + (Ey[b][h] - dy0[h]) * py;
                            const i64 esc_ux = (rel_side >= 0) ? px : -px;
                            const i64 esc_uy = (rel_side >= 0) ? py : -py;
                            const i64 test_x = Ex[b][h] + rdiv(esc_ux * 350, UNIT);
                            const i64 test_y = Ey[b][h] + rdiv(esc_uy * 350, UNIT);
                            const Map& lm_h = map_at_step(o.t + h);
                            const bool pinned = !body_safe_at(gi, test_x, test_y, o.t + h) ||
                                                circle_hits_wall(lm_h, gi.cfg.body_r, test_x, test_y);
                            const i64 shrink = pinned ? (i64(free_react_steps) * 65LL)
                                                      : (145LL + i64(free_react_steps - 1) * 185LL);
                            eff_r = imax(220LL, hit_r - shrink);
                        }

                        if (seg_near_origin(dx0[h] - Ex[b][h], dy0[h] - Ey[b][h],
                                            dx1[h] - Ex[b][h + 1], dy1[h] - Ey[b][h + 1], eff_r)) {
                            hit_b = true;
                            break;
                        }
                    }

                    if (parried_b) parry_risk += w_hyp[b];
                    else if (hit_b) hit_prob += w_hyp[b];
                }

                const bool bush_scout = (is_duel_like && trk[k].is_ghost && !wall_drop && si == 0);

                if (!bush_scout) {
                    int min_req = 0;
                    if (wall_drop || parry_risk >= 30) {
                        min_req = is_duel_like ? (e_disarmed ? 46 : 60) : 74;
                    } else if (is_duel_like && parry_risk <= 10 && dist_e_now >= 4400) {
                        min_req = 28;
                    } else {
                        min_req = is_duel_like ? (e_disarmed ? 25 : 35) : (e_disarmed ? 40 : 56);
                    }
                    if (hit_prob < min_req) continue;
                }

                ThrowCandidate tc;
                tc.act.mx = tmx;
                tc.act.my = tmy;
                tc.act.act = A_THROW;
                tc.act.ax = ux;
                tc.act.ay = uy;
                tc.hit_prob = bush_scout ? imax(hit_prob, 28) : hit_prob;
                tc.parry_risk = parry_risk;
                tc.wall_drop = wall_drop;
                tc.drop_x = drop_x;
                tc.drop_y = drop_y;
                tc.pre_rank_score = i64(tc.hit_prob) * 3500LL - (wall_drop ? 28000LL : 0LL) - i64(parry_risk) * 380LL;
                all_cands.push_back(tc);
            }
        }

        // Also add Defensive Clash-Intercept throw if a lethal enemy dart is within 3300mm
        if (gi.cfg.clash) {
            for (int k = 0; k < o.n; ++k) {
                if (k == o.seat || is_mate(gi, k) || !dart_flying(g_now.d[k].st)) continue;
                const Dart& D = g_now.d[k];
                if (ilen(D.x - rel_x, D.y - rel_y) <= 3300) {
                    i64 ux, uy;
                    if (scale_to(D.x - rel_x, D.y - rel_y, UNIT, ux, uy)) {
                        ThrowCandidate tc;
                        tc.act.mx = tmx; tc.act.my = tmy; tc.act.act = A_THROW; tc.act.ax = ux; tc.act.ay = uy;
                        tc.is_clash = true;
                        tc.pre_rank_score = 40000LL;
                        all_cands.push_back(tc);
                    }
                }
            }
        }

        std::sort(all_cands.begin(), all_cands.end(), [](const ThrowCandidate& a, const ThrowCandidate& b) {
            return a.pre_rank_score > b.pre_rank_score;
        });

        // Deduplicate within ~5 degrees and keep top 5 throw candidates for full Game::step survival verification!
        for (const ThrowCandidate& tc : all_cands) {
            bool dup = false;
            for (const ThrowCandidate& kept : out_throws) {
                if (tc.act.ax * kept.act.ax + tc.act.ay * kept.act.ay >= 996000) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                out_throws.push_back(tc);
                if (out_throws.size() >= 5) break;
            }
        }
    }

    bool nav_step_toward(const Obs& o, i64 gx, i64 gy, i64& mx, i64& my, int& req_dash_dir) const {
        req_dash_dir = -1;
        const Player& me = o.me();
        const int sx = iclamp(cell_index(me.x), 0, nx - 1);
        const int sy = iclamp(cell_index(me.y), 0, ny - 1);
        const int ex = iclamp(cell_index(gx), 0, nx - 1);
        const int ey = iclamp(cell_index(gy), 0, ny - 1);
        if (sx == ex && sy == ey) {
            mx = gx - me.x;
            my = gy - me.y;
            return (mx != 0 || my != 0);
        }
        int tid = ey * nx + ex;
        if (dist_from_me[size_t(tid)] >= INF_DIST) {
            i64 best_d2 = -1;
            int best_id = -1;
            for (int id = 0; id < ncells; ++id) {
                if (dist_from_me[size_t(id)] >= INF_DIST) continue;
                const i64 cx = cell_center(id % nx), cy = cell_center(id / nx);
                const i64 d2 = (cx - gx) * (cx - gx) + (cy - gy) * (cy - gy);
                if (best_d2 < 0 || d2 < best_d2) {
                    best_d2 = d2;
                    best_id = id;
                }
            }
            if (best_id < 0 || best_id == sy * nx + sx) return false;
            tid = best_id;
        }
        const int hop = first_hop_from_me[size_t(tid)];
        if (hop >= 100) {
            req_dash_dir = hop - 100;
            mx = SYM16_X[req_dash_dir];
            my = SYM16_Y[req_dash_dir];
            return true;
        }
        if (hop >= 0 && hop < 8) {
            static const int DX8[8] = {1, 1, 0, -1, -1, -1, 0, 1};
            static const int DY8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
            const int ncx = sx + DX8[hop], ncy = sy + DY8[hop];
            if (ncx == ex && ncy == ey) {
                mx = gx - me.x;
                my = gy - me.y;
            } else {
                mx = cell_center(ncx) - me.x;
                my = cell_center(ncy) - me.y;
            }
            return true;
        }
        return false;
    }

    Action my_rollout_policy(const GameInfo& gi, const Game& g, const Action& a0, int h, i64 goal_x, i64 goal_y) const {
        const int seat = gi.seat;
        const Player& me = g.p[seat];
        const Dart& md = g.d[seat];
        Action a;
        if (!me.alive) return a;

        if (me.st == S_RECALL) {
            const i64 R_danger = gi.cfg.body_r + gi.cfg.dart_r + 380;
            for (int k = 0; k < g.n; ++k) {
                if (k == seat || !dart_flying(g.d[k].st)) continue;
                const i64 d = ilen(g.d[k].x - me.x, g.d[k].y - me.y);
                if (d <= R_danger + 950) {
                    i64 px = -(g.d[k].y - me.y), py = (g.d[k].x - me.x);
                    if (px == 0 && py == 0) { px = 1000; py = 0; }
                    scale_to(px, py, 1000, px, py);
                    make_move_pit_safe(gi, me.x, me.y, me.vx, me.vy, g.t, px, py);
                    a.mx = px;
                    a.my = py;
                    return a;
                }
            }
            return a;
        }

        if (can_effective_dash_melee(gi.cfg, me)) {
            const Map& lm0 = map_at_step(g.t);
            const Map& lm1 = map_at_step(g.t + 1);
            i64 sx = me.x, sy = me.y;
            i64 dvx = -me.vx, dvy = -me.vy;
            cap_len(dvx, dvy, gi.cfg.acc);
            i64 svx = me.vx + dvx, svy = me.vy + dvy;
            move_body(lm0, gi.cfg.body_r, sx, sy, svx, svy);
            if (body_safe_at(gi, sx, sy, g.t)) {
                i64 dvx2 = -svx, dvy2 = -svy;
                cap_len(dvx2, dvy2, gi.cfg.acc);
                svx += dvx2;
                svy += dvy2;
                i64 sx2 = sx, sy2 = sy;
                move_body(lm1, gi.cfg.body_r, sx2, sy2, svx, svy);
                if (body_safe_at(gi, sx2, sy2, g.t + 1) && body_safe_at(gi, sx2, sy2, g.t + 8)) {
                    if (md.st == D_HAND) {
                        const i64 safe_reach = gi.cfg.slash_reach - 190;
                        for (int k = 0; k < g.n; ++k) {
                            if (k == seat || is_mate(gi, k) || !g.p[k].alive || trk[k].is_ghost) continue;
                            const i64 ex = g.p[k].x + g.p[k].vx, ey = g.p[k].y + g.p[k].vy;
                            const i64 dx = ex - sx2, dy = ey - sy2;
                            if (dx * dx + dy * dy <= safe_reach * safe_reach &&
                                !wall_between(lm1, sx2, sy2, ex, ey)) {
                                a.act = A_MELEE;
                                a.ax = dx;
                                a.ay = dy;
                                return a;
                            }
                        }
                    }
                }
            }
            return a;
        }

        if (me.st != S_FREE && me.st != S_THROW && me.st != S_THROWN) {
            return a;
        }

        int threat_d = -1;
        i64 best_td = 999999;
        for (int k = 0; k < g.n; ++k) {
            if (k == seat || !dart_flying(g.d[k].st)) continue;
            const i64 dd = ilen(g.d[k].x - me.x, g.d[k].y - me.y);
            if (dd < 2450 && dd < best_td) {
                best_td = dd;
                threat_d = k;
            }
        }
        if (threat_d >= 0) {
            const Dart& D = g.d[threat_d];
            i64 fx = D.vx, fy = D.vy;
            if (D.st != D_OUT || (fx == 0 && fy == 0)) {
                fx = g.p[threat_d].x - D.x;
                fy = g.p[threat_d].y - D.y;
            }
            if (fx != 0 || fy != 0) {
                i64 p1x = -fy, p1y = fx;
                i64 p2x = fy, p2y = -fx;
                scale_to(p1x, p1y, 1000, p1x, p1y);
                scale_to(p2x, p2y, 1000, p2x, p2y);
                i64 c1x = p1x, c1y = p1y, c2x = p2x, c2y = p2y;
                make_move_pit_safe(gi, me.x, me.y, me.vx, me.vy, g.t, c1x, c1y);
                make_move_pit_safe(gi, me.x, me.y, me.vx, me.vy, g.t, c2x, c2y);

                bool already_close_at_h0 = dart_flying(g_now.d[threat_d].st) &&
                                           (ilen(g_now.d[threat_d].x - g_now.p[seat].x, g_now.d[threat_d].y - g_now.p[seat].y) < 2550);
                bool pick1 = false;
                if (already_close_at_h0 && h <= 2 && a0.act == A_NONE && (a0.mx != 0 || a0.my != 0)) {
                    pick1 = (a0.mx * p1x + a0.my * p1y >= 0);
                } else {
                    const i64 relx = me.x - D.x, rely = me.y - D.y;
                    pick1 = (relx * p1x + rely * p1y >= 0);
                }
                if (pick1) {
                    a.mx = (c1x || c1y) ? c1x : c2x;
                    a.my = (c1x || c1y) ? c1y : c2y;
                } else {
                    a.mx = (c2x || c2y) ? c2x : c1x;
                    a.my = (c2x || c2y) ? c2y : c1y;
                }
                return a;
            }
        }

        if (md.st == D_GROUND) {
            const i64 ddx = md.x - me.x, ddy = md.y - me.y;
            if (ddx * ddx + ddy * ddy <= 3200LL * 3200LL && body_safe_at(gi, md.x, md.y, g.t + 6)) {
                a.mx = ddx;
                a.my = ddy;
                cap_len(a.mx, a.my, 1000);
                make_move_pit_safe(gi, me.x, me.y, me.vx, me.vy, g.t, a.mx, a.my);
                return a;
            }
        }

        if (h <= 2 && (a0.mx != 0 || a0.my != 0)) {
            a.mx = a0.mx;
            a.my = a0.my;
            make_move_pit_safe(gi, me.x, me.y, me.vx, me.vy, g.t, a.mx, a.my);
            return a;
        }

        const int cx = iclamp(cell_index(me.x), 0, nx - 1);
        const int cy = iclamp(cell_index(me.y), 0, ny - 1);
        int best_nd = dist_to_goal[size_t(cy * nx + cx)];
        int bx = cx, by = cy;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (!dx && !dy) continue;
                const int ax = cx + dx, ay = cy + dy;
                if (ax < 0 || ax >= nx || ay < 0 || ay >= ny) continue;
                const int nd = dist_to_goal[size_t(ay * nx + ax)];
                if (nd < best_nd) {
                    best_nd = nd;
                    bx = ax;
                    by = ay;
                }
            }
        }
        if (bx != cx || by != cy) {
            a.mx = cell_center(bx) - me.x;
            a.my = cell_center(by) - me.y;
        } else {
            a.mx = goal_x - me.x;
            a.my = goal_y - me.y;
        }
        if (a.mx != 0 || a.my != 0) scale_to(a.mx, a.my, 1000, a.mx, a.my);
        make_move_pit_safe(gi, me.x, me.y, me.vx, me.vy, g.t, a.mx, a.my);
        return a;
    }

    void fill_enemy_rollout_actions(const GameInfo& gi, const Game& g, int h, int branch_mode, Action* acts) const {
        const int seat = gi.seat;
        const Player& me = g.p[seat];
        const Dart& md = g.d[seat];
        const bool can_react = (h > int(gi.cfg.delay));
        const Map& lm = map_at_step(g.t);

        for (int k = 0; k < g.n; ++k) {
            if (k == seat) continue;
            acts[k] = Action();
            const Player& E = g.p[k];
            const Dart& ED = g.d[k];
            if (!E.alive || E.unknown || trk[k].is_ghost) continue;

            if (is_mate(gi, k)) {
                i64 mx = 0, my = 0;
                vel_to_action_mv(gi.cfg, trk[k].avg_vx, trk[k].avg_vy, mx, my);
                make_move_pit_safe(gi, E.x, E.y, E.vx, E.vy, g.t, mx, my);
                acts[k].mx = mx;
                acts[k].my = my;
                continue;
            }

            if (can_react && dart_flying(md.st)) {
                const i64 d_to_dart = ilen(md.x - E.x, md.y - E.y);
                if (d_to_dart <= 2800) {
                    i64 fx = md.vx, fy = md.vy;
                    if (md.st != D_OUT) {
                        fx = me.x - md.x;
                        fy = me.y - md.y;
                    }
                    const i64 spd = dart_step_len(gi.cfg, md);
                    i64 dx1 = md.x, dy1 = md.y;
                    if (md.st == D_OUT) {
                        const i64 m1 = imin(spd, md.left);
                        dx1 += rdiv(md.vx * m1, UNIT);
                        dy1 += rdiv(md.vy * m1, UNIT);
                    } else if (spd > 0) {
                        const i64 gl = ilen(fx, fy);
                        if (gl <= spd) { dx1 = me.x; dy1 = me.y; }
                        else { dx1 += rdiv(fx * spd, gl); dy1 += rdiv(fy * spd, gl); }
                    }

                    const i64 d_next = ilen(dx1 - E.x, dy1 - E.y);
                    if (branch_mode == 1 && E.st == S_FREE && ED.st == D_HAND && gi.cfg.block &&
                        d_next >= 650 && d_next <= gi.cfg.slash_reach - 30 && !wall_between(lm, E.x, E.y, dx1, dy1)) {
                        acts[k].act = A_MELEE;
                        acts[k].ax = dx1 - E.x;
                        acts[k].ay = dy1 - E.y;
                        continue;
                    }

                    if (fx != 0 || fy != 0) {
                        i64 p1x = -fy, p1y = fx;
                        i64 p2x = fy, p2y = -fx;
                        scale_to(p1x, p1y, 1000, p1x, p1y);
                        scale_to(p2x, p2y, 1000, p2x, p2y);
                        const i64 relx = E.x - md.x, rely = E.y - md.y;
                        bool pick1 = (relx * p1x + rely * p1y >= 0);
                        if (branch_mode == 1 && !(E.st == S_FREE && ED.st == D_HAND)) pick1 = !pick1;
                        i64 dmx = pick1 ? p1x : p2x;
                        i64 dmy = pick1 ? p1y : p2y;
                        make_move_pit_safe(gi, E.x, E.y, E.vx, E.vy, g.t, dmx, dmy);
                        acts[k].mx = dmx;
                        acts[k].my = dmy;
                        if (E.st == S_FREE && E.cd == 0 && d_to_dart >= 1400 && d_to_dart <= 2500) {
                            i64 tx = E.x, ty = E.y;
                            for (i64 ds = 0; ds < gi.cfg.dash_t; ++ds) {
                                i64 vx = rdiv(dmx * gi.cfg.dash_v, UNIT), vy = rdiv(dmy * gi.cfg.dash_v, UNIT);
                                move_body(lm, gi.cfg.body_r, tx, ty, vx, vy);
                            }
                            if (body_safe_at(gi, tx, ty, g.t + 8)) {
                                acts[k].act = A_DASH;
                                acts[k].ax = dmx;
                                acts[k].ay = dmy;
                            }
                        }
                        continue;
                    }
                }
            }

            const i64 dist_me = ilen(me.x - E.x, me.y - E.y);
            const i64 h0_dist_me = ilen(g_now.p[seat].x - g_now.p[k].x, g_now.p[seat].y - g_now.p[k].y);
            if (E.st == S_FREE && !wall_between(lm, E.x, E.y, me.x, me.y)) {
                // Causal reaction rule: enemy cannot telepathically swing at a surprise dash from >1.95m before h > delay!
                if (ED.st == D_HAND && dist_me <= gi.cfg.slash_reach - 80 && (can_react || h0_dist_me <= 1950)) {
                    acts[k].act = A_MELEE;
                    acts[k].ax = me.x + me.vx - E.x;
                    acts[k].ay = me.y + me.vy - E.y;
                    continue;
                }
                if (can_react && ED.st == D_HAND && me.st == S_DASH && dist_me <= 4800) {
                    i64 lx = me.x, ly = me.y;
                    const i64 rem_d = imax(0, imin(gi.cfg.dash_t, me.timer - gi.cfg.dash_post));
                    for (i64 s = 0; s < rem_d; ++s) {
                        i64 vx = rdiv(me.ax * gi.cfg.dash_v, UNIT), vy = rdiv(me.ay * gi.cfg.dash_v, UNIT);
                        move_body(lm, gi.cfg.body_r, lx, ly, vx, vy);
                    }
                    if (!wall_between(lm, E.x, E.y, lx, ly) && ilen(lx - E.x, ly - E.y) <= 4600) {
                        acts[k].act = A_THROW;
                        acts[k].ax = lx - E.x;
                        acts[k].ay = ly - E.y;
                    }
                } else if (can_react && ED.st == D_HAND && dist_me <= 4200 &&
                           (me.st == S_SLASHED || me.st == S_KICKED || me.st == S_RECALL)) {
                    acts[k].act = A_THROW;
                    acts[k].ax = me.x - E.x;
                    acts[k].ay = me.y - E.y;
                } else if (branch_mode == 1 && h == 0 && ED.st == D_HAND && dist_me <= 4400) {
                    const i64 ft = 2 + dist_me / 800;
                    acts[k].act = A_THROW;
                    acts[k].ax = (me.x + me.vx * ft / 2) - E.x;
                    acts[k].ay = (me.y + me.vy * ft / 2) - E.y;
                }
            }

            if ((ED.st == D_BACK || ED.st == D_CALL) && dist_me <= 6600) {
                const i64 vx_me = me.x - ED.x, vy_me = me.y - ED.y;
                const i64 vx_e = E.x - ED.x, vy_e = E.y - ED.y;
                const i64 d_ed_me = ilen(vx_me, vy_me);
                if (d_ed_me <= 5200 && (vx_me * vx_e + vy_me * vy_e > 0)) {
                    i64 pull_x = (ED.x + vx_me * 2) - E.x;
                    i64 pull_y = (ED.y + vy_me * 2) - E.y;
                    if (pull_x != 0 || pull_y != 0) {
                        scale_to(pull_x, pull_y, 1000, pull_x, pull_y);
                        make_move_pit_safe(gi, E.x, E.y, E.vx, E.vy, g.t, pull_x, pull_y);
                        acts[k].mx = pull_x;
                        acts[k].my = pull_y;
                        continue;
                    }
                }
            }

            i64 mx = 0, my = 0;
            if (!can_react && branch_mode == 2) {
                mx = E.x - me.x;
                my = E.y - me.y;
                if (mx != 0 || my != 0) scale_to(mx, my, 1000, mx, my);
            } else {
                const i64 vxm = rdiv(trk[k].avg_vx * trk[k].consistency, 850);
                const i64 vym = rdiv(trk[k].avg_vy * trk[k].consistency, 850);
                vel_to_action_mv(gi.cfg, vxm, vym, mx, my);
                if (ED.st == D_GROUND) {
                    scale_to(ED.x - E.x, ED.y - E.y, 1000, mx, my);
                }
            }
            make_move_pit_safe(gi, E.x, E.y, E.vx, E.vy, g.t, mx, my);
            acts[k].mx = mx;
            acts[k].my = my;
        }
    }

    struct RolloutOutcome {
        i64 real_score = 0;
        i64 phantom_pen = 0;
        i64 total_score() const { return real_score - phantom_pen; }
        bool survived = true;
        int enemy_kills = 0;
        int team_kills = 0;
        bool dart_dropped = false;
        bool melee_connected = false;
        bool blocked_dart = false;
        bool clashed = false;
    };

    RolloutOutcome evaluate_single_branch(const GameInfo& gi, const Action& a0, int branch_mode, int horizon,
                                          i64 goal_x, i64 goal_y, int alive_enemies_start) const {
        const int seat = gi.seat;
        Game g = g_now;
        const i64 start_kills = g.p[seat].kills;
        const i64 start_team_kills = g.p[seat].k_team;
        const i64 start_kslash = g.p[seat].k_slash;
        const i64 start_kickhits = g.p[seat].kick_hits;
        const i64 start_nblock = g.p[seat].n_block;
        const i64 start_nclash = g.p[seat].n_clash;

        int start_alive_opp = 0;
        for (int k = 0; k < g.n; ++k) {
            if (k != seat && !is_mate(gi, k) && g.p[k].alive) ++start_alive_opp;
        }

        i64 min_dart_margin = 999999;
        i64 phantom_pen = 0;
        int died_step = -1;
        bool mutual_kill_on_death = false;
        bool unsafe_dash_landing = false;

        Action acts[MAXP];
        const i64 hit_r = gi.cfg.body_r + gi.cfg.dart_r;

        for (int h = 0; h < horizon; ++h) {
            const i64 me_x0 = g.p[seat].x, me_y0 = g.p[seat].y;
            fill_enemy_rollout_actions(gi, g, h, branch_mode, acts);
            acts[seat] = (h == 0) ? a0 : my_rollout_policy(gi, g, a0, h, goal_x, goal_y);

            int prev_opp_alive = 0;
            for (int k = 0; k < g.n; ++k) if (k != seat && !is_mate(gi, k) && g.p[k].alive) ++prev_opp_alive;

            step_game(g, acts);

            const Player& me = g.p[seat];

            if (a0.act == A_DASH && me.alive && me.st == S_DASH && me.timer == gi.cfg.dash_post) {
                const Map& lm_h = map_at_step(g.t);
                for (int k = 0; k < g.n; ++k) {
                    if (k == seat || is_mate(gi, k) || !g.p[k].alive || trk[k].is_ghost) continue;
                    if (g.d[k].st == D_HAND && g.p[k].st != S_STUN) {
                        const i64 de = ilen(g.p[k].x - me.x, g.p[k].y - me.y);
                        if (de <= 3700 && !wall_between(lm_h, me.x, me.y, g.p[k].x, g.p[k].y)) {
                            unsafe_dash_landing = true;
                        }
                    }
                }
            }

            if (me.alive || died_step == h) {
                for (const PhantomRay& ray : ph_rays) {
                    if (h < 14 && ray.seg[h].active) {
                        const PhantomSeg& sg = ray.seg[h];
                        if (seg_near_origin(sg.x0 - me_x0, sg.y0 - me_y0, sg.x1 - me.x, sg.y1 - me.y, hit_r + 50)) {
                            const i64 disc = imax(40, 100 - h * 6);
                            phantom_pen += rdiv(310000LL * ray.weight * disc, 1000 * 100);
                        }
                    }
                }
                for (const PhantomMelee& pm : ph_melees) {
                    if (h <= pm.max_h) {
                        const i64 dx = me.x - pm.x, dy = me.y - pm.y;
                        if (dx * dx + dy * dy <= pm.radius * pm.radius) {
                            phantom_pen += rdiv(220000LL * pm.weight, 1000);
                        }
                    }
                }
            }

            if (!me.alive && died_step < 0) {
                for (int k = 0; k < g.n; ++k) {
                    if (k == seat || !dart_flying(g.d[k].st)) continue;
                    const i64 dd = ilen(g.d[k].x - me.x, g.d[k].y - me.y) - hit_r;
                    if (dd < min_dart_margin) min_dart_margin = dd;
                }
                died_step = h;
                int now_opp_alive = 0;
                for (int k = 0; k < g.n; ++k) if (k != seat && !is_mate(gi, k) && g.p[k].alive) ++now_opp_alive;
                if (now_opp_alive < prev_opp_alive && (start_alive_opp == 1 && now_opp_alive == 0)) {
                    mutual_kill_on_death = true;
                }
                break;
            }

            for (int k = 0; k < g.n; ++k) {
                if (k == seat || !dart_flying(g.d[k].st)) continue;
                const i64 dd = ilen(g.d[k].x - me.x, g.d[k].y - me.y) - hit_r;
                if (dd < min_dart_margin) min_dart_margin = dd;
            }
        }

        RolloutOutcome out;
        const Player& me = g.p[seat];
        const Dart& md = g.d[seat];

        const int my_new_team_kills = int(me.k_team - start_team_kills);
        const int my_true_kills = int((me.kills - start_kills) - my_new_team_kills);
        out.enemy_kills = my_true_kills;
        out.team_kills = my_new_team_kills;
        out.blocked_dart = (me.n_block > start_nblock);
        out.melee_connected = (me.k_slash > start_kslash) || (me.kick_hits > start_kickhits) || out.blocked_dart;
        out.clashed = (me.n_clash > start_nclash);
        out.phantom_pen = imin(phantom_pen, 350000LL);

        if (died_step >= 0) {
            out.survived = false;
            const i64 margin_tie = iclamp(min_dart_margin, -800, 400) * 18LL;
            const i64 move_tie = (a0.mx != 0 || a0.my != 0) ? 500LL : 0LL;
            out.real_score = -1000000LL + i64(died_step) * 28000LL + margin_tie + move_tie;
            if (mutual_kill_on_death) out.real_score += 240000LL;
            out.real_score += i64(my_true_kills) * 60000LL;
            out.phantom_pen = 0;
            return out;
        }

        i64 sc = 0;
        if (unsafe_dash_landing && my_true_kills == 0) {
            sc -= 85000LL;
        }

        if (min_dart_margin < 450) {
            const i64 pen = 450 - imax(0, min_dart_margin);
            sc -= pen * 95LL;
        }

        for (int k = 0; k < g.n; ++k) {
            if (k == seat || is_mate(gi, k) || !g.p[k].alive) continue;
            const Dart& ED = g.d[k];
            if (!dart_flying(ED.st)) continue;
            if (seg_near_origin(ED.x - me.x, ED.y - me.y, g.p[k].x - me.x, g.p[k].y - me.y, 1250)) {
                sc -= 13000LL;
            }
        }

        if (my_new_team_kills > 0) {
            sc -= i64(my_new_team_kills) * 650000LL;
        }

        int end_alive_opp = 0;
        for (int k = 0; k < g.n; ++k) {
            if (k != seat && !is_mate(gi, k) && g.p[k].alive) ++end_alive_opp;
        }
        const int opp_died = start_alive_opp - end_alive_opp;

        const bool is_duel_like = (gi.cfg.mode == M_DUEL || alive_enemies_start <= 1);
        // Note: For A_THROW candidates, kill expectation is added accurately from the 8-trajectory envelope solver!
        if (a0.act != A_THROW) {
            if (is_duel_like) {
                sc += i64(my_true_kills) * 340000LL;
                sc += i64(imax(0, opp_died - my_true_kills)) * 280000LL;
            } else {
                sc += i64(my_true_kills) * 185000LL;
                sc += i64(imax(0, opp_died - my_true_kills)) * 45000LL;
            }
        } else {
            // Still credit non-outbound / incidental enemy falls or return kills softly
            sc += i64(imax(0, opp_died - my_true_kills)) * (is_duel_like ? 200000LL : 40000LL);
        }

        const int ecx = iclamp(cell_index(me.x), 0, nx - 1);
        const int ecy = iclamp(cell_index(me.y), 0, ny - 1);
        const int ecid = ecy * nx + ecx;
        const i64 rem_life = cell_fall[size_t(ecid)] - g.t;

        if (!body_safe_at(gi, me.x, me.y, g.t)) {
            sc -= 850000LL;
        } else {
            if (rem_life < 90) {
                const i64 urg = 90 - imax(0, rem_life);
                sc -= urg * urg * 24LL;
            }
            const int sd = safe_walk_only[size_t(ecid)];
            if (sd >= INF_DIST) {
                sc -= 95000LL;
            } else if (g.t >= gi.cfg.col_start - 90) {
                sc -= i64(sd) * 95LL;
            } else {
                sc -= i64(sd) * 18LL;
            }

            int adj_pits = 0;
            const Map& lm_end = map_at_step(g.t);
            for (int d = 0; d < N_DIRS16; d += 2) {
                const i64 px = me.x + rdiv(SYM16_X[d] * 340, UNIT);
                const i64 py = me.y + rdiv(SYM16_Y[d] * 340, UNIT);
                if (cell_of_point(gi.cfg, lm_end, px, py, g.t) == C_PIT) ++adj_pits;
            }
            sc -= i64(adj_pits) * 750LL;
        }

        // Our Weapon State
        bool future_wall_drop = false;
        i64 drop_x = md.x, drop_y = md.y;
        if (md.st == D_OUT && md.left > 0) {
            const Map& lm_end = map_at_step(g.t);
            const i64 tx = md.x + rdiv(md.vx * md.left, UNIT);
            const i64 ty = md.y + rdiv(md.vy * md.left, UNIT);
            i64 hx, hy;
            if (seg_wall(lm_end, md.x, md.y, tx, ty, hx, hy)) {
                future_wall_drop = true;
                drop_x = hx;
                drop_y = hy;
            }
        }

        if (md.st == D_HAND) {
            sc += 32000LL;
        } else if ((md.st == D_BACK || md.st == D_CALL) || (md.st == D_OUT && !future_wall_drop)) {
            const i64 dd = ilen(md.x - me.x, md.y - me.y);
            sc += 21000LL - imin(6000LL, dd);
        } else if (md.st == D_RISE) {
            sc += 7500LL + (gi.cfg.recall_pre - md.left) * 1400LL;
        } else {
            out.dart_dropped = true;
            const i64 dx_g = future_wall_drop ? drop_x : md.x;
            const i64 dy_g = future_wall_drop ? drop_y : md.y;
            const i64 my_d = ilen(dx_g - me.x, dy_g - me.y);
            const bool drop_standable = body_safe_at(gi, dx_g, dy_g, g.t + 10);
            sc -= 26000LL + (my_d * 4LL);
            if (!drop_standable) sc -= 14000LL;

            for (int k = 0; k < g.n; ++k) {
                if (k == seat || is_mate(gi, k) || !g.p[k].alive) continue;
                const i64 ed = ilen(dx_g - g.p[k].x, dy_g - g.p[k].y);
                if (ed + 400 < my_d) {
                    sc -= 16000LL;
                    break;
                }
            }
        }

        int nearest_e = -1;
        i64 nearest_d = 999999;
        for (int k = 0; k < g.n; ++k) {
            if (k == seat || is_mate(gi, k) || !g.p[k].alive) continue;
            const i64 d = ilen(g.p[k].x - me.x, g.p[k].y - me.y);
            if (d < nearest_d) {
                nearest_d = d;
                nearest_e = k;
            }
            if (g.d[k].st == D_GROUND) {
                sc += is_duel_like ? 22000LL : 7500LL;
                if (md.st == D_HAND) {
                    const i64 my_to_ed = ilen(g.d[k].x - me.x, g.d[k].y - me.y);
                    const i64 e_to_ed = ilen(g.d[k].x - g.p[k].x, g.d[k].y - g.p[k].y);
                    if (my_to_ed < e_to_ed) sc += is_duel_like ? 11000LL : 2500LL;
                }
            }
            if (g.p[k].st == S_STUN) {
                sc += 9500LL;
            }
        }

        if (out.blocked_dart) {
            sc += is_duel_like ? 36000LL : 22000LL;
        }

        const i64 geo_goal = smooth_geodesic_mm(me.x, me.y, goal_x, goal_y);

        if (md.st == D_GROUND) {
            sc -= geo_goal * 6LL;
        } else if (nearest_e >= 0) {
            const Map& lm_end = map_at_step(g.t);
            const Player& E = g.p[nearest_e];
            const Dart& ED = g.d[nearest_e];
            const bool has_los = !wall_between(lm_end, me.x, me.y, E.x, E.y);
            const bool e_disarmed = enemy_disarmed_window(E, ED, me);

            if (is_duel_like) {
                if (md.st == D_HAND) {
                    if (e_disarmed || E.st == S_RECALL) {
                        if (nearest_d > 3400 || !has_los) sc -= geo_goal * 3LL;
                        else sc -= iabs(nearest_d - 2700) * 3LL;
                    } else {
                        // Cooldown-aware duel spacing: stay outside enemy's 3.65m Dash-Slash range when E has dash ready and we don't!
                        const bool enemy_dash_threat = (E.cd <= 2 && me.cd > 4);
                        const i64 ideal_d = enemy_dash_threat ? 4350 : 3800;
                        if (nearest_d > 4950 || !has_los) {
                            sc -= geo_goal * 3LL;
                        } else {
                            sc -= iabs(nearest_d - ideal_d) * 3LL;
                            const i64 danger_close = enemy_dash_threat ? 3500 : 2600;
                            if (nearest_d < danger_close) sc -= (danger_close - nearest_d) * 5LL;
                            if (has_los && nearest_d >= danger_close + 300 && nearest_d <= 4750) sc += 2500LL;
                        }
                    }
                } else {
                    // Unarmed waiting for boomerang return: kite back to safe >= 4800mm distance & follow retreat geodesic!
                    sc -= geo_goal * 2LL;
                    if (!e_disarmed && nearest_d < 4800) {
                        sc -= (4800 - nearest_d) * 5LL;
                    }
                }
            } else {
                sc -= geo_goal * 3LL;
                for (int i = 0; i < g.n; ++i) {
                    if (i == seat || is_mate(gi, i) || !g.p[i].alive) continue;
                    const i64 d1x = g.p[i].x - me.x, d1y = g.p[i].y - me.y;
                    const i64 l1 = ilen(d1x, d1y);
                    if (l1 > 7400 || l1 == 0) continue;
                    for (int j = i + 1; j < g.n; ++j) {
                        if (j == seat || is_mate(gi, j) || !g.p[j].alive) continue;
                        const i64 d2x = g.p[j].x - me.x, d2y = g.p[j].y - me.y;
                        const i64 l2 = ilen(d2x, d2y);
                        if (l2 > 7400 || l2 == 0) continue;
                        const i64 cos1000 = rdiv((d1x * d2x + d1y * d2y) * 1000, l1 * l2);
                        if (cos1000 < -180) {
                            sc -= rdiv((-cos1000 - 180) * 16000LL, 820);
                        }
                    }
                }
                if (!e_disarmed && nearest_d < 3600) {
                    sc -= (3600 - nearest_d) * 4LL;
                }
                if (me.expose == 0 && md.st == D_HAND && nearest_d > gi.cfg.see_r + 150 &&
                    cell_of_point(gi.cfg, gi.M(), me.x, me.y, g.t) == C_GRASS && rem_life > 60) {
                    sc += 6500LL;
                }
            }
        } else {
            sc -= geo_goal * 2LL;
        }

        // Active tangential orbiting & never-stand-still-in-LOS rule against armed enemies!
        if (a0.act == A_NONE && nearest_e >= 0) {
            const Player& E_start = g_now.p[nearest_e];
            const i64 d_start = ilen(E_start.x - g_now.p[seat].x, E_start.y - g_now.p[seat].y);
            const bool e_armed_los = (g_now.d[nearest_e].st == D_HAND) && (d_start <= 5600) &&
                                     !wall_between(map_at_step(g_now.t), g_now.p[seat].x, g_now.p[seat].y, E_start.x, E_start.y);
            if (e_armed_los) {
                if (a0.mx == 0 && a0.my == 0) {
                    sc -= 3400LL;  // Never freeze in place in an armed enemy's line of sight!
                } else if (d_start >= 3200 && d_start <= 4600) {
                    const i64 ex = E_start.x - g_now.p[seat].x, ey = E_start.y - g_now.p[seat].y;
                    const i64 ml = ilen(a0.mx, a0.my);
                    if (ml > 0 && d_start > 0) {
                        const i64 abs_cos = iabs(rdiv((a0.mx * ex + a0.my * ey) * 1000, ml * d_start));
                        if (abs_cos <= 550) sc += 2100LL;  // Reward lateral tangential orbiting!
                    }
                }
            }
        }

        if (a0.act == A_NONE && (a0.mx != 0 || a0.my != 0) && (g_now.p[seat].vx != 0 || g_now.p[seat].vy != 0)) {
            const i64 dot = a0.mx * g_now.p[seat].vx + a0.my * g_now.p[seat].vy;
            if (dot > 0) sc += 950LL;
        }

        out.real_score = sc;
        return out;
    }

    i64 compose_team_msg(const GameInfo& gi, const Player& me) const {
        if (gi.cfg.mode != M_TEAM) return 0;
        const int cx = iclamp(cell_index(me.x), 0, 63);
        const int cy = iclamp(cell_index(me.y), 0, 63);
        return iclamp(i64(cx * 64 + cy + 1), 0, gi.cfg.msg_max);
    }

    Action decide(const Obs& o) {
        cpu_start = thread_cpu_100ns();
        const GameInfo& gi = info();
        if (gi.step_ms > 0) {
            cpu_limit_100ns = imax(25000LL, gi.step_ms * 4700LL);
            if (o.t == 0 && gi.first_ms > 0) cpu_limit_100ns = gi.first_ms * 4000LL;
        }

        const Player& me = o.me();
        const Dart& md = o.my_dart();
        Action best_act;
        best_act.msg = compose_team_msg(gi, me);

        if (!me.alive) {
            if (o.t >= 0 && o.t < MAX_HIST) act_hist[size_t(o.t)] = best_act;
            return best_act;
        }

        update_tracking_and_reconstruct(gi, o);
        compute_navigation(gi, o);

        const bool dash_can_melee = can_effective_dash_melee(gi.cfg, me);
        const bool can_move_only = (me.st == S_THROW || me.st == S_THROWN);
        if (me.st != S_FREE && me.st != S_RECALL && !dash_can_melee && !can_move_only) {
            if (o.t >= 0 && o.t < MAX_HIST) act_hist[size_t(o.t)] = best_act;
            return best_act;
        }

        int alive_enemies = 0;
        int primary_tgt = -1;
        i64 primary_score = -999999999LL;
        i64 nearest_enemy_dist = 999999;
        i64 second_enemy_dist = 999999;

        for (int i = 1; i < o.n; ++i) {
            const int k = (o.seat + i) % o.n;
            if (is_mate(gi, k) || !g_now.p[k].alive) continue;
            ++alive_enemies;
            const i64 d = ilen(g_now.p[k].x - me.x, g_now.p[k].y - me.y);
            if (d < nearest_enemy_dist) {
                second_enemy_dist = nearest_enemy_dist;
                nearest_enemy_dist = d;
            } else if (d < second_enemy_dist) {
                second_enemy_dist = d;
            }
            i64 prio = -d;
            if (trk[k].is_ghost) prio -= 5000;
            if (g_now.d[k].st == D_GROUND) prio += 1800;
            if (g_now.p[k].st == S_RECALL || g_now.p[k].st == S_STUN || g_now.p[k].st == S_SLASHED) prio += 2200;
            if (prio > primary_score) {
                primary_score = prio;
                primary_tgt = k;
            }
        }

        const bool is_duel_like = (gi.cfg.mode == M_DUEL || alive_enemies <= 1);

        i64 goal_x = W / 2, goal_y = H / 2;
        const int my_cid = iclamp(cell_index(me.y), 0, ny - 1) * nx + iclamp(cell_index(me.x), 0, nx - 1);
        const i64 my_rem_life = cell_fall[size_t(my_cid)] - o.t;

        if (island_doomed_walk || my_rem_life < 55) {
            int best_d = INF_DIST, best_id = -1;
            for (int id = 0; id < ncells; ++id) {
                if (dist_from_me[size_t(id)] < INF_DIST && safe_walk_only[size_t(id)] == 0) {
                    if (dist_from_me[size_t(id)] < best_d) {
                        best_d = dist_from_me[size_t(id)];
                        best_id = id;
                    }
                }
            }
            if (best_id >= 0) {
                goal_x = cell_center(best_id % nx);
                goal_y = cell_center(best_id / nx);
            }
        } else if (md.st == D_GROUND && body_safe_at(gi, md.x, md.y, o.t + 12)) {
            goal_x = md.x;
            goal_y = md.y;
        } else if (!is_duel_like && gi.cfg.mode == M_FFA) {
            bool isolated_prey = false;
            if (primary_tgt >= 0 && !trk[primary_tgt].is_ghost && md.st == D_HAND) {
                const Player& T = g_now.p[primary_tgt];
                const Dart& TD = g_now.d[primary_tgt];
                if ((TD.st == D_GROUND || T.st == S_RECALL || T.st == S_STUN) && second_enemy_dist > 5800) {
                    isolated_prey = true;
                    goal_x = T.x;
                    goal_y = T.y;
                }
            }
            if (!isolated_prey) {
                select_ffa_anchor_goal(gi, o, goal_x, goal_y);
            }
        } else if (primary_tgt >= 0) {
            const Player& T = g_now.p[primary_tgt];
            const Dart& TD = g_now.d[primary_tgt];
            if (is_duel_like && md.st != D_HAND && md.st != D_GROUND && !enemy_disarmed_window(T, TD, me)) {
                // CRITICAL: While our boomerang is out/returning and enemy is ARMED, retreat/kite instead of walking into them!
                select_kite_retreat_goal(gi, o, primary_tgt, goal_x, goal_y);
            } else if (is_duel_like && md.st == D_HAND && TD.st == D_GROUND && body_safe_at(gi, TD.x, TD.y, o.t + 12)) {
                goal_x = (TD.x * 3 + T.x * 2) / 5;
                goal_y = (TD.y * 3 + T.y * 2) / 5;
            } else {
                goal_x = T.x;
                goal_y = T.y;
            }
        }

        compute_goal_geodesic(goal_x, goal_y, o.t);

        i64 nav_mx = 0, nav_my = 0;
        int nav_dash_dir = -1;
        const bool has_nav = nav_step_toward(o, goal_x, goal_y, nav_mx, nav_my, nav_dash_dir);

        i64 base_ux = UNIT, base_uy = 0;
        if (primary_tgt >= 0) {
            if (!scale_to(g_now.p[primary_tgt].x - me.x, g_now.p[primary_tgt].y - me.y, UNIT, base_ux, base_uy)) {
                scale_to(W / 2 - me.x, H / 2 - me.y, UNIT, base_ux, base_uy);
            }
        } else {
            scale_to(goal_x - me.x, goal_y - me.y, UNIT, base_ux, base_uy);
        }
        if (base_ux == 0 && base_uy == 0) {
            base_ux = Game::icos_face(me.face);
            base_uy = Game::isin_face(me.face);
        }

        const int H_ROLL = 14;

        // =====================================================================
        // STAGE 1: Movement, Dash, Dash-Melee, Melee/Parry/Kick, Recall
        // =====================================================================
        std::vector<Action> stage1;
        stage1.reserve(40);

        auto add_cand = [&](std::vector<Action>& vec, i64 mx, i64 my, i64 act, i64 ax, i64 ay) {
            Action c;
            c.mx = iclamp(mx, -1000000, 1000000);
            c.my = iclamp(my, -1000000, 1000000);
            c.act = act;
            c.ax = iclamp(ax, -1000000, 1000000);
            c.ay = iclamp(ay, -1000000, 1000000);
            c.msg = best_act.msg;
            vec.push_back(c);
        };

        if (dash_can_melee) {
            add_cand(stage1, 0, 0, A_NONE, 0, 0);
            for (int k = 0; k < o.n; ++k) {
                if (k == o.seat || is_mate(gi, k) || !g_now.p[k].alive || trk[k].is_ghost) continue;
                const i64 d = ilen(g_now.p[k].x - me.x, g_now.p[k].y - me.y);
                if (d <= 2550) {
                    const i64 tx = g_now.p[k].x + g_now.p[k].vx - me.x;
                    const i64 ty = g_now.p[k].y + g_now.p[k].vy - me.y;
                    add_cand(stage1, 0, 0, A_MELEE, tx, ty);
                    i64 lx, ly, rx, ry;
                    rot_deg01(tx, ty, 1800, lx, ly);
                    rot_deg01(tx, ty, -1800, rx, ry);
                    add_cand(stage1, 0, 0, A_MELEE, lx, ly);
                    add_cand(stage1, 0, 0, A_MELEE, rx, ry);
                }
            }
            if (md.st == D_HAND && gi.cfg.block) {
                for (int k = 0; k < o.n; ++k) {
                    if (k == o.seat || !dart_flying(g_now.d[k].st)) continue;
                    if (ilen(g_now.d[k].x - me.x, g_now.d[k].y - me.y) <= 2500) {
                        add_cand(stage1, 0, 0, A_MELEE, g_now.d[k].x - me.x, g_now.d[k].y - me.y);
                    }
                }
            }
        } else {
            add_cand(stage1, 0, 0, A_NONE, 0, 0);

            for (int d = 0; d < N_DIRS16; ++d) {
                i64 rx, ry;
                rot_dir(base_ux, base_uy, d, rx, ry);
                add_cand(stage1, rx, ry, A_NONE, 0, 0);
            }
            if (has_nav && (nav_mx != 0 || nav_my != 0)) {
                i64 ux, uy;
                if (scale_to(nav_mx, nav_my, UNIT, ux, uy)) {
                    add_cand(stage1, ux, uy, A_NONE, 0, 0);
                }
            }
            if (md.st == D_BACK || md.st == D_CALL) {
                for (int k = 0; k < o.n; ++k) {
                    if (k == o.seat || is_mate(gi, k) || !g_now.p[k].alive) continue;
                    if (ilen(g_now.p[k].x - md.x, g_now.p[k].y - md.y) <= 4500) {
                        const i64 pull_x = (md.x + (g_now.p[k].x - md.x) * 2) - me.x;
                        const i64 pull_y = (md.y + (g_now.p[k].y - md.y) * 2) - me.y;
                        i64 ux, uy;
                        if (scale_to(pull_x, pull_y, UNIT, ux, uy)) {
                            add_cand(stage1, ux, uy, A_NONE, 0, 0);
                        }
                    }
                }
            }

            if (me.st == S_FREE || me.st == S_RECALL) {
                if (me.cd == 0) {
                    const Map& lm_now = map_at_step(o.t);
                    auto try_add_dash = [&](i64 dx, i64 dy) {
                        i64 ux, uy;
                        if (!scale_to(dx, dy, UNIT, ux, uy)) return;
                        i64 lx = me.x, ly = me.y;
                        for (i64 s = 0; s < gi.cfg.dash_t; ++s) {
                            i64 vx = rdiv(ux * gi.cfg.dash_v, UNIT), vy = rdiv(uy * gi.cfg.dash_v, UNIT);
                            move_body(lm_now, gi.cfg.body_r, lx, ly, vx, vy);
                        }
                        if (!body_safe_at(gi, lx, ly, o.t + gi.cfg.dash_pre + gi.cfg.dash_t + gi.cfg.dash_post)) return;
                        add_cand(stage1, ux, uy, A_DASH, ux, uy);
                    };

                    for (int d = 0; d < N_DIRS16; d += 2) {
                        i64 rx, ry;
                        rot_dir(base_ux, base_uy, d, rx, ry);
                        try_add_dash(rx, ry);
                    }
                    // Add targeted Dash-Slash assassination spokes directly at enemies in [1750..4350] mm!
                    if (md.st == D_HAND && gi.cfg.dash_slash && primary_tgt >= 0 && !trk[primary_tgt].is_ghost) {
                        const Player& T = g_now.p[primary_tgt];
                        const i64 dt = ilen(T.x - me.x, T.y - me.y);
                        if (dt >= 1750 && dt <= 4350) {
                            const i64 ax = (T.x + trk[primary_tgt].avg_vx * 4) - me.x;
                            const i64 ay = (T.y + trk[primary_tgt].avg_vy * 4) - me.y;
                            try_add_dash(ax, ay);
                            i64 l_x, l_y, r_x, r_y;
                            rot_deg01(ax, ay, 1400, l_x, l_y);
                            rot_deg01(ax, ay, -1400, r_x, r_y);
                            try_add_dash(l_x, l_y);
                            try_add_dash(r_x, r_y);
                        }
                    }
                    if (emergency_dash_dir >= 0) try_add_dash(SYM16_X[emergency_dash_dir], SYM16_Y[emergency_dash_dir]);
                    if (nav_dash_dir >= 0) try_add_dash(SYM16_X[nav_dash_dir], SYM16_Y[nav_dash_dir]);
                    if (md.st == D_GROUND && ilen(md.x - me.x, md.y - me.y) >= 2400) {
                        try_add_dash(md.x - me.x, md.y - me.y);
                    }
                }

                for (int k = 0; k < o.n; ++k) {
                    if (k == o.seat || is_mate(gi, k) || !g_now.p[k].alive || trk[k].is_ghost) continue;
                    const i64 d_now = ilen(g_now.p[k].x - me.x, g_now.p[k].y - me.y);
                    const i64 d_raw = o.p[k].vis ? ilen(o.p[k].x - me.x, o.p[k].y - me.y) : d_now;
                    const bool e_locked = (g_now.p[k].st != S_FREE);
                    const bool is_kick = (md.st != D_HAND);
                    const i64 max_d = is_kick ? 1720 : (e_locked ? 1650 : 1320);
                    if (d_now <= max_d && (is_kick || e_locked || d_raw <= 1880)) {
                        const i64 tx = g_now.p[k].x + g_now.p[k].vx - me.x;
                        const i64 ty = g_now.p[k].y + g_now.p[k].vy - me.y;
                        add_cand(stage1, 0, 0, A_MELEE, tx, ty);
                    }
                }

                // Precision Slash-Parry (BLOCK) aimed from our exact post-deceleration position!
                if (md.st == D_HAND && gi.cfg.block) {
                    i64 stop_x = me.x, stop_y = me.y;
                    {
                        i64 dvx = -me.vx, dvy = -me.vy;
                        cap_len(dvx, dvy, gi.cfg.acc);
                        i64 vx = me.vx + dvx, vy = me.vy + dvy;
                        move_body(map_at_step(o.t), gi.cfg.body_r, stop_x, stop_y, vx, vy);
                    }
                    for (int k = 0; k < o.n; ++k) {
                        if (k == o.seat || !dart_flying(g_now.d[k].st)) continue;
                        const Dart& D = g_now.d[k];
                        if (ilen(D.x - stop_x, D.y - stop_y) > 2550) continue;
                        const i64 spd = dart_step_len(gi.cfg, D);
                        i64 dx1 = D.x, dy1 = D.y;
                        if (D.st == D_OUT) {
                            const i64 m1 = imin(spd, D.left);
                            dx1 += rdiv(D.vx * m1, UNIT);
                            dy1 += rdiv(D.vy * m1, UNIT);
                        } else if (spd > 0) {
                            const i64 gx = g_now.p[k].x - D.x, gy = g_now.p[k].y - D.y;
                            const i64 gl = ilen(gx, gy);
                            if (gl <= spd) { dx1 = g_now.p[k].x; dy1 = g_now.p[k].y; }
                            else { dx1 += rdiv(gx * spd, gl); dy1 += rdiv(gy * spd, gl); }
                        }
                        add_cand(stage1, 0, 0, A_MELEE, dx1 - stop_x, dy1 - stop_y);
                    }
                }

                if (me.st == S_FREE && md.st == D_GROUND && gi.cfg.recall) {
                    const int dcx = iclamp(cell_index(md.x), 0, nx - 1);
                    const int dcy = iclamp(cell_index(md.y), 0, ny - 1);
                    const int wd = (dcx >= 0 && dcy >= 0 && body_safe_at(gi, md.x, md.y, o.t + 10))
                                       ? walk_dist_from_me[size_t(dcy * nx + dcx)]
                                       : INF_DIST;
                    if (wd >= INF_DIST || (wd > 155 && nearest_enemy_dist > 3900)) {
                        add_cand(stage1, 0, 0, A_RECALL, 0, 0);
                    }
                }
            }
        }

        i64 best_score = std::numeric_limits<i64>::min() / 2;
        i64 best_move_mx = 0, best_move_my = 0;
        i64 best_move_score = std::numeric_limits<i64>::min() / 2;
        i64 best_walk_phantom_pen = 350000LL;

        std::vector<size_t> dash_indices;
        for (size_t i = 0; i < stage1.size(); ++i) {
            if (stage1[i].act == A_DASH) {
                dash_indices.push_back(i);
                continue;
            }
            if (i > 8 && out_of_time()) break;
            const Action& cand = stage1[i];
            RolloutOutcome r0 = evaluate_single_branch(gi, cand, 0, H_ROLL, goal_x, goal_y, alive_enemies);
            i64 sc = r0.total_score();

            if (cand.act == A_NONE && r0.survived && r0.phantom_pen < best_walk_phantom_pen) {
                best_walk_phantom_pen = r0.phantom_pen;
            }

            if (nearest_enemy_dist <= 4600 && !out_of_time() && (cand.act == A_NONE || cand.act == A_RECALL)) {
                RolloutOutcome r1 = evaluate_single_branch(gi, cand, 1, H_ROLL, goal_x, goal_y, alive_enemies);
                sc = (r0.total_score() * 65 + r1.total_score() * 35) / 100;
            }

            if (me.st == S_RECALL && cand.act == A_NONE && cand.mx == 0 && cand.my == 0) {
                sc += 3800LL;
            }

            if (cand.act == A_MELEE) {
                if (r0.team_kills > 0) {
                    sc -= 700000LL;
                } else if (!r0.melee_connected) {
                    sc -= 60000LL;
                } else if (!r0.blocked_dart && !out_of_time()) {
                    RolloutOutcome r2 = evaluate_single_branch(gi, cand, 2, H_ROLL, goal_x, goal_y, alive_enemies);
                    if (r2.team_kills > 0) sc -= 700000LL;
                    if (!r2.melee_connected) {
                        sc -= 55000LL;
                    } else {
                        sc = (r0.total_score() * 60 + r2.total_score() * 40) / 100;
                    }
                }
            }

            if (cand.act == A_NONE && sc > best_move_score) {
                best_move_score = sc;
                best_move_mx = cand.mx;
                best_move_my = cand.my;
            }
            if (sc > best_score) {
                best_score = sc;
                best_act = cand;
            }
        }

        // Evaluate A_DASH: Decouple imaginary phantom_pen so phantom rays NEVER trigger panic dashes on cooldown,
        // while keeping 100% dash freedom for real darts, collapse/bridges, ground-dart sprints, and Dash-Slash kills!
        for (size_t idx : dash_indices) {
            if (out_of_time()) break;
            const Action& cand = stage1[idx];
            RolloutOutcome r0 = evaluate_single_branch(gi, cand, 0, H_ROLL, goal_x, goal_y, alive_enemies);
            if (!r0.survived || r0.team_kills > 0) continue;

            // Cap phantom claim when walking already dodges (< 105k); allow emergency juke-dash when trapped in close rays (>= 105k)!
            i64 max_ph_claim = 8000LL;
            if (best_walk_phantom_pen >= 105000LL) {
                max_ph_claim += (best_walk_phantom_pen - 95000LL) / 2;
            }
            const i64 eff_ph0 = imax(r0.phantom_pen, best_walk_phantom_pen - max_ph_claim);
            i64 sc = r0.real_score - eff_ph0;

            if (nearest_enemy_dist <= 4800 && !out_of_time()) {
                RolloutOutcome r1 = evaluate_single_branch(gi, cand, 1, H_ROLL, goal_x, goal_y, alive_enemies);
                const i64 sc1 = r1.survived ? (r1.real_score - imax(r1.phantom_pen, best_walk_phantom_pen - max_ph_claim)) : r1.real_score;
                sc = (sc * 62 + sc1 * 38) / 100;
            }

            // CRITICAL: If this dash claims an offensive Dash-Slash kill in r0, verify Branch 2 (enemy retreats/kites away!)
            // so we don't lunge into a backpedaling kiter and freeze in DASH_POST / whiffed SLASH_POST!
            if (r0.enemy_kills > 0 && !out_of_time()) {
                RolloutOutcome r2 = evaluate_single_branch(gi, cand, 2, H_ROLL, goal_x, goal_y, alive_enemies);
                if (!r2.survived || r2.team_kills > 0) continue;
                const i64 sc2 = r2.real_score - imax(r2.phantom_pen, best_walk_phantom_pen - max_ph_claim);
                sc = (sc * 45 + sc2 * 55) / 100;
            }

            sc -= 20000LL;
            if (sc > best_score) {
                best_score = sc;
                best_act = cand;
            }
        }

        // =====================================================================
        // STAGE 2: 36-Angle x 8-Trajectory Envelope Boomerang Throws!
        // =====================================================================
        if (me.st == S_FREE && md.st == D_HAND && !out_of_time()) {
            int targets[2] = {-1, -1};
            i64 tscores[2] = {-999999999LL, -999999999LL};
            for (int i = 1; i < o.n; ++i) {
                const int k = (o.seat + i) % o.n;
                if (is_mate(gi, k) || !g_now.p[k].alive) continue;
                const i64 d = ilen(g_now.p[k].x - me.x, g_now.p[k].y - me.y);
                if (d > 7500) continue;
                if (trk[k].is_ghost && (!is_duel_like || d > 5500)) continue;
                i64 ps = -d;
                if (g_now.p[k].st != S_FREE) ps += 2000;
                if (enemy_disarmed_window(g_now.p[k], g_now.d[k], me)) ps += 1800;
                if (ps > tscores[0]) {
                    tscores[1] = tscores[0]; targets[1] = targets[0];
                    tscores[0] = ps; targets[0] = k;
                } else if (ps > tscores[1]) {
                    tscores[1] = ps; targets[1] = k;
                }
            }

            int n_tgts = (targets[0] >= 0 ? 1 : 0) + (targets[1] >= 0 ? 1 : 0);
            if (n_tgts > 0 || gi.cfg.clash) {
                std::vector<ThrowCandidate> top_throws;
                find_best_throws(gi, o, best_move_mx, best_move_my, alive_enemies, targets, n_tgts, top_throws);

                const i64 kill_reward = is_duel_like ? 340000LL : 185000LL;

                for (size_t i = 0; i < top_throws.size(); ++i) {
                    if (out_of_time()) break;
                    Action cand = top_throws[i].act;
                    cand.msg = best_act.msg;

                    RolloutOutcome r0 = evaluate_single_branch(gi, cand, 0, H_ROLL, goal_x, goal_y, alive_enemies);
                    if (!r0.survived || r0.team_kills > 0) continue;

                    if (out_of_time()) break;
                    RolloutOutcome r1 = evaluate_single_branch(gi, cand, 1, H_ROLL, goal_x, goal_y, alive_enemies);
                    if (!r1.survived || r1.team_kills > 0) continue;

                    if (top_throws[i].is_clash && !r0.clashed && !r1.clashed) continue;

                    i64 base_survival_pos_sc = (r0.total_score() * 60 + r1.total_score() * 40) / 100;
                    // Add realistic 8-trajectory kill expectation (NOT over-optimistic straight-line-only kill!)
                    const i64 expected_kill_val = rdiv(kill_reward * top_throws[i].hit_prob, 100);
                    const i64 parry_pen = i64(top_throws[i].parry_risk) * (is_duel_like ? 420LL : 250LL);
                    const i64 final_sc = base_survival_pos_sc + expected_kill_val - parry_pen - (is_duel_like ? 2500LL : 5000LL);

                    if (final_sc > best_score) {
                        best_score = final_sc;
                        best_act = cand;
                    }
                }
            }
        }

        if (o.t >= 0 && o.t < MAX_HIST) {
            act_hist[size_t(o.t)] = best_act;
        }
        return best_act;
    }
};

DART_MAIN(Bot)
