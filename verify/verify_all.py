"""Verification of the numbers and checks of the paper
"The Fisher information of the Husimi function decides how closely Gaussian coarse-graining of quantum
states can approach the maximal strain rate" (T. Namba).

    python3 verify/verify_all.py            # quick: rerun the fast scripts (about ten seconds),
                                            #        then check every item against the outputs
    python3 verify/verify_all.py --full     # rerun every script (src/run_all.sh, about 40 minutes), then check
    python3 verify/verify_all.py --numbers  # only check the stored outputs in out/ (seconds)

The quick mode writes its outputs to out/quick/ and checks the items that depend on them there; all other items
are checked on the stored outputs of a full run in out/.  Each item prints PASS or FAIL; the script prints the number
of PASS items and exits with code 0 only if every step ran and every item passed.
Upper-bound constants are checked to be displayed rounded up, ends of ranges of validity rounded down.
"""
import json, math, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC, OUT = os.path.join(ROOT, "src"), os.path.join(ROOT, "out")
MODE = "full" if "--full" in sys.argv else ("numbers" if "--numbers" in sys.argv else "quick")
QOUT = os.path.join(OUT, "quick")

# fast steps of the quick mode: (script, arguments with {Q} = out/quick, {O} = out)
QUICK_STEPS = [
    ("constants_safe.py", ["{O}/constants_rigorous.json", "{Q}/constants_safe.json"]),
    ("sharp_gauss.py", ["{Q}/sharp_gauss.json"]),
    ("sharp_schroedinger.py", ["{Q}/sharp_schroedinger_quick.json", "quick"]),
    ("thmB_examples.py", ["{Q}/thmB_examples.json"]),
    ("moyal_sign.py", ["{O}/coherent_mixtures.json", "{O}/general_scaling.json", "{Q}/moyal_sign.json"]),
    ("fig_regimes.py", ["{Q}/fig1_regimes.pdf"]),
    ("fig_sharp.py", ["{O}/sharp_schroedinger.json", "{Q}/fig2_sharp.pdf"]),
]


def run_steps():
    ok_all = True
    if MODE == "full":
        r = subprocess.run(["bash", os.path.join(SRC, "run_all.sh")], cwd=SRC)
        return r.returncode == 0
    if MODE == "numbers":
        return True
    os.makedirs(QOUT, exist_ok=True)
    # sharp_gauss reads the two-mode outputs next to its own output file
    for f in ("twomode_products.json", "twomode_small_hbar.json"):
        src = os.path.join(OUT, f); dst = os.path.join(QOUT, f)
        if not os.path.exists(dst):
            with open(src) as a, open(dst, "w") as b:
                b.write(a.read())
    for script, args in QUICK_STEPS:
        a = [x.replace("{Q}", QOUT).replace("{O}", OUT) for x in args]
        t = time.time()
        r = subprocess.run([sys.executable, "-I", os.path.join(SRC, script)] + a, cwd=SRC, capture_output=True, text=True)
        ok = r.returncode == 0
        ok_all &= ok
        print(f"== {script:24s} {'ran' if ok else 'FAILED'} ({time.time() - t:.0f} s)", flush=True)
        if not ok:
            print(r.stdout[-2000:], r.stderr[-2000:])
    return ok_all


def J(path):
    return json.load(open(path))


def q(name):
    """output written by this run in quick mode, else the stored one"""
    p = os.path.join(QOUT, name)
    return p if (MODE == "quick" and os.path.exists(p)) else os.path.join(OUT, name)


def up_ok(disp, val, nd):        # displayed upper bound: rounded up, and no larger than needed
    return disp >= val and disp - val < 10 ** (-nd) + 1e-12


def down_ok(disp, val, nd):
    return disp <= val and val - disp < 10 ** (-nd) + 1e-12


ITEMS = []


def item(where):
    def deco(f):
        ITEMS.append((where, f))
        return f
    return deco


# ---------------- constants ----------------
@item("Thm 8 (T), Thm 10 (R), Eq. (C1): C_d, K_d, C_R rounded up (5.595, 17.347, 34.716; 99.14, 219.62, 376.93; 49.57, 109.81, 188.47)")
def _():
    c = J(q("constants_safe.json"))
    want = {"1": (5.595, 99.14, 49.57), "2": (17.347, 219.62, 109.81), "3": (34.716, 376.93, 188.47)}
    ok = c["safe_rounding_ok"]
    for d, (Cd, K, CR) in want.items():
        v = c["d"][d]
        ok &= v["C_d_disp"] == Cd and v["K_d_disp"] == K and v["C_R_disp"] == CR
        ok &= up_ok(Cd, v["C_d"], 3) and up_ok(K, v["K_d"], 2) and up_ok(CR, v["C_R"], 2)
    return ok, {d: (c["d"][d]["C_d"], c["d"][d]["K_d"], c["d"][d]["C_R"]) for d in want}


@item("Thm 3 and Thm 11 example V = cos q1, d = 2: sigma_0 >= 2.276e-3 (rounded down), C_B <= 113.31 (rounded up)")
def _():
    e = J(q("constants_safe.json"))["example_cos_q1_d2"]
    ok = e["sigma0_disp"] == 0.002276 and down_ok(0.002276, e["sigma0"], 6) and e["C_B_disp"] == 113.31 and up_ok(113.31, e["C_B"], 2)
    return ok, (e["sigma0"], e["C_B"])


@item("Lemma C1(e): c_C <= 1.0001, L' = L'_vec <= 3.8573, 4.3336, 5.0003 (interval upper bounds, theta = 0.65, 0.7, 0.75)")
def _():
    ib = J(os.path.join(OUT, "constants_rigorous.json"))["interval_bounds"]
    ok = max(v["c_C_upper"] for v in ib.values()) <= 1.0001
    for t, disp in (("0.65", 3.8573), ("0.7", 4.3336), ("0.75", 5.0003)):
        ok &= up_ok(disp, ib[t]["L'_vec_upper"], 4) and ib[t]["L'_vec_upper"] == ib[t]["L'_upper"]
    return ok, {t: ib[t]["L'_vec_upper"] for t in ("0.65", "0.7", "0.75")}


@item("App. B: m_2 = 2^{3/2} Gamma(5/2) <= 3.760 (rounded up); App. C: e_3 = 2 sqrt(2/pi) <= 1.596")
def _():
    e = J(q("constants_safe.json"))["elementary"]
    ok = abs(e["e3"] - 2 * math.sqrt(2 / math.pi)) < 1e-15 and e["e3_disp"] == 1.596 and up_ok(1.596, e["e3"], 3)
    ok &= abs(e["m2"] - 2 ** 1.5 * math.gamma(2.5)) < 1e-12 and e["m2_disp"] == 3.76 and up_ok(3.760, e["m2"], 3)
    return ok, (e["e3"], e["m2"])


# ---------------- information and moments ----------------
@item("App. H: J = 1 for 8 pure states to 4e-5 (7 of them to 1e-7); mixtures 0.97129, 0.48860; Gaussian J_u = 1 at eta = 1 to 8e-14, <= 2/(1+eta) below")
def _():
    d = J(os.path.join(OUT, "info_identity.json"))
    dev = sorted(abs(v - 1) for v in d["pure_eta1"].values())
    ok = len(dev) == 8 and dev[-1] < 4e-5 and dev[-2] < 1e-7
    m = d["mixed_eta1"]
    ok &= abs(m["1/2(|2><2| + |-2><-2|)"] - 0.97129) < 5e-6 and abs(m["1/4 sum_{n<4} |n><n|"] - 0.48860) < 5e-6
    for dd, rows in d["multimode_gaussian"].items():
        if not dd.startswith("d="):
            continue
        for eta, r in rows.items():
            if eta == "1.0":
                ok &= abs(r["min_J"] - 1) < 8e-14 and abs(r["max_J"] - 1) < 8e-14
            else:
                ok &= r["min_J"] > 1 and r["max_J"] <= r["2/(1+eta)"] + 1e-12
    return ok, dev[-1]


@item("App. H: third moment 3.1086 (triangular lattice, extrapolated), Fock 1.871 -> 2 sqrt(2/pi), random 1.8-2.9, mixtures <= 2.58, Thm 7 x0.9 fails (-0.10)")
def _():
    lat = J(os.path.join(OUT, "third_moment_lattice.json"))
    s = J(os.path.join(OUT, "third_moment_search.json"))
    mx = J(os.path.join(OUT, "mixtures_check.json"))
    rnd = [x for v in s["random_phase"].values() for x in v] + [x for k, v in s["random_torus"].items() if k.startswith("N=") for x in v]
    ok = abs(lat["N=1 triangular"]["richardson"] - 3.1086) < 1e-4
    ok &= abs(s["fock"]["1"] - 1.871) < 1e-3 and abs(s["fock"]["limit 2*sqrt(2/pi)"] - 2 * math.sqrt(2 / math.pi)) < 1e-12
    ok &= 1.75 <= min(rnd) and max(rnd) <= 2.95
    ok &= abs(mx["summary"]["max M3"] - 2.58) < 0.005 and mx["summary"]["min M slack (all a)"] >= 0
    ok &= abs(mx["power_checks"]["M with 0.9 R_a (coherent state)"]["min slack"] + 0.10) < 0.001
    ok &= lat["N=1 triangular"]["richardson"] < 5.595
    return ok, (lat["N=1 triangular"]["richardson"], min(rnd), max(rnd), mx["summary"]["max M3"])


# ---------------- two-point formula and remainder ----------------
@item("Prop 9: two-point formula vs Schroedinger, 72 cases <= 1.4e-5 (eta < 1); per-k bound holds in all")
def _():
    d = J(os.path.join(OUT, "twopoint_general.json"))
    m = max(abs(r["N_V two-point"] - r["N_V Schroedinger"]) for r in d)
    ok = len(d) == 72 and m < 1.5e-5 and all(r["L1 bound (1/hbar) int|rho - rho_eta|"] <= r["|k| sqrt(J)/sigma"] for r in d)
    return ok, m


@item("Thm 12: coherent mixtures, 54 cases, two-point vs Schroedinger <= 2.6e-6; N_Q - N_cl + E_Moy <= 0.8% of the bound")
def _():
    d = J(os.path.join(OUT, "coherent_mixtures.json"))
    m = max(abs(r["N_Q_two_point"] - r["N_Q_schroedinger"]) for r in d)
    rr = max(r["ratio_rem_to_bound"] for r in d)
    return len(d) == 54 and m < 2.6e-6 and rr <= 0.008, (m, rr)


@item("Thm 10: mixtures at the cut (18 cases), every step of the proof holds, |N - Gamma_lin|/sigma <= 0.032, C_R = 49.57")
def _():
    d = J(os.path.join(OUT, "remainder_chain.json"))
    m = max(abs(r["rem_over_sigma"]) for r in d)
    steps = all(all(v[0] <= v[1] + 1e-12 for k, v in r.items() if k.startswith("step") and isinstance(v, list) and len(v) == 2) for r in d)
    return len(d) == 18 and m <= 0.032 and steps and all(r["C_R"] == 49.57 for r in d), m


@item("Thm C2 (infinite rank): truncations M = 1, 4, 16, 24 converge; table of App. H; |N - Gamma_lin|/sigma = 0.00438")
def _():
    d = J(os.path.join(OUT, "infinite_rank.json"))
    want = {1: (1.0, -0.116352, -0.00577), 4: (0.63498, -0.097033, -0.00493), 16: (0.55660, -0.089556, -0.00438), 24: (0.55654, -0.089549, -0.00438)}
    ok = True
    for r in d:
        M = len(r["weights"])
        if M in want:
            Jw, Nw, rw = want[M]
            ok &= abs(r["J"] - Jw) < 6e-6 and abs(r["N_two_point"] - Nw) < 6e-7 and abs(r["rem_over_sigma"] - rw) < 6e-6
    last = [r for r in d if len(r["weights"]) == 24][0]
    ok &= abs(last["N_two_point"] - last["N_schroedinger"]) < 2e-6
    return ok, last["rem_over_sigma"]


# ---------------- Moyal term ----------------
@item("Thm 12 / Lemma E1, sign of E_Moy: coherent residual <= 3.0% of the bound; v1 sign 13-168 x larger where E_Moy matters")
def _():
    d = J(q("moyal_sign.json"))
    ok = d["coherent_worst_ratio"]["new"] <= 0.0300
    rows = [r for r in d["coherent"] if abs(r["E_Moy"]) > 1e-5 and r["label"].startswith("two states at q=pi/2, p=0 and 0.3")]
    rat = [abs(r["residual_v1_sign"]) / abs(r["residual_new"]) for r in rows]
    ok &= 12.5 <= min(rat) and max(rat) <= 169
    return ok, (d["coherent_worst_ratio"], min(rat), max(rat))


@item("Thm 13 numerics: |R_4|/(sigma^2 sqrt J) <= 0.049 (30 cases); reversed sign grows 0.029 -> 0.186")
def _():
    d = J(q("moyal_sign.json"))
    ok = d["scaling_worst_abs"]["new"] <= 0.0494
    z = [r for r in d["scaling"] if r["state"].startswith("one-zero") and r["eta"] == 0.7]
    v = [abs(r["v1 sign residual/(s^2 sqrtJ)"]) for r in z]
    ok &= abs(v[0] - 0.029) < 0.001 and abs(v[-1] - 0.186) < 0.001
    return ok, (d["scaling_worst_abs"]["new"], v[0], v[-1])


# ---------------- the gap ----------------
@item("Thm 3 / Cor 4 numerics: 56 two-mode products satisfy the main-term bound and 1 - R >= kappa(J-1)/J; |N - Gamma_lin|/sigma <= 0.058; Cor 4 holds in 44 (equality nbar = 1)")
def _():
    a = J(os.path.join(OUT, "twomode_products.json")); b = J(os.path.join(OUT, "twomode_small_hbar.json"))
    rows = [r for run in a["runs"].values() for r in run["products"]]
    ok = len(rows) == 44 and all(r["main_one_minus_Gamma_lin_over_J"] >= r["bound_main"] for r in rows)
    ok &= all(r["one_minus_R"] >= r["bound_main"] for r in rows) and all(r["cor_holds"] for r in rows)
    ok &= all(r["theorem_2prime_holds_with_C_R"] for r in rows)
    rows2 = [r for v in b.values() for r in v["rows"] if r["valid"]]
    ok &= len(rows2) == 12 and all(r["main"] >= r["bound"] and 1 - r["R"] >= r["bound"] for r in rows2)
    rem = max([abs(r["remainder_over_sigma"]) for r in rows] + [abs(r["remainder_over_sigma"]) for r in rows2])
    ok &= rem <= 0.0581
    eq = [r for r in rows if r["mode1"] == "M1 thermal nbar=1" and r["mode2"] == "F2 thermal nbar=1"]
    ok &= all(abs(r["J"] - r["cor_bound_J"]) < 1e-3 and abs(r["Delta_S_W"] - 2 * math.log(2)) < 1e-3 for r in eq)
    ok &= any(r["power_cor_strong_broken"] for r in rows if r["mode1"].startswith("M1 thermal"))
    return ok, rem


@item("App. H: slack of the unstable mode 0.204, 0.153, 0.107, 0.079 at hbar = 0.1, 0.05, 0.025, 0.0125")
def _():
    d = J(os.path.join(OUT, "twomode_mode1_trend.json"))
    vals = [d[h]["best_slack"] for h in ("0.1", "0.05", "0.025", "0.0125")]
    return all(abs(v - w) < 6e-4 for v, w in zip(vals, (0.204, 0.153, 0.107, 0.079))), vals


@item("Prop 5 (Gaussian): difference/sigma 1.826, 1.842, 1.844, 1.844 (J = 2), 2.438, 3.031 (J = 1.5, 1.2, sigma = 1e-5); x1.1 fails at sigma <= 1e-3 for J >= 1.2 and at 1e-4 for J = 1.1; bound holds in all")
def _():
    d = J(q("sharp_gauss.json"))["d2"]
    g = {(r["sigma"], round(r["J"], 3)): r for r in d}
    ok = all(r["main_ge_bound"] for r in d)
    for (s, Jv), w in (((1e-2, 2.0), 1.826), ((1e-3, 2.0), 1.842), ((1e-4, 2.0), 1.844), ((1e-5, 2.0), 1.844), ((1e-5, 1.5), 2.438), ((1e-5, 1.2), 3.031)):
        ok &= abs(g[(s, Jv)]["diff_over_sigma"] - w) < 6e-4
    ok &= all(r["power_1.1_broken"] for r in d if r["sigma"] <= 1e-3 and r["J"] >= 1.2 - 1e-9)
    ok &= g[(1e-4, 1.1)]["power_1.1_broken"] and not g[(1e-3, 1.1)]["power_1.1_broken"]
    return ok, [g[(1e-5, 2.0)]["diff_over_sigma"], g[(1e-5, 1.5)]["diff_over_sigma"], g[(1e-5, 1.2)]["diff_over_sigma"]]


@item("Prop 5 (Schroedinger): table of App. H (sigma = 0.1, 0.05, 0.005; 1 - R, main term, difference, remainder); 1.1 x main term fails at sigma = 0.005, J = 2")
def _():
    d = J(os.path.join(OUT, "sharp_schroedinger.json"))["d2"]
    want = [(0.1, 2.0, 0.29174, 1.667), (0.1, 1.5, 0.30375, 2.204), (0.05, 2.0, 0.21256, 1.751), (0.05, 1.5, 0.19909, 2.315),
            (0.05, 1.2, 0.18623, 2.888), (0.005, 2.0, 0.13417, 1.834)]
    ok = all(r["holds"] for r in d)
    for s, Jt, omr, dif in want:
        r = [x for x in d if x["sigma"] == s and x["J_target"] == Jt][0]
        ok &= abs(r["one_minus_R"] - omr) < 6e-6 and abs(r["diff_over_sigma"] - dif) < 6e-4
    for s, Jt, rem in ((0.1, 2.0, 0.030), (0.1, 1.5, 0.024), (0.05, 2.0, 0.017), (0.05, 1.5, 0.014), (0.05, 1.2, 0.012)):
        x = [y for y in d if y["sigma"] == s and y["J_target"] == Jt][0]
        ok &= abs(abs(x["remainder_over_sigma"]) - rem) < 6e-4
        ok &= abs(x["bound"] - 0.25 * (x["J"] - 1) / x["J"]) < 1e-12
    r = [x for x in d if x["sigma"] == 0.005][0]
    ok &= r["power_1.1_broken"] and abs(1.1 * r["bound"] - 0.1375) < 6e-5
    if MODE == "quick":     # the quick rerun reproduces the first two rows
        dq = J(os.path.join(QOUT, "sharp_schroedinger_quick.json"))["d2"]
        for x in dq:
            y = [z for z in d if z["sigma"] == x["sigma"] and z["J_target"] == x["J_target"]][0]
            ok &= abs(x["one_minus_R"] - y["one_minus_R"]) < 1e-9
    return ok, r["one_minus_R"]


@item("Cor 6 (d = 3): kappa_2 = 1/4, kappa_3 = 3/8; pure-state main term 5/24 vs 1/6; difference (1.64-3.66) sigma; bound holds; expensive-first bound fails for J < 3 at sigma <= 1e-3")
def _():
    d = J(q("sharp_gauss.json"))["d3"]
    ok = all(r["main_ge_staircase"] for r in d)
    difs = [r["diff_over_sigma"] for r in d]
    ok &= abs(min(difs) - 1.64) < 0.01 and abs(max(difs) - 3.66) < 0.01
    ok &= all(r["power_wrong_order_broken"] for r in d if r["sigma"] <= 1e-3 and r["J"] < 3 - 1e-9)
    pure = [r for r in d if abs(r["J"] - 3) < 1e-9][0]
    ok &= abs(pure["staircase_bound"] - 5 / 24) < 1e-12 and abs(pure["theorem2prime_bound"] - 1 / 6) < 1e-12
    S22 = [0.5 * (1 + 0.5 * math.cos(x)) for x in [0, math.pi]]; S33 = [0.5 * (1 + 0.25 * math.cos(x)) for x in [0, math.pi]]
    ok &= abs((1 - max(S22)) - 0.25) < 1e-15 and abs((1 - max(S33)) - 0.375) < 1e-15
    m3 = [r for r in d if r["mode3"].startswith("thermal")]
    ok &= all(r["mode3_contribution_over_sigma"] < 1 for r in m3)
    d3s = J(os.path.join(OUT, "sharp_schroedinger.json"))["d3"]
    ok &= all(r["holds"] for r in d3s)
    return ok, (min(difs), max(difs))


@item("App. H: earlier two-mode examples, (main - bound)/sigma = 0.76-0.87; kappa_eff 0.602 -> 0.389")
def _():
    d = J(q("sharp_gauss.json"))["earlier_twomode_excess"]
    v = [r["diff_over_sigma"] for r in d]; k = [r["kappa_eff"] for r in d]
    return abs(min(v) - 0.76) < 0.005 and abs(max(v) - 0.87) < 0.005 and abs(max(k) - 0.602) < 6e-4 and abs(min(k) - 0.389) < 6e-4, (v, k)


@item("App. H, Thm 11 examples: R = 0.8516 vs E[tau] = 0.9354 (one mode); R = 0.7070 vs E[tau]/J = 0.8355 <= 0.875 (two modes)")
def _():
    d = J(q("thmB_examples.json"))
    o, t = d["one_mode"], d["two_modes"]
    ok = abs(o["R"] - 0.8516) < 6e-5 and abs(o["E_tau"] - 0.9354) < 6e-5 and abs(t["R"] - 0.7070) < 6e-5
    ok &= abs(t["E_tau_over_J"] - 0.8355) < 6e-5 and abs(t["sup_tau_over_J"] - 0.875) < 1e-9 and all(d["checks"].values())
    return ok, (o["R"], t["R"])


# ---------------- above the cut ----------------
@item("Prop 16: alpha* = sqrt2/3; slopes vs 1 - E (0.47: -0.0007/-0.0042, 0.475: 0.0140/0.0107, 0.5: 0.0864/0.0833, Fock 3, zeta^3 e^{0.35 zeta^2}); power checks; hbar/4 misses by 0.83-1.10")
def _():
    d = J(os.path.join(OUT, "nearcut_family.json"))
    ok = abs(d["alpha_star"] - math.sqrt(2) / 3) < 1e-15
    for a, sf, cf in (("0.47", -0.0007, -0.0042), ("0.475", 0.0140, 0.0107), ("0.5", 0.0864, 0.0833)):
        r = d["near_alpha_star"][a]; ok &= abs(r["slope_fit"] - sf) < 6e-5 and abs(r["Jprime_closed"] - cf) < 6e-5
    o = d["other_multiple_zero_states"]
    ok &= abs(o["Fock 3"]["slope_fit"] + 0.4997) < 6e-5 and abs(o["Fock 3"]["formula 1 - E"] + 0.5) < 1e-9
    z = [v for k, v in o.items() if k.startswith("zeta^3")][0]
    ok &= abs(z["slope_fit"] - 0.7171) < 6e-5 and abs(z["formula 1 - E"] - 0.7172) < 6e-5
    pc = d["power_checks"]
    ok &= pc["alpha* = 0.45 (reviewer estimate)"]["broken"] and pc["multiple zeros only => J > 1"]["broken"]
    quarter = [abs(v[1] - v[0]) for v in pc["wrong coefficient 1/4"].values()]
    ok &= abs(min(quarter) - 0.83) < 0.005 and abs(max(quarter) - 1.10) < 0.005   # hbar/4 misses the slopes by 0.83-1.10
    for alpha in (0.3, 0.5, 0.7):      # closed forms of Prop 16
        E = (9 * alpha ** 4 - 10 * alpha ** 2 + 4) / (2 + alpha ** 2)
        ok &= abs((1 - E) - (9 * alpha ** 2 - 2) * (1 - alpha ** 2) / (2 + alpha ** 2)) < 1e-14
    return ok, d["alpha_star"]


@item("Prop 14: (zeta^2-1)^2 slope -0.4495 vs -0.4545; (zeta^2-6.25)^2 E = 0.353, slope 0.6472 vs 0.6472")
def _():
    d = J(os.path.join(OUT, "nearcut_unsqueezed.json"))
    a, b = d["(zeta^2-1.0^2)^2"], d["(zeta^2-2.5^2)^2"]
    ok = abs(a["slope_fit"] + 0.4495) < 6e-5 and abs(a["1 - E"] + 0.4545) < 6e-5
    ok &= abs(b["E_hess"] - 0.353) < 6e-4 and abs(b["slope_fit"] - 0.6472) < 6e-5 and abs(b["1 - E"] - 0.6472) < 6e-5
    return ok, (a, b)


@item("Thm 17 (simple zeros): Fock 1, (1-J-A t ln(1/t))/t from -1.52 to -1.57 for t = 1e-2 .. 1e-4; 0.8A and 1.2A drift")
def _():
    d = J(os.path.join(OUT, "nearcut_simple.json"))["Fock 1"]["rows"]
    v = [r["(1-J-A t ln)/t"] for r in d if r["t"] >= 1e-4 - 1e-12]
    ok = abs(v[0] + 1.52) < 0.005 and abs(min(v) + 1.57) < 0.005 and max(v) - min(v) < 0.06
    lo = [r["with 0.8A"] for r in d if r["t"] >= 1e-4 - 1e-12]; hi = [r["with 1.2A"] for r in d if r["t"] >= 1e-4 - 1e-12]
    ok &= (lo[-1] - lo[0]) > 0.3 and (hi[0] - hi[-1]) > 0.3
    return ok, v


@item("Sec. 7: torus triangular lattice J = 0.9877, 0.5742, 0.0317, 4.08e-4 at eta = 0.999, 0.9, 0.5, 0.3; m_tri(0.3) = 4.07e-4")
def _():
    d = J(os.path.join(OUT, "lattice_floor.json"))["torus_floor"]["triangular N=1"]
    ok = abs(d["0.999"] - 0.9877) < 6e-5 and abs(d["0.9"] - 0.5742) < 6e-5 and abs(d["0.5"] - 0.0317) < 6e-5 and abs(d["0.3"] - 4.08e-4) < 6e-7
    m = lambda e: 12 * math.pi / (math.sqrt(3) * e) * math.exp(-2 * math.pi / (math.sqrt(3) * e))
    ok &= abs(m(0.3) - 4.07e-4) < 6e-7
    return ok, d


def main():
    t0 = time.time()
    print(f"mode: {MODE}")
    steps_ok = run_steps()
    npass = 0
    for where, f in ITEMS:
        try:
            ok, val = f()
        except Exception as e:      # a missing file or key is a failure
            ok, val = False, repr(e)
        npass += bool(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {where}")
        if not ok:
            print(f"      value: {val}")
    print(f"\n{npass}/{len(ITEMS)} items PASS; steps {'ran' if steps_ok else 'FAILED'}; {time.time() - t0:.0f} s")
    sys.exit(0 if (steps_ok and npass == len(ITEMS)) else 1)


if __name__ == "__main__":
    main()
