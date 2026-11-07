// Builds report/SafeSlice_Training_and_Evaluation.docx from report/numbers.json and results/figures/*.png
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType,
  HeadingLevel, WidthType, BorderStyle, ShadingType, LevelFormat, Footer, PageNumber, TableLayoutType,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "numbers.json"), "utf8"));
const FIG = (f) => path.join(ROOT, "results", "figures", f);
const FONT = "Times New Roman";
const CONTENT_W = 9026; // A4 width 11906 - 2 x 1440 margins

// ------------------------------------------------------------------ helpers
const f3 = (x) => (x === null || x === undefined || Number.isNaN(x) ? "–" : x.toFixed(3));
const pm = (m, s) => (s > 0 ? `${f3(m)} ± ${f3(s)}` : f3(m));
const pct = (x) => `${(100 * x).toFixed(1)}%`;

function runs(text, opts = {}) {
  // supports **bold** and *italic* inline
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...opts }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...opts }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...opts }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...opts }));
  return out;
}
const P = (text, o = {}) => new Paragraph({ children: runs(text), alignment: AlignmentType.JUSTIFIED, spacing: { before: 80, after: 120, line: 264 }, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT })] });
const BUL = (t) => new Paragraph({ children: runs(t), numbering: { reference: "bul", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 264 } });
const NUM = (t) => new Paragraph({ children: runs(t), numbering: { reference: "num", level: 0 }, alignment: AlignmentType.LEFT, spacing: { after: 60, line: 264 } });
const CAPTION = (t) => new Paragraph({ children: runs(t, { size: 18 }), alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 } });
const TCAP = (num, t) => [
  new Paragraph({ children: [new TextRun({ text: `TABLE ${num}`, font: FONT, size: 18 })], alignment: AlignmentType.CENTER, spacing: { before: 160, after: 0 }, keepNext: true }),
  new Paragraph({ children: [new TextRun({ text: t, font: FONT, size: 18 })], alignment: AlignmentType.CENTER, spacing: { after: 80 }, keepNext: true }),
];

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function figure(file, caption, widthPx = 600) {
  const { w, h } = pngSize(file);
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width: widthPx, height: Math.round((widthPx * h) / w) },
        altText: { title: caption, description: caption, name: path.basename(file) } })],
    }),
    CAPTION(caption),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const size = opts.size || 16;
  const mk = (txt, i, isHead, bold) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: isHead ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 40, bottom: 40, left: 70, right: 70 },
    children: [new Paragraph({
      alignment: i === 0 || opts.leftCols?.includes(i) ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(txt), font: FONT, size, bold: isHead || bold })],
    })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths, layout: TableLayoutType.FIXED,
    rows: [
      new TableRow({ tableHeader: true, children: header.map((h, i) => mk(h, i, true)) }),
      ...rows.map((r) => new TableRow({ cantSplit: true, children: r.cells.map((c, i) => mk(c, i, false, r.bold)) })),
    ],
  });
}

// ------------------------------------------------------------------ data access
const SPLITS = ["id_test", "temporal_shift", "spatial_shift", "surge"];
const SPLIT_SHORT = { id_test: "In-dist.", temporal_shift: "Holidays", spatial_shift: "Unseen sites", surge: "Surge" };
const MAIN_ORDER = ["equal split", "proportional", "priority heuristic", "ppo", "ppo_lag (avg-cost)", "safeslice_like [5]",
  "cvar_ppo (allocator only)", "Safe-Slice (rule planner)", "abl: no verifier", "abl: no shift detector", "abl: avg-cost allocator"];
const LABEL = {
  "equal split": "Equal split", "proportional": "Proportional [2]", "priority heuristic": "Priority heuristic",
  "ppo": "PPO (unconstrained)", "ppo_lag (avg-cost)": "PPO-Lagrangian, avg. cost [9]", "safeslice_like [5]": "SafeSlice-like [5]",
  "cvar_ppo (allocator only)": "CVaR-PPO (allocator only)", "Safe-Slice (rule planner)": "Safe-Slice (rule planner)",
  "abl: no verifier": "Ablation: no verifier", "abl: no shift detector": "Ablation: no shift detector",
  "abl: avg-cost allocator": "Ablation: avg-cost allocator", "Safe-Slice (LLM planner)": "Safe-Slice (LLM planner)",
  "abl: LLM planner, no verifier": "Ablation: LLM planner, no verifier", "LLM-only [1],[2] (no verifier)": "LLM-only control [1], [2]",
};
const main = (m, sp) => D.main.find((r) => r.method === m && r.split === sp);
const llm = (m, sp) => D.llm.find((r) => r.method === m && r.split === sp);
const tr = D.train;
const dv = D.detval.find((r) => r.delta === 1.0 && r.ewma === 0.1);
const surgeRow = (m) => D.surge.find((r) => r.method === m);
const ss = "Safe-Slice (rule planner)";

// ------------------------------------------------------------------ content
const C = [];
// Title block (matches the literature review)
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: "Agentic AI – Training and Evaluation", font: FONT, size: 24 })] }));
C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: "Safe-Slice: Safe, Risk-Aware Agentic AI for QoS-Constrained Bandwidth Allocation in Network Slicing under Workload Shift", font: FONT, size: 32, bold: true })] }));
for (const a of ["Mustafa Kashif (23i-2583)", "Ishmal Faheem (23i-5032)", "Yahya Abdul Hakeem Khan (23i-2627)", "Department of Artificial Intelligence & Data Science, FAST-NUCES"])
  C.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: [new TextRun({ text: a, font: FONT, size: 22 })] }));
C.push(new Paragraph({ spacing: { after: 120 }, children: [] }));

// 1
C.push(H1("1. Overview"));
C.push(P("This report covers the training and testing phase of Safe-Slice. Our literature review identified five gaps in prior work: unverified agent actions (G1), no tail-risk control (G2), workload shift that is never a controlled variable (G3), no system that combines a planning agent, a learned allocator and a verifier (G4), and unreported decision overhead (G5). We implemented every component that the review committed to, trained the learned components on real mobile-traffic traces, and evaluated the full system against seven baselines and four ablations on four test splits, three of which are deliberately shifted away from the training traffic. The trained models, all code, per-episode results and figures are submitted with this report, and Section 8 explains how to reproduce every number."));
C.push(P("The main findings are:"));
C.push(BUL(`**Safe-Slice had the lowest SLA violation rate on every test split**: ${pct(main(ss, "id_test").viol_rate)} in distribution, ${pct(main(ss, "temporal_shift").viol_rate)} on holiday traffic, ${pct(main(ss, "spatial_shift").viol_rate)} on unseen city-centre sites and ${pct(main(ss, "surge").viol_rate)} under abrupt surges, compared with ${pct(main("ppo_lag (avg-cost)", "id_test").viol_rate)}, ${pct(main("ppo_lag (avg-cost)", "temporal_shift").viol_rate)}, ${pct(main("ppo_lag (avg-cost)", "spatial_shift").viol_rate)} and ${pct(main("ppo_lag (avg-cost)", "surge").viol_rate)} for the standard average-cost PPO-Lagrangian.`));
C.push(BUL("**The CVaR constraint (G2) and the verifier (G1) each contributed** measurable, statistically significant reductions in violations (paired bootstrap confidence intervals exclude zero), at a cost of about 3–6% of reward."));
C.push(BUL("**Abrupt surges remain the hard case (G3).** Safe-Slice recovered fastest, but its tail risk during surges was higher than the allocator on its own, because the verifier protects URLLC and degrades the other slices when demand exceeds capacity."));
C.push(BUL("**The LLM was useful only as a planner (G4).** Letting the LLM write allocations directly, as in [1] and [2], produced 39–57% violations. Using it as a planner inside Safe-Slice gave 0–1.1% violations outside surges, but it did not outperform a simple rule-based planner."));
C.push(BUL(`**Decision overhead (G5).** Non-LLM decisions took at most about 1.5 ms (p95). LLM calls took ${D.llm_lat[0].toFixed(2)} s at the median and ${D.llm_lat[2].toFixed(1)} s at most, well inside the 10-minute control interval because the planner is called only on triggers.`));

// 2
C.push(H1("2. Experimental Setup"));
C.push(H2("2.1 Dataset"));
C.push(P("We used the Telecom Italia Big Data Challenge dataset for Milan [12], which records SMS, call and internet activity for each cell of a 235 m grid at 10-minute resolution. We downloaded 25 days (about 8.5 GB of raw text) and aggregated them on the fly. The 100 × 100 grid was grouped into 4 × 4 blocks, giving 625 sites of roughly 1.5 km², which is about the area of a macro cell. Each traffic type was mapped to one slice: internet activity to eMBB, calls to URLLC and SMS to mMTC. Each site's traffic was scaled so that its own training-period mean load corresponds to 45, 12 and 8 Mbps for the three slices, which reflects an operator provisioning each site from its history. The slice mix and the daily profile still differ between sites and days. An episode is one site over one day, with 138 control decisions at 10-minute intervals."));
C.push(H2("2.2 Train, Validation and Test Splits"));
C.push(P("Workload shift is a controlled variable in our design (G3), so the in-distribution and shifted test sets are reported separately (Table 1). Validation data were used only to calibrate the safety model, the shift detector threshold and the detector parameters. No design decision was made on test data, apart from the bug fixes described in Section 7."));
C.push(...TCAP("I", "Data Splits (episode = one site × one day)"));
C.push(table(["Split", "Sites", "Days", "Episodes", "Shift"], [
  { cells: ["Train", "64 mid-load sites (40th–80th load percentile)", "13 weekdays, Nov 4–20, 2013", "832", "–"] },
  { cells: ["Validation", "same 64 sites", "Nov 21–22", "128", "calibration only"] },
  { cells: ["In-distribution test", "same 64 sites", "Nov 25–29", "320", "none"] },
  { cells: ["Temporal shift", "same 64 sites", "Dec 24, 25, 26, 31, Jan 1", "320", "holiday traffic: less eMBB/URLLC, SMS bursts"] },
  { cells: ["Spatial shift", "24 unseen city-centre sites (top 5% load)", "Nov 25–29", "120", "different slice mix and daily shape"] },
  { cells: ["Surge", "in-distribution test episodes", "Nov 25–29", "320", "one slice ×1.5–3 for 3–6 h at a random time"] },
], [1500, 2300, 1900, 900, 2426], { leftCols: [1, 2, 4] }));

C.push(H2("2.3 Simulator"));
C.push(P("The three slices share a bandwidth budget of B = 140 Mbps. At each step the controller chooses the allocation **before** that step's demand is revealed, so it must forecast. A 5% multiplicative log-normal noise term is added to the real trace. The SLAs are as follows. eMBB must receive at least 95% of its demand. URLLC latency follows an M/M/1 model, L = c/(x − d), and must stay at or below 5 ms, which requires an allocation of at least d + 1.8 Mbps. mMTC is delay tolerant and its backlog must stay at or below 24 Mb. The per-step cost is a weighted sum of the normalised SLA shortfalls (weights 0.35, 0.45 and 0.20), so it lies in [0, 1]. The reward is (served slice traffic + 0.5 × bandwidth left to best effort)/B. Reserving too little therefore breaks SLAs, and reserving too much wastes capacity that best-effort users could have used. This newsvendor-style trade-off is exactly where average-cost and tail-risk constraints behave differently. B was chosen from training statistics before any method was evaluated: at B = 140 the calibrated SLA floors exceed capacity on only about 2% of normal steps."));
C.push(H2("2.4 Metrics and Protocol"));
C.push(P("For each episode we report the **SLA violation rate** (the fraction of steps on which any slice misses its SLA), the **CVaR₀.₉₅ of the per-step SLA shortfall** (the mean of the worst 5% of steps), the worst-step shortfall, utilisation, reward, the verifier repair rate and the **per-decision latency** (p50, p95 and maximum). For surges we also report the violation rate of the surged slice inside the surge window, the **recovery time** (minutes until three consecutive violation-free steps), the detection rate and the detection delay. Every learned method was trained with 5 seeds. Results are averaged over episodes within each seed and then reported as mean ± standard deviation over seeds. Comparisons between methods use per-episode differences paired on the same episode and seed, with 95% bootstrap confidence intervals (2,000 resamples). Learned policies act deterministically (mean action) at test time."));

// 3
C.push(H1("3. Implemented Methods"));
C.push(H2("3.1 CVaR-Constrained Allocator (G2)"));
C.push(P("The allocator is a PPO actor-critic [14] with two hidden layers of 64 tanh units and separate value heads for reward and cost. Its action is four Gaussian logits, which a softmax turns into shares of B for eMBB, URLLC, mMTC and best effort. The observation contains the last six demands of each slice, the mMTC backlog, the previous allocation and the time of day. The constraint is CVaR₀.₉₅(c) ≤ κ, estimated on each batch with the Rockafellar–Uryasev form [13], CVaR = ν + E[(c − ν)⁺]/(1 − α), where ν is the batch value-at-risk. The policy is trained on the transformed cost (c − ν)⁺/(1 − α). The Lagrange multiplier is updated by dual ascent with a damping term, following the modified differential method of multipliers used by CRAPO [8], to stop it oscillating. We trained two allocators: a nominal policy (κ = 0.06) and a conservative policy (κ = 0.035) that the planner can switch to. Table II lists the hyperparameters."));
C.push(...TCAP("II", "Training Hyperparameters (shared by all learned allocators)"));
const hp = D.hp;
C.push(table(["Parameter", "Value", "Parameter", "Value"], [
  { cells: ["Updates × parallel episodes", `600 × ${hp.n_envs}`, "Environment steps per run", "2.61 M"] },
  { cells: ["Learning rate (Adam)", `${hp.lr}`, "Discount γ / GAE λ", `${hp.gamma} / ${hp.lam}`] },
  { cells: ["PPO clip / epochs / minibatch", `${hp.clip} / ${hp.epochs} / ${hp.minibatch}`, "Network", `2 × ${hp.hidden} tanh`] },
  { cells: ["CVaR level α", `${hp.alpha}`, "Multiplier step / damping", `${hp.lag_lr} / ${hp.lag_damp}`] },
  { cells: ["κ nominal / conservative", `${D.algos.ppo_cvar.limit} / ${D.algos.ppo_cvar_cons.limit}`, "PPO-Lagrangian limit E[c] ≤", `${D.algos.ppo_lag.limit}`] },
], [2600, 1913, 2600, 1913]));

C.push(H2("3.2 Verify-and-Repair Layer (G1)"));
C.push(P("The verifier works as a shield [10] around every proposed allocation. Its safety model is an hour-of-day conformal upper forecast of next-step demand: last demand × exp(q_k[h]), where q_k[h] is the 97% quantile of one-step log growth for slice k at hour h on training traffic (with an additive offset of 25% of the slice mean, so that near-zero night-time calls and SMS do not produce huge relative growth). From this forecast it derives an SLA floor for each slice and projects the proposal onto {x ≥ floor, Σx ≤ B} with the minimum Euclidean change, using bisection on the KKT multiplier. Proposals that are already safe pass through unchanged. If the floors cannot all fit within B, the verifier degrades gracefully: URLLC keeps its full floor and the eMBB and mMTC floors are scaled down proportionally. **Capacity is always guaranteed. The SLA floors are guaranteed whenever demand stays below the safety model's forecast**, which is the usual caveat that a shield is only as good as its safety model [10]."));
C.push(H2("3.3 Shift Detector (G3)"));
C.push(P(`The detector runs a two-sided Page-Hinkley test per slice on standardised one-step innovations: the deviation of log demand from the site's own exponentially weighted level, normalised by the training mean and standard deviation of that innovation at the same hour. A forecast-exceedance monitor runs alongside it and flags a slice whose demand exceeds the safety model's forecast in more than 25% of the last 12 steps. The alarm threshold was calibrated on validation days for a 10% target false-alarm rate. The two remaining parameters (δ = 1.0 and an EWMA weight of 0.1) were selected from a 9-point sweep on validation days with surges drawn from a different random seed than the test surges. On validation the selected setting detected ${pct(dv.surges_detected)} of surges with a median delay of ${dv.median_delay_min.toFixed(0)} min (results/detector_validation.csv).`));
C.push(H2("3.4 Agent Loop and LLM Planner (G4)"));
C.push(P("The agent is a LangGraph workflow with four nodes, detect → plan → allocate → verify. The planner is not called at every step. It runs at the start of the day, when the detector's state changes, after three or more SLA violations within an hour, and as a periodic review every three hours. It does not write allocations itself. It chooses which allocator to use (nominal or conservative) and a safety margin in [1, 3] for each slice, which the verifier applies to its forecast. Two planners were evaluated. The **rule planner** switches to the conservative allocator and a margin of 1.6 on any flagged slice. The **LLM planner** is openai/gpt-oss-20b served by Groq, which receives a compact text summary of the demand history, the detector statistics and recent violations, and returns JSON. Calls use temperature 0 and are cached so that runs can be resumed. If the LLM's output is invalid twice in a row, the agent keeps its previous plan."));
C.push(H2("3.5 Baselines and Ablations"));
C.push(...TCAP("III", "Methods Compared"));
C.push(table(["Method", "Description"], [
  { cells: ["Equal split / Proportional [2]", "Static B/3 per slice; share of B proportional to last demand (the LLM-xApp baselines)"] },
  { cells: ["Priority heuristic", "Safe by construction and non-learning (HORIZON-style [11]): reserve the calibrated upper forecast in priority order URLLC > eMBB > mMTC"] },
  { cells: ["PPO", "Unconstrained PPO that maximises reward only"] },
  { cells: ["PPO-Lagrangian [9]", "Average-cost CMDP constraint E[c] ≤ 0.005, the standard formulation in safe RL"] },
  { cells: ["SafeSlice-like [5]", "PPO with a sigmoid risk-sensitive reward plus a learned cost model that moves unsafe actions to the nearest action predicted safe (our re-implementation in this simulator)"] },
  { cells: ["CVaR-PPO (allocator only)", "Our allocator without verifier, detector or planner"] },
  { cells: ["Safe-Slice (rule / LLM planner)", "Full system: detector + planner + CVaR allocator + verifier"] },
  { cells: ["LLM-only control [1], [2]", "The LLM writes the allocation itself every hour with an in-prompt self-check and no verifier (WirelessAgent / LLM-xApp style)"] },
  { cells: ["Ablations", "No verifier; no shift detector; average-cost allocator instead of CVaR; LLM planner without verifier"] },
], [2600, 6426], { leftCols: [1] }));

// 4
C.push(H1("4. Training"));
C.push(P(`Each of the five learned allocators was trained with 5 seeds for 600 updates (2.61 million environment steps), giving 25 runs in total. With 10 runs in parallel on a 12-core CPU, each run took about ${Math.round(tr.ppo_cvar.time_s[0] / 60)}–${Math.round(tr.ppo.time_s[0] / 60)} minutes. Figure 1 shows the training curves and Table IV the final training statistics. Every constrained policy met its limit on training traffic: PPO-Lagrangian reached a mean cost of ${tr.ppo_lag.cost[0].toFixed(4)} against a limit of 0.005, nominal CVaR-PPO reached a CVaR of ${tr.ppo_cvar.cvar95[0].toFixed(3)} against 0.06, and conservative CVaR-PPO reached ${tr.ppo_cvar_cons.cvar95[0].toFixed(3)} against 0.035. Unconstrained PPO earned the highest reward but violated SLAs on ${pct(tr.ppo.viol_rate[0])} of training steps. It learned to under-reserve, because under the reward alone each spare megabit is worth more to best effort than as slice headroom.`));
C.push(...figure(FIG("training_curves.png"), "Fig. 1. Training curves (mean ± std over 5 seeds, stochastic policy, 10-update moving average)."));
C.push(...TCAP("IV", "Final Training Statistics (last 20 updates, mean ± std over 5 seeds)"));
const TRN = [["ppo", "PPO"], ["ppo_lag", "PPO-Lagrangian (avg.)"], ["ppo_cvar", "CVaR-PPO nominal"], ["ppo_cvar_cons", "CVaR-PPO conservative"], ["safeslice_ppo", "PPO + sigmoid shaping [5]"]];
C.push(table(["Allocator", "Reward", "Mean cost", "CVaR95", "Violation rate", "Final multiplier"],
  TRN.map(([k, l]) => ({ cells: [l, pm(...tr[k].reward), tr[k].cost[0].toFixed(4), pm(...tr[k].cvar95), pm(...tr[k].viol_rate), k.startsWith("ppo_") ? tr[k].lagrange[0].toFixed(2) : "–"] })),
  [2426, 1400, 1100, 1400, 1500, 1200]));

// 5
C.push(H1("5. Results"));
C.push(H2("5.1 Overall Results"));
C.push(P("Table V gives the violation rate of every method on every split, and Table VI gives tail risk and reward. Figure 2 plots the violation rates."));
C.push(...TCAP("V", "SLA Violation Rate (lower is better; mean ± std over 5 seeds; static methods have no seed)"));
C.push(table(["Method", ...SPLITS.map((s) => SPLIT_SHORT[s])],
  MAIN_ORDER.map((m) => ({ bold: m === ss, cells: [LABEL[m], ...SPLITS.map((s) => pm(main(m, s).viol_rate, main(m, s).viol_rate_std))] })),
  [2826, 1550, 1550, 1550, 1550]));
const SPLIT_TINY = { id_test: "In-dist.", temporal_shift: "Holiday", spatial_shift: "Unseen", surge: "Surge" };
C.push(...TCAP("VI", "CVaR₀.₉₅ of Per-Step SLA Shortfall (lower is better) and Reward (higher is better), mean over seeds"));
C.push(table(["Method", ...SPLITS.flatMap((s) => [`${SPLIT_TINY[s]} CVaR`, `${SPLIT_TINY[s]} reward`])],
  MAIN_ORDER.map((m) => ({ bold: m === ss, cells: [LABEL[m], ...SPLITS.flatMap((s) => [f3(main(m, s).cvar95_cost), f3(main(m, s).reward)])] })),
  [2226, 850, 750, 850, 750, 850, 750, 850, 900], { size: 15 }));
C.push(...figure(FIG("main_viol_rate.png"), "Fig. 2. SLA violation rate per method and split (bars: mean over seeds; whiskers: std). Safe-Slice is highlighted."));

C.push(H2("5.2 Tail-Risk Control: CVaR versus Average Cost (G2)"));
const r = (m, s, k) => main(m, s)[k];
const red = (a, b) => `${Math.round(100 * (1 - a / b))}%`;
C.push(P(`Compared with PPO-Lagrangian, the CVaR-constrained allocator reduced the violation rate by ${red(r("cvar_ppo (allocator only)", "surge", "viol_rate"), r("ppo_lag (avg-cost)", "surge", "viol_rate"))}–${red(r("cvar_ppo (allocator only)", "spatial_shift", "viol_rate"), r("ppo_lag (avg-cost)", "spatial_shift", "viol_rate"))} and CVaR₀.₉₅ by ${red(r("cvar_ppo (allocator only)", "surge", "cvar95_cost"), r("ppo_lag (avg-cost)", "surge", "cvar95_cost"))}–${red(r("cvar_ppo (allocator only)", "spatial_shift", "cvar95_cost"), r("ppo_lag (avg-cost)", "spatial_shift", "cvar95_cost"))} across the four splits, at 3.5–5% lower reward. In the full system, replacing the CVaR allocator with the average-cost allocator (ablation) raised violations from ${pct(r(ss, "id_test", "viol_rate"))} to ${pct(r("abl: avg-cost allocator", "id_test", "viol_rate"))} in distribution and from ${pct(r(ss, "temporal_shift", "viol_rate"))} to ${pct(r("abl: avg-cost allocator", "temporal_shift", "viol_rate"))} on holidays. The average-cost allocator also needed the verifier much more often (repair rate ${f3(r("abl: avg-cost allocator", "id_test", "repair_rate"))} vs ${f3(r(ss, "id_test", "repair_rate"))}), which shows that the CVaR allocator's own proposals were closer to safe. The SafeSlice-like baseline [5] was no better than PPO-Lagrangian, and was worse under surges, where its learned cost model is applied outside the conditions it was trained on.`));

C.push(H2("5.3 Effect of the Verifier (G1)"));
C.push(P("Table VII compares Safe-Slice with three strong baselines using episode-level differences paired on the same episode and seed. Against its own allocator used alone, Safe-Slice reduced violations on every split, and every confidence interval excludes zero. The verifier repaired 29–50% of steps, mostly with small top-ups, and this cost 1–3% of reward. The no-verifier ablation in Table V confirms that the verifier is the component responsible for the gain over the allocator alone."));
C.push(...TCAP("VII", "Paired Differences: Safe-Slice (rule planner) minus Baseline, with 95% Bootstrap CI"));
const ci = (v) => `${v[0] >= 0 ? "+" : ""}${v[0].toFixed(3)} [${v[1].toFixed(3)}, ${v[2].toFixed(3)}]`;
C.push(table(["Baseline", "Split", "Δ violation rate", "Δ CVaR95", "Δ reward"],
  D.paired.filter((p) => p.baseline !== "safeslice_like [5]").map((p) => ({ cells: [LABEL[p.baseline], SPLIT_SHORT[p.split], ci(p.viol_rate), ci(p.cvar95_cost), ci(p.reward)] })),
  [2426, 1100, 1850, 1850, 1800], { size: 15 }));
C.push(P("The verifier's fallback for steps where the floors cannot all fit within capacity mattered a great deal. Our first version used strict priority: it gave URLLC, then eMBB, then mMTC their full floors and discarded the allocator's proposal. In peak hours this left mMTC with no bandwidth, its backlog cascaded, and adding the verifier actually raised the violation rate (for example from 2.8% to 3.5% in distribution for seed 0). Replacing the fallback with proportional degradation fixed this. We report it because it shows that a shield can make a good policy worse when its fallback is badly designed."));

C.push(H2("5.4 Workload Shift and Surges (G3)"));
C.push(P(`Holiday traffic and unseen city-centre sites were milder shifts than expected. Load was lower on holidays, and per-site provisioning absorbed the different traffic mix of the busy sites, so most methods did as well or better there than in distribution. The abrupt surge was the real stress test (Table VIII). Safe-Slice had the lowest surged-slice violation rate (${pct(surgeRow(ss).surge_viol[0])}) and the fastest recovery (${surgeRow(ss).recovery[0].toFixed(0)} min, against ${surgeRow("cvar_ppo (allocator only)").recovery[0].toFixed(0)} min for the allocator alone and ${surgeRow("ppo_lag (avg-cost)").recovery[0].toFixed(0)} min for PPO-Lagrangian). However, its CVaR inside the surge window (${f3(surgeRow(ss).surge_cvar[0])}) was **higher** than that of the allocator alone (${f3(surgeRow("cvar_ppo (allocator only)").surge_cvar[0])}). When total demand exceeds capacity, the verifier keeps URLLC whole and degrades eMBB and mMTC, which concentrates the shortfall into fewer but larger steps. Figure 3 shows one URLLC surge: the verifier tracks the surged demand closely, while the allocator on its own lags behind it at the onset.`));
C.push(...figure(FIG("surge_example.png"), "Fig. 3. One test episode with a ×3 URLLC surge (shaded): demand, allocations and violation steps for three controllers.", 470));
C.push(...TCAP("VIII", "Behaviour inside the Surge Window (mean ± std over seeds)"));
C.push(table(["Method", "Surged-slice violation rate", "Recovery time (min)", "CVaR95 in window", "Surges detected", "Detection delay (min)"],
  MAIN_ORDER.map((m) => { const s = surgeRow(m); return { bold: m === ss, cells: [LABEL[m], pm(...s.surge_viol), `${s.recovery[0].toFixed(1)}${s.recovery[1] > 0 ? " ± " + s.recovery[1].toFixed(1) : ""}`, pm(...s.surge_cvar), s.detected === null ? "–" : pct(s.detected), s.delay === null ? "–" : s.delay.toFixed(0)] }; }),
  [2426, 1500, 1350, 1350, 1100, 1300], { size: 15 }));
C.push(P(`The shift detector caught ${pct(surgeRow(ss).detected)} of test surges with a mean delay of ${surgeRow(ss).delay.toFixed(0)} min, and raised alarms on ${pct(D.fa)} of normal in-distribution days. Real traffic is noisy and routinely drifts from its own level for hours, so a low false-alarm budget limits how sensitive the detector can be. The first version of the detector, which standardised by variability across sites instead of within a day, detected 56% of surges with a 150-minute delay. With the rule planner, reacting to an alarm (switching to the conservative allocator and raising margins) did **not** beat the no-detector ablation: violations were similar in every split and tail risk was worse under surges. The detector is useful as a signal, but this reaction policy is not, which is what motivated evaluating an LLM planner in Section 5.5. Figure 4 summarises the efficiency–risk trade-off.`));
C.push(...figure(FIG("tradeoff.png"), "Fig. 4. Reward vs CVaR₀.₉₅ of SLA shortfall (mean ± std over seeds). Safe-Slice gives up some reward for the lowest tail risk outside surges."));

C.push(H2("5.5 The LLM in the Loop (G4)"));
C.push(P(`The LLM-based methods were run with real API calls on a fixed random subset of 2 episodes per split, and every method in Table IX was evaluated on exactly those episodes. The run used ${D.llm_calls} API calls and ${D.llm_tokens.toLocaleString("en-US")} tokens, which reaches the free-tier daily cap of 200,000 tokens per model. We first used the larger openai/gpt-oss-120b model, but it reached that cap after the in-distribution split; its partial results (kept in the submission) are consistent with those below.`));
C.push(...TCAP("IX", "LLM-in-the-Loop Subset: SLA Violation Rate (same 2 episodes per split for every method; seed-0 allocators)"));
const LLM_ORDER = ["LLM-only [1],[2] (no verifier)", "abl: LLM planner, no verifier", "Safe-Slice (LLM planner)", "Safe-Slice (rule planner)", "cvar_ppo (allocator only)", "priority heuristic", "equal split"];
C.push(table(["Method", ...SPLITS.map((s) => SPLIT_SHORT[s]), "LLM calls / episode"],
  LLM_ORDER.map((m) => ({ bold: m === "Safe-Slice (LLM planner)", cells: [LABEL[m], ...SPLITS.map((s) => f3(llm(m, s).viol_rate)), (SPLITS.reduce((a, s) => a + llm(m, s).llm_calls, 0) / 4).toFixed(1)] })),
  [2826, 1150, 1150, 1150, 1150, 1600]));
C.push(...figure(FIG("llm_comparison.png"), "Fig. 5. SLA violation rate on the LLM evaluation subset (real gpt-oss-20b calls)."));
C.push(P(`Three observations follow. First, **direct LLM control is unsafe**. The LLM-only controller never asked for more than the available capacity, so its in-prompt self-check worked for capacity, but it under-reserved consistently and violated SLAs on ${pct(llm("LLM-only [1],[2] (no verifier)", "spatial_shift").viol_rate)}–${pct(llm("LLM-only [1],[2] (no verifier)", "id_test").viol_rate)} of steps, which is worse than a static equal split on three of the four splits. This supports the premise of gap G1 that LLM output needs an independent check before it reaches the network. Second, **as a planner the LLM was competent but did not improve on the rule planner**: 0–1.1% violations outside surges against 0–0.7% for the rule planner, and 10.5% against 8.3% on the two surge episodes. Its plans were sensible. For example, it kept nominal settings on normal traffic and raised the margin on whichever slice the detector flagged, ending one plan with "URLLC shift detected, increase margin to avoid SLA violations". In this task, however, the right reaction to a flag is close to "do nothing" (Section 5.4), so the LLM's extra flexibility had little to work with. Third, removing the verifier under the LLM planner raised violations in distribution (1.1% to 2.9%) and on holidays (0.7% to 1.4%), which agrees with Section 5.3. Malformed LLM output occurred ${D.llm_bad} time in ${D.llm_calls} calls, and the agent kept its previous plan. With only two episodes per split, these LLM results are indicative rather than statistically strong.`));

C.push(H2("5.6 Decision Overhead (G5)"));
C.push(P(`Decision latency was measured on every step of every method. The allocator plus verifier took well under 2 ms per decision (p95 at most 1.5 ms on the LLM subset, where batches are small), and the SafeSlice-like cost-model projection took about 9–14 ms. An LLM call took ${D.llm_lat[0].toFixed(2)} s at the median, ${D.llm_lat[1].toFixed(2)} s at p95 and ${D.llm_lat[2].toFixed(1)} s at most (${D.llm_lat[3]} planning decisions). That is three orders of magnitude slower than the learned allocator, but only about 0.1% of the 10-minute control interval, because the planner is triggered about 9–11 times per day rather than at every step. The LLM-only controller's worst decision took 39 s, after a JSON-validation failure and a retry. Such delays are acceptable in a 10-minute loop, but they would not fit the sub-second loops of near-real-time O-RAN control, which is another argument for keeping the LLM out of the per-step path.`));

// 6
C.push(H1("6. Discussion"));
C.push(P("The experiments support the central claim of the review: combining a learned risk-aware allocator with an independent verifier gives fewer and smaller SLA violations than either component alone, and fewer than the average-cost and learned-shield baselines, both in distribution and under shift. The price is a small loss of efficiency (3–6% of reward), because a safer controller reserves more headroom. The results also qualify the claim in two ways. First, under abrupt overload no allocation can satisfy every SLA, and the verifier's priority rule moves the shortfall onto lower-priority slices instead of removing it. Bounding the worst case under overload would need admission control or demand shaping, not just better allocation. Second, the agentic layer added little here. A detector-triggered LLM planner matched a three-line rule but did not beat it, mainly because the low-level loop of allocator and verifier already adapts every 10 minutes. LLM-only control, the design used by [1] and [2], was clearly unsafe. On this evidence the LLM is best placed as an infrequent, verified supervisor rather than a controller, and its value would come from tasks a rule cannot easily handle, such as interpreting operator intents, as in [3], which our setup did not test."));

// 7
C.push(H1("7. Limitations and Threats to Validity"));
C.push(BUL("Only the traffic is real. The network itself is simulated with queueing-model SLAs and does not model radio channels or PRB scheduling."));
C.push(BUL("The verifier's SLA guarantee is relative to its safety model, a 97% calibrated forecast. Capacity is always respected, but SLA floors can be breached when demand jumps above the forecast."));
C.push(BUL("The LLM results cover 8 episodes and one model (gpt-oss-20b), because of the free-tier quota. The rule-planner results cover all 1,080 test episodes × 5 seeds."));
C.push(BUL("SafeSlice-like [5] is our re-implementation of the idea in our simulator, not the authors' code or their O-RAN testbed."));
C.push(BUL("Development decisions made after seeing results: two bugs were fixed during evaluation (policies were loaded with B = 100 instead of 140, and the verifier's infeasible-case fallback discarded the proposal), the SafeSlice-like cost models were refitted after the loader fix, and the shift detector was redesigned after its first test run. The redesign's parameters were chosen on validation data only. B, the site size, the forecaster and the mMTC backlog limit were set from training statistics before any method was evaluated."));
C.push(BUL("The surge and spatial shifts are only two kinds of shift. Holiday traffic turned out to be a mild shift for this task."));

// 8
C.push(H1("8. Reproducibility"));
C.push(P("The submitted code reproduces every number in this report with the commands below (Python 3.12, PyTorch CPU, LangGraph, Groq SDK; see requirements.txt). The .env file must contain GROQ_API_KEY and DATAVERSE_EMAIL, because the dataset's guestbook requires an email."));
for (const c of [
  "python data/download_milan.py — download and aggregate the 25 days (~35 min)",
  "python data/build_dataset.py — build the episode splits",
  "python -m pytest -q tests — unit tests for the verifier, environment and detector",
  "python train.py --updates 600 — train 5 allocators × 5 seeds (~45 min on 12 cores)",
  "python validate_detector.py — detector parameter sweep on validation data",
  "python evaluate.py — every non-LLM method, seed and split",
  "python evaluate_llm.py — LLM methods with real API calls (responses cached in results/llm_cache.jsonl)",
  "python make_report.py — tables (results/summary.md) and figures (results/figures/)",
]) C.push(NUM(c));
C.push(P("Outputs: trained models and training logs in runs/<algo>/seed<k>/; per-episode metrics in results/episodes.csv and results/llm_episodes.csv; every LLM plan in results/llm_episodes_decisions.jsonl; the partial gpt-oss-120b run in results/llm_gpt-oss-120b_partial/.", { alignment: AlignmentType.LEFT }));

// References
C.push(H1("References"));
const REFS = [
  "J. Tong et al., “WirelessAgent: Large language model agents for intelligent wireless networks,” China Commun., vol. 23, no. 3, pp. 265–285, Mar. 2026, doi: 10.23919/JCC.fa.2025-0163.202603.",
  "X. Wu, J. Farooq, Y. Wang, and J. Chen, “LLM-xApp: A large language model empowered radio resource management xApp for 5G O-RAN,” in Proc. NDSS Workshop Security Privacy Next-Gener. Netw. (FutureG), San Diego, CA, USA, Feb. 2025, doi: 10.14722/futureg.2025.23057.",
  "X. Wang et al., “LLM-empowered agentic AI for QoE-aware network slicing management in industrial IoT,” IEEE Netw., vol. 40, no. 3, pp. 202–210, May 2026, doi: 10.1109/MNET.2026.3663005.",
  "S. Sudhakara and P. Rajak, “Constrained network slice assignment via large language models,” presented at the NeurIPS Workshop AI ML Next-Gener. Wireless Commun. Netw. (AI4NextG), San Diego, CA, USA, Dec. 2025. [Online]. Available: https://arxiv.org/abs/2512.00040",
  "A. M. Nagib, H. Abou-Zeid, and H. S. Hassanein, “SafeSlice: Enabling SLA-compliant O-RAN slicing via safe deep reinforcement learning,” in Proc. IEEE Int. Conf. Mach. Learn. Commun. Netw. (ICMLCN), Barcelona, Spain, May 2025, pp. 1–7, doi: 10.1109/ICMLCN64995.2025.11140546.",
  "M. Zhao, Y. Zhang, Q. Liu, A. Kak, and N. Choi, “AdaSlicing: Adaptive online network slicing under continual network dynamics in open radio access networks,” in Proc. IEEE Conf. Comput. Commun. (INFOCOM), London, U.K., May 2025, pp. 1–10, doi: 10.1109/INFOCOM55648.2025.11044475.",
  "A. M. Nagib, H. Abou-Zeid, and H. S. Hassanein, “Safe and accelerated deep reinforcement learning-based O-RAN slicing: A hybrid transfer learning approach,” IEEE J. Sel. Areas Commun., vol. 42, no. 2, pp. 310–325, Feb. 2024, doi: 10.1109/JSAC.2023.3336191.",
  "Q. Yang, H. Gu, D. Yu, and B. Li, “Adaptive risk-aware reinforcement learning for safe navigation of unmanned systems,” Pattern Recognit., vol. 173, May 2026, Art. no. 112900, doi: 10.1016/j.patcog.2025.112900.",
  "S. Gu et al., “A review of safe reinforcement learning: Methods, theories, and applications,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 46, no. 12, pp. 11216–11235, Dec. 2024, doi: 10.1109/TPAMI.2024.3457538.",
  "B. Könighofer, R. Bloem, N. Jansen, S. Junges, and S. Pranger, “Shields for safe reinforcement learning,” Commun. ACM, vol. 68, no. 11, pp. 80–90, Nov. 2025, doi: 10.1145/3715958.",
  "M. Mosahebfard, J. S. Vardakas, and C. Verikoukis, “HORIZON: Holistic online heuristic for power and QoS-aware service provisioning in sliced 6G networks,” IEEE Open J. Commun. Soc., vol. 7, pp. 498–520, 2026, doi: 10.1109/OJCOMS.2026.3651975.",
  "G. Barlacchi et al., “A multi-source dataset of urban life in the city of Milan and the Province of Trentino,” Sci. Data, vol. 2, Art. no. 150055, 2015, doi: 10.1038/sdata.2015.55.",
  "R. T. Rockafellar and S. Uryasev, “Optimization of conditional value-at-risk,” J. Risk, vol. 2, no. 3, pp. 21–41, 2000.",
  "J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, “Proximal policy optimization algorithms,” arXiv:1707.06347, 2017.",
];
REFS.forEach((t, i) => C.push(new Paragraph({
  children: [new TextRun({ text: `[${i + 1}]\t`, font: FONT, size: 18 }), new TextRun({ text: t, font: FONT, size: 18 })],
  tabStops: [{ type: "left", position: 500 }], indent: { left: 500, hanging: 500 }, spacing: { after: 60 },
})));

// ------------------------------------------------------------------ document
const doc = new Document({
  creator: "Yahya Abdul Hakeem Khan", title: "Safe-Slice: Training and Evaluation",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22, bold: true }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 280 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 320 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] }) },
    children: C,
  }],
});
Packer.toBuffer(doc).then((buf) => {
  const out = path.join(__dirname, "SafeSlice_Training_and_Evaluation.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out);
});
