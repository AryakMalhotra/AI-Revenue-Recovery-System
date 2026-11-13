# AI Revenue Manager: simulator (Phase 2, reworked in Phase 3)

Folder layout
  config/simulator.yaml    every number the simulator uses, with source and status
  sim/config.py            checks the config and prints the parameter to source table
  sim/features.py          the 29 bandit features and the 5 helper features
  sim/generator.py         step 2: builds one failed payment (customer, history, cause, Layer 2 view)
  sim/reward.py            step 3: the reward core; chances per true cause and hidden type, and the
                           answer key from a belief updated after each failed day (Phase 3, decisions 36 to 45)
  sim/masks.py             masking rules shared with the policy engine
  sim/checks.py            step 3 provisional checks
  sim/engine.py            step 4: the day engine (plays a failed payment day by day)
  tests/test_engine.py     step 4 checks and episode report
  sim/policies.py          reference policies (no action, retries only, emails only, full stack rules, random, oracle)
  sim/calibrate.py         step 5: calibration search and fresh seed report
  sim/binding.py           step 6: the binding run of all checks on situations episodes reach
  sim/datasets.py          step 7: builds the training pool, test set and logged history store
  tests/test_datasets.py   step 7 checks
  tests/test_generator.py  step 2 checks and calibration report (incl. Layer 2 calibration error, T5)
  sim/population_check.py  Phase 3 Stage A: K1 to K6 against KKBox and Telco (needs data/phase0)
  sim/validation.py        Phase 3 Stage D: independent validation V1 to V9
  sim/lookahead.py         Phase 3 Stage E: myopic, rollout and exact planners over the whole episode
  tests/test_lookahead.py  Stage E checks (planner values match the engine; rollout never below myopic)
  sim/sweeps.py            Phase 3 Stage F: sensitivity sweeps with recalibration at every point (decision 52)
  tests/test_sweeps.py     Stage F checks (every point applies and validates; shares rebalance)
  sim/layer3.py            Phase 4: Layer 3 warm start reward model (decision 55)
  tests/test_layer3.py     Layer 3 checks (observable columns only; ridge; weights; greedy)
  sim/learners.py          Phase 4: LinUCB, collapsed LinUCB, epsilon-greedy, Thompson Sampling, greedy (decision 56)
  sim/methods.py           Phase 4: training, fair tuning and the 20 run comparison (decision 54)
  tests/test_learners.py   learner checks (exact inverse, collapsed features, reproducible, frozen, Thompson draw)
  sim/stats.py             Phase 4: hypothesis tests and success criteria (decision 54)
  tests/test_stats.py      checks on the t, normal and Wilcoxon tails and Holm
  sim/audit.py             Phase 4: audit record per decision and criterion S3 (decision 57)
  tests/test_audit.py      checks that records add up, are read only and change no decision
  config/layer2.yaml       decision 60 settings: reason codes, generic rate, classifier, seed blocks, checks
  sim/layer2.py            Phase 4: trained Layer 2 classifier on reason codes, World B generator (decision 60)
  sim/world_b.py           Phase 4: end to end LinUCB rerun in World B, W1 to W3 (decision 60)
  tests/test_layer2.py     posterior is exact, World B changes only Layer 2, Newton and temperature recover known values
  config/layer5.yaml       Phase 5 settings: fictional merchant, support contact, wording thresholds, rounding
  sim/layer5_facts.py      Phase 5 step 2: the fact table, the only source of numbers Layer 5 may state (decision 64)
  tests/test_layer5_facts.py  fact table checks (rounding, discount, settings, invented numbers caught)
  config/layer5_phrases.yaml  Phase 5 phrase bank: approved sentences, action and cause names, 29 feature glossary
  sim/layer5.py            Phase 5 steps 3 to 6: the Layer 5 writer (customer email, agent note, merchant explanation)
  tests/test_layer5.py     writer checks (no digits in the bank, right outputs per action, reproducible, read only)
  sim/layer5_checks.py     Phase 5 step 7: checks T1 to T8 on all 2,000 records, report only numbers, 50 record review sheet
  sim/curves.py            Phase 4: learning curve (training regret) report from compare_results.npz
  sim/ope.py               Phase 4: off policy evaluation error, DM, IPS, SNIPS and DR against the answer key (decision 58)
  tests/test_ope.py        checks that the estimators recover known values
  step0_friction_test.py   the friction scale test behind decision 20

Setup (once, from the AI-Revenue-Manager folder, with the venv active)
  pip install -r requirements.txt

Run from inside the simulator folder:
  python -m sim.config config/simulator.yaml            check the config
  python -m sim.config config/simulator.yaml --table    parameter to source table
  python -m pytest tests -q                             all checks (expect: 74 passed)
  python -m tests.test_generator                        step 2 calibration report
  python -m sim.checks                                  step 3 provisional checks
  python -m tests.test_engine                           step 4 episode report
  python -m sim.calibrate --report                      step 5 calibration report (about 1 minute)
  python -m sim.calibrate                               rerun the calibration search (about 2 minutes)
  python -m sim.binding                                 step 6 binding run (about 1 minute)
  python -m sim.datasets                                step 7 build all datasets into data/generated (about 3 to 5 minutes)
  python step0_friction_test.py                         friction test
  python -m sim.population_check                        Phase 3 K1 to K6 vs KKBox and Telco (needs data/phase0)
  python -m sim.validation                              Phase 3 V1 to V9 on the 30,000 test scenarios (about 6 to 10 minutes)
  python -m sim.lookahead                               Phase 3 Stage E: T6 and the lookahead oracle (25 min on 2 cores; uses all cores)
  python -m sim.lookahead --feasibility                 Stage E exact planning feasibility test (about 4 minutes)
  python -m sim.sweeps                                  Phase 3 Stage F: one at a time sweeps, 51 points, all cores (about 10 min on 24 cores)
  python -m sim.sweeps --list                           list the sweep points
  python -m sim.layer3                                  Phase 4: fit Layer 3 on the logged history, choose the variant, save layer3.npz
  python -m sim.methods tune                            Phase 4: fair tuning, 13 jobs (about 8 min on 24 cores)
  python -m sim.methods compare                         Phase 4: 20 runs x 5 learners + fixed policies on the test set
  python -m sim.methods tune --train=2000               quick cross machine check (not a verdict)
  python -m sim.stats                                   Phase 4: hypothesis tests P1 to P3, D1 to D4, success criteria, fairness slices
  python -m sim.curves                                  Phase 4: learning curve (regret) report, saves curves_summary.json (seconds)
  python -m sim.layer2                                  Phase 4: fit Layer 2, L2-1 to L2-3, generic rate sweep (about 1 minute)
  python -m sim.world_b                                 Phase 4: World B logged history + 20 LinUCB runs + baselines, W1 to W3 (needs sim.layer2; about 10 min on 24 cores)
  python -m sim.layer5_facts                            Phase 5 step 2: fact tables for the 2,000 audit records (seconds)
  python -m sim.layer5                                  Phase 5: write all Layer 5 outputs to data/generated/layer5_messages.jsonl (seconds)
  python -m sim.layer5_checks                           Phase 5: T1 to T8, report, review sheet (under a minute)
  python -m sim.audit                                   Phase 4: audit every LinUCB decision on the test set, judge S3 (about 8 min)
  python -m sim.audit --load                            same, reusing the saved LinUCB state
  python -m sim.ope                                     Phase 4: OPE error on the 50,000 logged episodes, O1 to O4 (needs sim.audit first; about 5 to 10 min)
