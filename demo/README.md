# AI Revenue Manager: live demo

A local merchant dashboard that runs the finished five layer pipeline on simulated failed renewals,
one simulated day at a time. Simulated data only; nothing is ever sent. Design and checks: the
"Demo phase: end to end pipeline and dashboard" doc (decisions 71 to 80).

## Setup (once, from the AI-Revenue-Manager folder, venv active)

    pip install -r requirements.txt
    pip install -r demo/requirements.txt

## Start (from the AI-Revenue-Manager folder, venv active)

    python -m demo                 World B (default): gateway reason codes read by the trained Layer 2
    python -m demo --world A       World A fallback: simulated Layer 2, frozen Phase 4 LinUCB
    python -m demo --port 8001     another port if 8000 is busy
    python -m demo --respond-only  only the Respond tab and About and limits (supervisor demo)

Respond tab: pick an example or enter one failed payment, press "Get the AI's response". The same
request can be sent as JSON to POST /api/respond (try it at /docs). Links: #preset=2&submit=1 fills
and sends the third example. The AI was trained and validated on simulated data; the page says so.

If Command Prompt says 'python' is not recognized even though the prompt shows (major_project),
run major_project\Scripts\activate.bat again (the label can outlive the venv's path).

The browser opens http://127.0.0.1:8000/ ; API reference at http://127.0.0.1:8000/docs .
Buttons: Advance one day, Run to the end, Reset. Links: #tab=results, #decision=<id>.

## Folder

    demo/__main__.py      the start command
    demo/app.py           FastAPI routes (read routes; advance, run and reset only move the simulation)
    demo/runner.py        the cohort and one simulated day (decision 72, 79)
    demo/pipeline.py      one decision: layers 1 to 5, then the engine's outcome
    demo/world.py         loads World A or B and the frozen learner (decision 71, 78)
    demo/gateway.py       simulated gateway, Razorpay style payment objects (decision 76)
    demo/store.py         SQLite; triggers make records, messages, outcomes and events read only (decision 74)
    demo/static/          the dashboard: plain HTML, JavaScript and hand drawn SVG charts (decision 73)
    demo/assets/          committed bundle: learner states, Layer 2 weights, results.json, manifest.json (decision 75)
    demo/bundle.py        rebuilds the bundle from simulator/data/generated
    demo/train_world_b.py trains and saves the World B learner (about 8 minutes)
    demo/parity.py        checks C1 to C3 against the saved research outputs (about 3 minutes)
    demo/respond.py       respond mode: one failure event in, the decision and messages out (decisions 81 to 85)
    demo/tests/           checks C4 to C7 and R1 to R5 (python -m pytest demo/tests -q)
    demo/data/            the demo database (not in Git; rebuilt from seeds on every start)

The demo imports the simulator as a library and never edits it (config fingerprint b083c5c5c62d5256).
