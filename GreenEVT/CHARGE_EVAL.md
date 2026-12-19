# Charge decision evaluation -- HPC runbook

Compares three ways an EV driver decides when, where and how much to charge,
inside the team's multi-day ActivityGen sim (`Scripts/traci_testing.py`):
batteries carry over between a household's legs, cars charge at home
overnight, and at the start of every EV leg one decision is made -- drive
on, or detour to a public charger and charge to a target. Only that
decision changes between policies:

| policy | what decides |
|---|---|
| `base` | the sim's own `choose_least_impact_charger`: charge only if the leg can't be finished with a 10% reserve; pick the charger with the least added time; charge to 90% |
| `risk` | the same rule, but each household gets a riskiness score r ~ N(0.5, 0.2) that sets its reserve (30% cautious -> 5% risky) and charge target (90% -> 50%) |
| `llm-<model>` | an LLM (served by vLLM) sees the leg -- time of day, SoC, whether it ends at home, and the same charger options -- and picks charge / station / target SoC. Run once per model (below) |

Models compared (all unquantized bf16, one 40 GB A100 each):

| model | Hugging Face id | results folder |
|---|---|---|
| Qwen3 4B | `Qwen/Qwen3-4B` | `llm-qwen3-4b` |
| Qwen3 8B | `Qwen/Qwen3-8B` | `llm-qwen3-8b` |
| Llama 3.2 1B | `meta-llama/Llama-3.2-1B-Instruct` | `llm-llama-3.2-1b-instruct` |
| Llama 3.2 3B | `meta-llama/Llama-3.2-3B-Instruct` | `llm-llama-3.2-3b-instruct` |
| Llama 3.1 8B | `meta-llama/Llama-3.1-8B-Instruct` | `llm-llama-3.1-8b-instruct` |

All three get the same households, first-day battery levels (seeded per
household) and SUMO seed.

Two separate SLURM jobs:

```
llm_server/serve_model.slurm      GPU job (batch-warp, 1x 40 GB A100) -- vLLM serving one MODEL; one job per model
Scripts/hpc/run_charge_eval.slurm CPU job (batch-warp) -- SUMO + charge_eval.py, runs base, risk and each LLM_MODELS entry in turn
```

They find each other through `$WORK/vllm_endpoints/<jobid>.json`
(`{"host", "port", "model"}`, matched by model name), which the model job writes once vLLM answers
and deletes when it exits. The sim job waits (up to 60 min) for one to
appear, so both can be submitted back to back.

## Files

| file | purpose |
|---|---|
| `Scripts/traci_testing.py` | the team's multi-day sim; takes an optional `charge_policy` plus decision / leg / demand logs (default behavior unchanged) |
| `Scripts/charge_eval.py` | runs the sim once per policy, writes per-leg `trips.csv` and a side-by-side `summary.csv` |
| `Scripts/charge_policies.py` | the three policies + LLM client (stdlib HTTP only) |
| `Scripts/ev_per_car.py` | rewrites a route file so EV is per car, not per trip (section 3) |
| `Scripts/home_charging_mix.csv` | housing shares and home-charger odds per housing type (section 3) |
| `Scripts/combine_summaries.py` | merges `summary.csv` from several sim jobs into one table |
| `Scripts/replay_decisions.py`, `Scripts/hpc/run_replay.slurm` | replays logged decision states through any policies/models (section 4) |
| `Scripts/hpc/setup_sim_env.sh`, `requirements.txt` | sim venv (SUMO from the `eclipse-sumo` wheel) |
| `Scripts/hpc/smoke/` | tiny 5x5 grid, 12 households commuting for 2 days, for checking the pipeline works |
| `llm_server/setup_env.sh`, `requirements.txt` | model venv (vLLM) |

## 1. One-time setup

**Log in.** Either `ssh <username>@login.hpc.tntech.edu`, or, if SSH doesn't
work from your machine, the Open OnDemand web portal at
https://ood.hpc.tntech.edu (TTU sign-in; use its shell or a Desktop app's
terminal). Off campus, either may need TTU's VPN.

**Find your account and storage folder.** Both are printed at the bottom of
the message shown when you log in over SSH:

```
Job submission accounts you have access to:
 <account> ...
Group storage folders you have access to:
 /work/projects/<account> ...
```

From a web-portal shell, which may not show that message:
`sacctmgr -n show assoc user=$USER format=account%30` and `ls /work/projects`.
Use the account for this NSF project; if there are several and it's unclear
which, ask the PI. Home directories are very small, so `WORK` should be a
folder in the group storage, e.g. `/work/projects/<account>/<username>`. It
holds the venvs, the five model downloads (~65 GB in bf16), endpoint files
and results -- budget ~100 GB.

Edit placeholders:
- `WORK=<path_to_work_folder>` in **both** `llm_server/setup_env.sh` and
  `Scripts/hpc/setup_sim_env.sh` -- must be identical (shared endpoint folder).
- `--account=<account_name>` in all three `.slurm` files.

One command does all of it (run in `GreenEVT`, with your own values):

```bash
sed -i 's#<path_to_work_folder>#/work/projects/<account>/<username>#; s#<account_name>#<account>#' \
    llm_server/setup_env.sh Scripts/hpc/setup_sim_env.sh llm_server/serve_model.slurm \
    Scripts/hpc/run_charge_eval.slurm Scripts/hpc/run_replay.slurm
```

**Build the two venvs** from an interactive session (the login node can't be
used for this). `hpcshell` defaults to 1 CPU / 2 GB / 2 h, which is too small
for installing vLLM, so ask for more. Python comes from Spack's
`py-virtualenv` (RCD's documented method; as of Nov 2026 it gives Python
3.13, which vLLM and SUMO support); all packages are plain `pip`, never
`spack load`.

Create **both** venvs before sourcing either setup script: the scripts
`unset PYTHONPATH`, after which Spack's `virtualenv` fails with
`No module named 'virtualenv'` until you open a fresh shell.

```bash
hpcshell --account=<account_name> --cpus-per-task=8 --mem=32G --time=03:00:00
cd <repo>/GreenEVT
mkdir -p $WORK    # if it doesn't exist yet; same path as in the setup scripts
spack load py-virtualenv
virtualenv $WORK/llm_venv
virtualenv $WORK/sim_venv

# model venv
source llm_server/setup_env.sh
pip install -r llm_server/requirements.txt
deactivate

# sim venv
source Scripts/hpc/setup_sim_env.sh
pip install -r Scripts/hpc/requirements.txt
sumo --version     # first line: Eclipse SUMO sumo 1.27.1
deactivate

# Hugging Face login (needed for the gated Llama models; see below).
# Run after sourcing setup_env.sh so the token is stored under $WORK/hf_cache.
# (Current huggingface_hub has the `hf` command; `huggingface-cli` is gone.)
source llm_server/setup_env.sh
hf auth login

# pre-download all five models (also confirms the node has internet access)
for m in Qwen/Qwen3-4B Qwen/Qwen3-8B meta-llama/Llama-3.2-1B-Instruct \
         meta-llama/Llama-3.2-3B-Instruct meta-llama/Llama-3.1-8B-Instruct; do
    hf download "$m"
done
```

Two SUMO workarounds for the Rocky 8 nodes are already built in, so nothing
to do, but good to know if SUMO misbehaves:
- `Scripts/hpc/requirements.txt` pins the `manylinux2014` build of
  eclipse-sumo 1.27.1. pip would otherwise choose the `manylinux_2_28`
  build, which needs `libatomic`, and the nodes don't have it.
- Run directly, the wheel's `sumo` binary segfaults (exit 139, often with
  no output at all). Started through `/lib64/ld-linux-x86-64.so.2` it works,
  so `setup_sim_env.sh` writes a wrapper to `$WORK/sumo_wrap/sumo` and puts
  it first on `PATH`.

**Llama access (one-time, before the download).** Meta's Llama repos are
gated: on huggingface.co, sign in, open each of the three `meta-llama/...`
model pages and accept the license (approval is usually quick but not
instant), then create a read token under Settings -> Access Tokens and paste
it into `hf auth login`. The Qwen models need none of this.

If `virtualenv` reports an old Python (< 3.10) or the download hangs (no
internet from compute nodes), stop and open an HPC Issues ticket / RCD
booking -- the rest of the setup depends on both.

## 2. Smoke test (does it work?)

Uses the bundled grid: 12 households commuting home -> work -> home for 2
days (48 EV legs), with a deliberately tiny battery so public-charging
decisions actually happen. Uses one model (Qwen3-4B, smallest download that
isn't gated); takes a few minutes once the model is up.

Submit from a login-node shell with no venv active (`--export=ALL` copies
your shell's environment into the job). A short `--time` helps the jobs start
sooner when the cluster is busy:

```bash
cd <repo>/GreenEVT/llm_server
SERVER=$(sbatch --parsable --time=03:00:00 --export=ALL,MODEL=Qwen/Qwen3-4B serve_model.slurm)

cd ../Scripts/hpc
SMOKE=NET=hpc/smoke/dummy_grid.net.xml,ROUTES=hpc/smoke/routes.xml,CHARGERS=hpc/smoke/chargers.xml,DAYS=2,EXTRA_ARGS="--home-mix legacy --soc-mean 25"

# base + risk need no GPU: runs right away, done in a few minutes
sbatch --time=01:00:00 --export=ALL,$SMOKE,POLICIES="base risk" run_charge_eval.slurm

# llm starts once the model job starts (it then waits for the model to load),
# and a tiny job stops the model server when it's done, so nobody has to watch
SIM=$(sbatch --parsable --dependency=after:$SERVER --time=01:00:00 \
      --export=ALL,$SMOKE,POLICIES=llm,LLM_MODELS=Qwen/Qwen3-4B,LLM_WAIT_MINUTES=30 run_charge_eval.slurm)
sbatch --dependency=afterany:$SIM --account=<account_name> --time=00:05:00 \
      --job-name=stop-llm --output=stop-llm-%j.log --wrap="scancel $SERVER"

squeue -u $USER
```

The two sim jobs write separate result folders; to see one table:
`python ../combine_summaries.py $WORK/charge_eval_out/seed_42_<job1> $WORK/charge_eval_out/seed_42_<job2>`
(with the sim venv active).

Paths in `NET`/`ROUTES`/`CHARGERS` are relative to `GreenEVT/Scripts`
(the sim job `cd`s there). Logs: `charge-llm-vllm-<jobid>.log` in
`llm_server/`, `charge-eval-sim-<jobid>.log` in `Scripts/hpc/`.

**It works if** the sim log ends with a table and `Wrote .../summary.csv`, and:
- `ev_legs` = 48 and `completed` = 48 for `base`, `risk` and `llm-qwen3-4b`
- `legs_charging_pct` > 0 for all three (charging decisions are executed)
- `llm_fallbacks` = 0, or at least small -- fallbacks mean the model's reply
  was unusable; the reason is in the `llm_fallback` column of
  `llm-qwen3-4b/trips.csv`
- `llm_latency_s_mean` is a number, not `nan`

Results: `$WORK/charge_eval_out/seed_42_<jobid>/` -- `summary.csv`, and per
policy folder:

| file | contents |
|---|---|
| `trips.csv` | one row per EV leg: start/arrival/min SoC, charger and target, charge and queue time; for risk the household's riskiness; for llm the prompt and the model's decision |
| `decisions.jsonl` | the full state at every decision (SoC, capacity, time, destination, home-return, energy estimate, and every charger's routes, energy, power and occupancy) plus the choice -- input for replay (section 4) |
| `charge_events.csv.gz` | **raw charging data at the sim's full resolution**: every 1-second step's energy (Wh) per charging vehicle and station (also gives instantaneous kW: Wh per 1-s step x 3.6) |
| `station_occupancy.csv` | every change in the number of vehicles at each station, with their IDs (ports in use over time) |
| `stations.csv` | each station's lane, edge, position, power, efficiency, x/y and lon/lat -- for matching real chargers by location |
| `households.csv` | each EV household's battery capacity and home edge with x/y and lon/lat -- for area-level demand |
| `home_sessions.csv` | home charging sessions: home edge, start (arrival home), end at the home charger's rate, energy |
| `home_pending.csv` | households home at the end of the sim that never left again (their overnight charge never happens in the sim), with charge and capacity |
| `station_demand.csv` | convenience: energy and average kW per station per minute (`--demand-bin-s`) |
| `run_info.json` | step length, days, seed, home charger power/efficiency, and every argument used |
| `charging_totals.csv`, `sumo.log` | the sim's own totals and SUMO's log |

The demand files keep everything at the simulation's own resolution, so the
real charge-demand data can be matched in whatever form it comes -- per
charger, per port or per area; kW readings or kWh per interval; any bin size
or alignment -- without re-running. Checked: per-second events, per-minute
bins and the sim's station totals agree exactly.

For reference, this exact smoke test gave base / risk `legs_charging_pct` of
14.58 / 14.58, `depleted` of 3 / 3, and `public_kwh` of 4.927 / 3.04, both
locally and on the HPC (Nov 2026). Base and risk must match that exactly
(same seed, fully deterministic); llm numbers depend on the model. On the HPC,
Qwen3-4B gave `llm_fallbacks` 0 and `llm_latency_s_mean` 0.74. SUMO's `Warning: Battery of vehicle ... is
depleted` lines in the log correspond to the `depleted` count.

A `Could not connect to TraCI server ... Retrying` line at the start of each
policy is normal -- SUMO is still starting up.

## 3. Real runs (Palo Alto)

Use the team's 1-day ActivityGen route file `6_179_rou.xml` (`DAYS=1`), the
PA network, and the real-charger file `chargers_palo_alto.xml` (see
"Chargers" below).

**Make EVs per car first.** The team's `assign_vehicles_new_vtype` picks 15%
of *trips*, so most cars switch between EV and gas from trip to trip (854 of
917 EV-using cars in `6_179_rou.xml`), which breaks the battery and
home-charging chain. Rewrite the file once so 15% of *cars* are EVs on every
trip (only the `type` attributes change):

```bash
python ev_per_car.py <6_179_rou.xml> <6_179_ev_per_car_rou.xml> --share 0.15 --seed 42
```

and use `6_179_ev_per_car_rou.xml` as `ROUTES` below.

**Home charging** comes from `home_charging_mix.csv` by default: each
household draws a housing type at Palo Alto's Census shares (ACS 2019-2023,
B25032: single-family 64.8%, 2-4 units 4.4%, 5+ units 30.9%), then a home
charger with that type's odds. Overall that gives about 35% none, 34% Level 1
(1.44 kW) and 31% Level 2 (7.2 kW). The first-leg SoC depends on the charger
(`--start-soc`, default `none=45:20,level1=65:15,level2=85:10`, mean:sd in %).
The charger odds and starting SoCs are assumptions; change them in the CSV or
with `EXTRA_ARGS`. Each household's draw is in `households.csv`, and the LLM
prompt tells the driver whether they have a home charger.
`EXTRA_ARGS=--home-mix legacy` restores the old setup (every home 7.2 kW,
SoC N(50, 10)); on the smoke test it reproduces the earlier numbers exactly. Leave out the tracker: it writes every job's counts to one
fixed file, so parallel jobs would overwrite each other, and the charging
evaluation doesn't use it.

```bash
PA="NET=<PA.network.net.xml>,ROUTES=<6_179_ev_per_car_rou.xml>,CHARGERS=./chargers_palo_alto.xml,DAYS=1,SEED=42"
MODELS="Qwen/Qwen3-4B Qwen/Qwen3-8B meta-llama/Llama-3.2-1B-Instruct meta-llama/Llama-3.2-3B-Instruct meta-llama/Llama-3.1-8B-Instruct"

# one GPU job per model
cd <repo>/GreenEVT/llm_server
for m in $MODELS; do sbatch --export=ALL,MODEL=$m serve_model.slurm; done

# base + risk once (no model needed), then one sim job per model, all in parallel
cd ../Scripts/hpc
sbatch --export=ALL,$PA,POLICIES="base risk" run_charge_eval.slurm
for m in $MODELS; do sbatch --export=ALL,$PA,POLICIES=llm,LLM_MODELS=$m run_charge_eval.slurm; done

# when all sim jobs are done: one table with base, risk and all five models
source setup_sim_env.sh && cd ..
python combine_summaries.py $WORK/charge_eval_out/seed_42_* --out $WORK/charge_eval_out/combined_seed_42.csv
```

Each sim job waits (up to 60 min, `LLM_WAIT_MINUTES`) for its model's server,
so submit everything at once. Every job uses the same seed, so base and risk
only need to run once, and each model sees the identical population. If GPUs
are scarce, the model jobs can also run one or two at a time -- a sim job just
waits for its model. Alternatively, one sim job can run several models in
turn: `LLM_MODELS="<id> <id>"` (all those model jobs must be up).

- `DAYS` must match the schedule: e.g. the 10k-population `6_179_rou.xml`
  covers one day (departures end around 18:15), so `DAYS=1`.
- `CHARGERS` defaults to `./chargers_additional.xml` (in `Scripts/`), the
  team's older 5-station file; pass `./chargers_palo_alto.xml` for these runs.

**Chargers.** `Scripts/chargers_palo_alto.xml` is built by
`Scripts/build_chargers.py` from the City of Palo Alto session data
("Electric Vehicle Charging Station Usage (July 2011 - Dec 2020)", downloaded
from data.paloalto.gov as `ChargePoint Data CY20Q4.csv`; 259,415 sessions, 47
stations, 80 ports). Not in git: download it into `GreenEVT/data/Palo Alto/`
to rebuild. It holds:
- one sim station per real station and port type (48 placed)
- each port's measured rating: 95th percentile of kWh / charging hours, about
  6.1 kW for Level 2 and 1.4 kW for Level 1
- room for as many cars as the station has ports
- `chargers_palo_alto_stations.csv`, which maps every sim id to the real
  station name, ports, rating, lane and distance; join on it to compare
  sim and real demand charger by charger

Placement uses the team's rule (nearest lane within 100 m), then 400 m for
the Cambridge and Sherman garages, whose side streets the network lacks
(placed 190-320 m away). Placed stations cover 89% of real sessions. Mitchell
Park Library (`MPL #1-6`, 11% of sessions) is east of the network and can't
be placed: leave it out of the real data in comparisons. Note the city data
lists `BRYANT # 1` (13 sessions) apart from `BRYANT #1`; kept as given.

Rebuild (needs `pyproj` for lat/lon):

```bash
cd <repo>/GreenEVT/Scripts
python build_chargers.py --csv "../data/Palo Alto/ChargePoint Data CY20Q4.csv" \
    --net <PA.network.net.xml> --out chargers_palo_alto.xml --max-radius 400
```
- If you do use a tracker (`TRACKER=`), it writes to `../outputs/<name>_traffic.xml`
  relative to its own folder, so keep it in a `trackers/` folder next to an
  `outputs/` folder, and run only one job with it at a time.
- EVs are the vType `electric_vehicle` with the battery device params, and
  trip IDs follow ActivityGen's `<household>:<trip number>` form -- the sim
  uses them to carry battery state and detect return-home legs.
- Several seeds can run as parallel sim jobs against the same model jobs.
- `POLICIES="base risk"` runs without the model job at all.

Calibrate after the first run:
- **Energy estimate:** decisions use `--wh-per-m 0.20` (the sim's default).
  SUMO's battery model used ~0.31-0.37 Wh/m on the smoke grid, which is why
  base runs some batteries empty there. If base shows `depleted` legs on PA,
  or `arrival_soc` well below the "predicted arrival SoC" in llm prompts,
  raise it with `EXTRA_ARGS="--wh-per-m <value>"` (applies to all three
  policies).
- **Does anyone need to charge?** Long-range batteries, short urban legs and
  overnight home charging can mean nobody ever stops at a public charger, and
  then all three policies look identical. Check `legs_charging_pct`; lower
  `--soc-mean` (first-day SoC) or use more days if it's ~0.

Other useful `EXTRA_ARGS`: `--soc-sd`, `--risk-mean`, `--risk-sd`,
`--llm-concurrency` (default 16 simultaneous requests), `--deterministic`,
`--verbose` (the sim's per-step prints; very large logs).
`python charge_eval.py -h` lists everything.

## 4. Comparing methods on identical states (replay)

Each closed-loop run above diverges from the others as soon as two methods
decide differently (different charging -> different SoC and traffic later).
To compare *decisions* like for like, replay one run's logged states through
every method: no SUMO, just each policy/model deciding on exactly the same
sequence of states.

```bash
cd <repo>/GreenEVT/Scripts/hpc
# e.g. every method on the states base encountered (model jobs must be up)
sbatch --export=ALL,STATES=$WORK/charge_eval_out/seed_42_<base job>/base,LLM_MODELS="$MODELS" run_replay.slurm
```

Output: `replay_<job>.csv` next to the states, one row per state with SoC,
time, home-return, direct-route arrival SoC, the logged choice, and each
method's charge / station / target side by side. The log prints each
method's charge rate and pairwise agreement on charge / don't charge, and
`matches_logged` for the run's own method, which must be 1.000 (replay
reproduces the run exactly). Replays of base and risk need no model job and
finish in seconds. Any run's states can be used (`.../risk`,
`.../llm-qwen3-8b`, ...), and `STATES` may list several.

## 5. Determinism

Everything that could vary between runs is fixed, so reruns with the same
inputs and `SEED` give identical files:
- first-day battery levels and riskiness are seeded per household; SUMO gets
  `--seed` and `--threads 1`;
- vehicles are handled in sorted ID order each step, and the sim job sets
  `PYTHONHASHSEED=0`;
- decision states are routed with a copy of the EV type that has no speed
  deviation. (SUMO's `findRoute` otherwise draws a random speed factor for a
  throwaway vehicle, which shifts every later vehicle's random draws -- a
  method that routes more would change traffic for reasons unrelated to its
  decisions.) Travel times are unaffected; the team's default path still
  routes as before.

Checked locally: rerunning under different Python hash seeds gives identical
outputs; doubling the routing queries per decision leaves the sim unchanged;
on the same state, the state-based base makes the same choice as
`choose_least_impact_charger` every time.

The LLM is the one part that can still vary: decoding is greedy
(temperature 0, fixed request seed), but GPU arithmetic can differ slightly
depending on which requests share a batch and on prefix caching. For runs
that must be reproducible, use `DETERMINISTIC=1` on the model job (no prefix
caching), `EXTRA_ARGS="--deterministic"` on the sim/replay job (one request
at a time), and give each model job only one sim job at a time. Every
response is also cached in `llm_cache.json` in the run folder, so the
decisions a run actually made are always on record and replays against that
folder's cache are exact.

## Troubleshooting

| symptom | likely cause / fix |
|---|---|
| sim: `No model endpoint came up` | model job not running or crashed -- check `squeue` and the vLLM log; `WORK` differs between the two setup scripts |
| vLLM log: CUDA / out-of-memory at startup | lower `--gpu-memory-utilization` or `--max-model-len` in `serve_model.slurm` (the A100s are 40 GB); `squeue` should show the job on a gpunode003-012 |
| sim log: endpoint found but requests time out | the sim node can't reach the GPU node's port -- both jobs must be on `batch-warp`; if they are, ask RCD whether node-to-node traffic on high ports is allowed |
| job pending a long time | check `squeue -u $USER` REASON; `batch-warp` is low priority under fair share, so waits are normal when the cluster is busy |
| vLLM log: driver/CUDA version error | install a vLLM/torch build matching the node's driver (pin `vllm==<ver>` in `llm_server/requirements.txt`) |
| vLLM log / download: `401`, `403`, `GatedRepoError` | Llama license not accepted for that repo, or no `hf auth login` -- see "Llama access" in step 1 |
| `huggingface-cli: command not found` | use `hf` (`hf download`, `hf auth login`) |
| `virtualenv`: `No module named 'virtualenv'` | a setup script was sourced in this shell and cleared `PYTHONPATH`; open a fresh shell (or `exit` and start a new `hpcshell`), then `spack load py-virtualenv` again |
| `sumo --version` prints nothing, or `Segmentation fault` / exit 139 | the wrapper isn't in use: source `Scripts/hpc/setup_sim_env.sh` (from this version on), and check `which sumo` shows `$WORK/sumo_wrap/sumo`; and that the venv has the `manylinux2014` build (`pip install --force-reinstall -r Scripts/hpc/requirements.txt`) |
| SSH to `login.hpc.tntech.edu` fails | use the web portal https://ood.hpc.tntech.edu; off campus, connect to TTU's VPN first |
| sim job pending with `Nodes required for job are DOWN, DRAINED or reserved...` | usually just a full cluster; lower the time limit (`scontrol update JobId=<id> TimeLimit=01:00:00`) so it can fit into gaps |
| `llm_fallback` = `request_failed: ... 400` | server rejected the request; check the vLLM log for the exact error. If it mentions `enable_thinking`/`chat_template_kwargs`, add `EXTRA_ARGS="--llm-thinking"` for that model's sim job |
| `pj_obj_create: Cannot find proj.db` in the sim log | harmless: lon/lat output is still correct (checked on the PA network) |
| RCD email: low GPU utilization | expected for the 1B/3B models (they can't fill an A100); harmless unless it says the GPU was unused |
| `llm_fallback` = `invalid_decision` | model picked a station not in its list or a bad target -- inspect `llm_decision` in `trips.csv` |
| sim: `ModuleNotFoundError: traci` / `sumo: not found` | sim venv not active or missing packages -- rerun step 1 for the sim venv |
| many legs `vanished` or `unfinished` | vehicles teleported out (`--time-to-teleport 300` in the sim) or the sim hit `DAYS`; check `sumo.log`, and that `DAYS` matches the ActivityGen schedule |
| LLM run slow | expected 1 call per EV leg; check `llm_latency_s_mean`; raise `--llm-concurrency` if many legs start together |

Running `traci_testing.py` directly (no `charge_policy`) behaves exactly as
before; on the smoke scenario it produces identical charging totals to
main's original version.
