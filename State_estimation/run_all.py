"""
run_all.py — batch execution of EM / ECM Joint UKF notebooks
=============================================================
Edit the USER CONFIGURATION block below, then run:

    python run_all.py

Output
------
  Executed notebooks are saved to:
    Notebooks/executed/<experiment>/<notebook_stem>_<experiment>.ipynb

  Estimation results (pkl + json) are saved by the notebooks themselves to:
    Data/Simulate_cycles/<pm>/<experiment>/Plant/EM Joint results/<run>/
    Data/Simulate_cycles/<pm>/<experiment>/Plant/ECM Joint results/<run>/
"""

import asyncio
import concurrent.futures
import datetime
import re
import sys
from pathlib import Path

# Windows: ProactorEventLoop doesn't support the add_reader API required by
# ZMQ/tornado (used internally by nbclient/Jupyter kernels).
# Switch to SelectorEventLoop to silence the RuntimeWarning.
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


# ═════════════════════════════════════════════════════════════════════════════
# Live-streaming preprocessor
# ═════════════════════════════════════════════════════════════════════════════

class LiveOutputPreprocessor(ExecutePreprocessor):
    """
    ExecutePreprocessor that forwards kernel stream messages to stdout
    in real time.  Each line is prefixed with *tag* so parallel runs
    can be told apart in the terminal.

    Works with nbconvert 6+ (backed by nbclient), where output_hook is
    called for every IOPub message as soon as it arrives from the kernel.
    """

    def __init__(self, tag: str = '', **kwargs):
        super().__init__(**kwargs)
        prefix = f'[{tag}] ' if tag else ''

        def _hook(msg: dict) -> None:
            msg_type = msg.get('header', {}).get('msg_type', '')
            content  = msg.get('content', {})

            if msg_type == 'stream':
                text = content.get('text', '')
                for line in text.splitlines():
                    stripped = line.rstrip()
                    # skip blank lines and tqdm carriage-return artefacts
                    if stripped and not stripped.startswith('\r'):
                        print(f'{prefix}{stripped}', flush=True)

            elif msg_type == 'error':
                ename  = content.get('ename',  'Error')
                evalue = content.get('evalue', '')
                print(f'{prefix}ERROR  {ename}: {evalue}',
                      file=sys.stderr, flush=True)

        # nbclient checks self.output_hook before its default handler
        self.output_hook = _hook


# ── Paths (do not edit) ───────────────────────────────────────────────────────
SCRIPT_DIR    = Path(__file__).resolve().parent
NOTEBOOKS_DIR = SCRIPT_DIR / 'Notebooks'
OUTPUT_DIR    = NOTEBOOKS_DIR / 'executed'

NOTEBOOK_EM  = 'em_joint_ukf_lli.ipynb'
NOTEBOOK_ECM = 'ecm_joint_ukf_lli.ipynb'

# ════════════════════════════════════════════════════════════════════════════
# USER CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

EXPERIMENTS = ['exp_dst', 'exp_dst_10', 'exp_dst_40']   # experiments to run

RUN_EM  = True    # run EM  Joint UKF (em_joint_ukf_lli.ipynb)
RUN_ECM = True    # run ECM Joint UKF (ecm_joint_ukf_lli.ipynb)

# Sequential: tasks run one after another (safest, recommended for EM Joint)
# Parallel  : multiple notebooks execute simultaneously
#   WARNING — EM Joint loads MIONet surrogates + PyBAMM: ~2-4 GB RAM per worker.
#   Running several EM instances at once may exhaust memory.
#   ECM Joint is lightweight (~200 MB); parallel is safe for ECM.
PARALLEL = True
WORKERS  = 6      # number of parallel workers (used only when PARALLEL = True)

# ════════════════════════════════════════════════════════════════════════════


# ═════════════════════════════════════════════════════════════════════════════
# Parameter injection
# ═════════════════════════════════════════════════════════════════════════════

def _inject_experiment(nb: nbformat.NotebookNode, experiment: str) -> None:
    """
    Replace the `experiment = '...'` assignment in cell-config with the
    requested experiment name.  Raises if the cell or the assignment is not found.
    """
    for cell in nb.cells:
        if cell.get('id') == 'cell-config':
            new_source, n_subs = re.subn(
                r"^(experiment\s*=\s*)['\"].*?['\"]",
                rf"\g<1>{experiment!r}",
                cell['source'],
                flags=re.MULTILINE,
            )
            if n_subs == 0:
                raise ValueError(
                    "Could not find `experiment = '...'` in cell-config — "
                    "parameter injection failed."
                )
            cell['source'] = new_source
            return
    raise ValueError("cell-config not found in notebook.")


# ═════════════════════════════════════════════════════════════════════════════
# Single-task runner  (must be at module level for ProcessPoolExecutor)
# ═════════════════════════════════════════════════════════════════════════════

def run_notebook(notebook_name: str, experiment: str) -> str:
    """
    Execute *notebook_name* with *experiment* injected, write the executed
    notebook to OUTPUT_DIR / experiment / <stem>_<experiment>.ipynb,
    and return the output path.
    """
    nb_path  = NOTEBOOKS_DIR / notebook_name
    out_dir  = OUTPUT_DIR / experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{nb_path.stem}_{experiment}.ipynb"

    # Short tag used as line prefix: "em/exp2" or "ecm/exp_dst"
    short = 'em' if 'em_joint' in notebook_name else 'ecm'
    tag   = f'{short}/{experiment}'
    ts    = lambda: datetime.datetime.now().strftime('%H:%M:%S')

    print(f"[{ts()}]  START   {notebook_name}  exp={experiment}", flush=True)
    try:
        with open(nb_path, encoding='utf-8') as f:
            nb = nbformat.read(f, as_version=4)

        _inject_experiment(nb, experiment)

        ep = LiveOutputPreprocessor(
            tag=tag,
            timeout=-1,            # no timeout — full-cycling runs can take hours
            kernel_name='python3',
        )
        ep.preprocess(nb, {'metadata': {'path': str(NOTEBOOKS_DIR)}})

        with open(out_path, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)

        print(f"[{ts()}]  DONE    {notebook_name}  exp={experiment}"
              f"  →  {out_path.relative_to(SCRIPT_DIR)}", flush=True)
        return str(out_path)

    except Exception as exc:
        print(f"[{ts()}]  ERROR   {notebook_name}  exp={experiment}  :  {exc}",
              file=sys.stderr, flush=True)
        raise


# ═════════════════════════════════════════════════════════════════════════════
# Entry point
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    # Build notebook list and task list from config
    notebooks = []
    if RUN_EM:
        notebooks.append(NOTEBOOK_EM)
    if RUN_ECM:
        notebooks.append(NOTEBOOK_ECM)
    if not notebooks:
        print("Nothing to run — set RUN_EM and/or RUN_ECM to True.")
        sys.exit(0)

    # EM tasks first, then ECM (deterministic ordering)
    tasks = [(nb, exp) for nb in notebooks for exp in EXPERIMENTS]

    # ── Summary ───────────────────────────────────────────────────────────────
    print("=" * 62)
    print("  EM / ECM Joint UKF  —  batch runner")
    print("=" * 62)
    print(f"  Notebooks   : {notebooks}")
    print(f"  Experiments : {EXPERIMENTS}")
    print(f"  Total tasks : {len(tasks)}")
    print(f"  Mode        : {'parallel (%d workers)' % WORKERS if PARALLEL else 'sequential'}")
    print(f"  Output dir  : {OUTPUT_DIR.relative_to(SCRIPT_DIR)}")
    if PARALLEL and NOTEBOOK_EM in notebooks:
        print()
        print("  *** WARNING: EM Joint uses ~2-4 GB RAM per worker. ***")
    print("=" * 62)
    print()

    t0 = datetime.datetime.now()
    n_ok = n_error = 0

    if PARALLEL:
        with concurrent.futures.ProcessPoolExecutor(max_workers=WORKERS) as pool:
            futs = {
                pool.submit(run_notebook, nb, exp): (nb, exp)
                for nb, exp in tasks
            }
            for fut in concurrent.futures.as_completed(futs):
                nb, exp = futs[fut]
                try:
                    fut.result()
                    n_ok += 1
                except Exception:
                    n_error += 1
    else:
        for nb, exp in tasks:
            try:
                run_notebook(nb, exp)
                n_ok += 1
            except Exception:
                n_error += 1
                print("  Continuing with next task ...", file=sys.stderr, flush=True)

    elapsed = datetime.datetime.now() - t0
    print()
    print("=" * 62)
    print(f"  Finished in {elapsed}")
    print(f"  OK: {n_ok}   Errors: {n_error}")
    print("=" * 62)
