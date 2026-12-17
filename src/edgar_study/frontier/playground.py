"""Local equation workspace shared by the JSON CLI and the opt-in browser editor."""

import json
import logging
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import numpy as np

from edgar_study.frontier import manual
from edgar_study.frontier.complexity import complexity
from edgar_study.frontier.grammar import compile_equation


def preview(proposal):
    """Evaluate declared parameters over a full turn without loading the recording."""
    eq = compile_equation(proposal)
    angles = np.linspace(0, 2 * np.pi, 361)
    values = np.asarray(eq.model(angles, *eq.initial.values()))
    if not np.isfinite(values).all():
        raise ValueError("The initial curve is nonfinite on the preview grid.")
    return dict(
        angles=angles.tolist(),
        values=values.tolist(),
        parameters=len(eq.initial),
        complexity=complexity(eq.text, len(eq.initial)),
    )


@dataclass
class Workspace:
    output: Path
    dataset: Path
    upstream: Path
    solver: str = "jax"
    _busy: Lock = field(default_factory=Lock, init=False)

    @property
    def journal(self):
        return self.output / "trials.jsonl"

    def execute(self, action, proposal=None):
        """Dispatch the same commands for the CLI and browser without spawning a subprocess."""
        if action == "history" and proposal is None:
            return manual.history(self.journal)
        if action in ("charts", "curve"):
            from edgar_study.frontier import viewer

            wave = json.loads((self.output / "wave.json").read_text())
            if action == "curve":
                if not isinstance(proposal, dict) or not isinstance(proposal.get("probe"), str):
                    raise ValueError("Supply a saved probe ID.")
                try:
                    return viewer.curve(wave, proposal["probe"])
                except (KeyError, IndexError, TypeError, ArithmeticError) as exc:
                    raise ValueError("No curve for this probe.") from exc
            path = self.output / "charts.json"
            charts = json.loads(path.read_text()) if path.is_file() else None
            return viewer.chart_data(wave, charts, step=(proposal or {}).get("step"))
        if isinstance(proposal, dict) and set(proposal) == {"trial"}:
            number = proposal["trial"]
            rows = manual.history(self.journal)
            if type(number) is not int or not 1 <= number <= len(rows) or rows[number - 1]["trial"] != number:
                raise ValueError("Unknown trial number.")
            if action == "history":
                return rows[number - 1]
            proposal = {key: rows[number - 1][key] for key in ("equation", "initial")}
        if action not in ("preview", "fit"):
            raise ValueError("Expected preview, fit or history with an optional trial number.")
        if not isinstance(proposal, dict) or set(proposal) != {"equation", "initial"}:
            raise ValueError("Supply equation and initial, or a saved trial number.")
        if action == "preview":
            return preview(proposal)
        return manual.submit(
            proposal,
            journal=self.journal,
            output=self.output,
            dataset=self.dataset,
            upstream=self.upstream,
            solver=self.solver,
        )

    def post(self, path, headers, stream, port):
        """Accept only bounded JSON proposals from the local editor or an explicit API client."""
        if path not in ("/api/playground/preview", "/api/playground/trials"):
            return 404, {"error": "Unknown playground operation."}
        host = headers.get("Host")
        if (
            host not in (f"127.0.0.1:{port}", f"localhost:{port}")
            or headers.get("Origin", f"http://{host}") != f"http://{host}"
            or headers.get("X-Playground") != "1"
        ):
            return 403, {"error": "Use the local playground page."}
        if headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return 415, {"error": "Expected application/json."}
        try:
            size = int(headers.get("Content-Length", "0"))
            if not 0 < size <= 16384:
                return 413, {"error": "Expected a JSON body of at most 16 KiB."}
            proposal = json.loads(stream.read(size))
            if path == "/api/playground/preview":
                return 200, self.execute("preview", proposal)
            if not self._busy.acquire(blocking=False):
                return 409, {"error": "A fit is already in progress."}
            try:
                return 201, self.execute("fit", proposal)
            finally:
                self._busy.release()
        except (ValueError, ArithmeticError, RecursionError) as exc:
            return 400, {"error": str(exc)}
        except FileNotFoundError:
            return 503, {"error": "Recording or upstream files missing. Check --dataset and --upstream."}
        except Exception:
            logging.exception("Playground request failed")
            return 500, {"error": "Request failed. Check the server log and saved trials before retrying."}


def run(args):
    """Serve the workspace or return one machine-readable result."""
    space = Workspace(args.output, args.dataset, args.upstream, getattr(args, "solver", "jax"))
    proposal = None
    if args.equation is not None or args.initial is not None:
        proposal = dict(equation=args.equation, initial=args.initial)
    if getattr(args, "trial", None) is not None:
        if proposal is not None:
            raise SystemExit("Use --trial or --equation and --initial, not both.")
        proposal = {"trial": args.trial}
    if args.action not in ("preview", "fit", "history") and proposal is not None:
        raise SystemExit("Use preview or fit with an equation or trial.")
    if getattr(args, "step", None) is not None:
        if args.action != "charts":
            raise SystemExit("Use --step with charts.")
        proposal = {"step": args.step}
    if args.action == "curve" or getattr(args, "probe", None) is not None:
        if args.action != "curve" or not args.probe:
            raise SystemExit("Use curve with --probe BATCH-INDEX.")
        proposal = {"probe": args.probe}
    if args.action == "serve":
        from edgar_study.frontier import viewer

        args.run = space.output / "wave.json"
        return viewer.serve(args, workspace=space)
    try:
        with redirect_stdout(sys.stderr):
            result = space.execute(args.action, proposal)
        print(json.dumps(result, allow_nan=False))
    except (ValueError, OSError, ArithmeticError) as exc:
        raise SystemExit(json.dumps({"error": str(exc)})) from exc
