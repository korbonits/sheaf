"""Run live smoke cases.

    python smoke/run.py --matrix          # JSON list for a CI matrix
    python smoke/run.py chronos-3         # run one case in this environment

The environment must already have ``sheaf-serve[<extras>]`` installed; see
``.github/workflows/smoke.yml`` for the install each case gets.
"""

from __future__ import annotations

import json
import sys
import time
import traceback

from cases import CASES


def _matrix() -> None:
    print(
        json.dumps(
            [
                {
                    "case": name,
                    "extras": case.extras,
                    "pip": " ".join(case.pip),
                    "python": case.python,
                }
                for name, case in CASES.items()
            ]
        )
    )


def _run(name: str) -> int:
    case = CASES[name]
    from sheaf.backends._register import register_builtin_backends
    from sheaf.registry import _BACKEND_REGISTRY

    result: dict[str, object] = {"case": name, "backend": case.backend}
    stage = "import"
    try:
        register_builtin_backends()
        backend = _BACKEND_REGISTRY[case.backend](**case.kwargs)
        stage = "load"
        t0 = time.perf_counter()
        backend.load()
        result["load_s"] = round(time.perf_counter() - t0, 1)
        stage = "predict"
        request = case.request()
        backend.validate_request(request)
        t0 = time.perf_counter()
        response = backend.predict(request)
        result["predict_s"] = round(time.perf_counter() - t0, 2)
        stage = "check"
        case.check(response)
    except Exception as exc:
        traceback.print_exc()
        result.update(ok=False, stage=stage, error=f"{type(exc).__name__}: {exc}"[:400])
        if case.xfail:
            result["xfail"] = case.xfail
        print("SMOKE " + json.dumps(result))
        return 0 if case.xfail else 1
    result["ok"] = True
    if case.xfail:
        result["unexpected_pass"] = f"remove xfail from smoke/cases.py: {case.xfail}"
    print("SMOKE " + json.dumps(result))
    return 1 if case.xfail else 0


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    if sys.argv[1] == "--matrix":
        _matrix()
        return 0
    if sys.argv[1] not in CASES:
        print(f"unknown case {sys.argv[1]!r}; one of: {', '.join(CASES)}")
        return 2
    return _run(sys.argv[1])


if __name__ == "__main__":
    sys.exit(main())
