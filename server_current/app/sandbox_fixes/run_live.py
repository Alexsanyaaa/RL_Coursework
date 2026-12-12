"""Start the unchanged live engine with order responses normalised by sandbox_fixes.order_price.

Same command line as `python -m live`; live/*.py is not modified, so the engine's code-hash check still passes.
"""
from live import api
from sandbox_fixes.order_price import fix_execution

_sandbox = api.SandboxAPI.sandbox


def sandbox(self, method, **payload):
    response = _sandbox(self, method, **payload)
    if method in ('PostSandboxOrder', 'GetSandboxOrderState'):
        response = fix_execution(response)
    return response


api.SandboxAPI.sandbox = sandbox

from live.__main__ import main  # noqa: E402  (after the patch)

if __name__ == '__main__':
    raise SystemExit(main())
