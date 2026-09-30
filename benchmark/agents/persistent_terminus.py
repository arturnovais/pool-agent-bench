"""Terminus 2 that does not accept "task complete" while budget remains.

Autonomous agents often declare the task finished long before their budget ends, even when told to
use all of it. This variant tests whether that stopping, and not capability, limits the result: when
the agent marks the task complete with more than `margin_sec` left, it is told how much time remains
and asked to keep improving, instead of being asked to confirm. Everything else is Terminus 2.

    harbor run -a benchmark.agents.persistent_terminus:PersistentTerminus2 --ak budget_sec=7200 ...
"""

from __future__ import annotations

import time

from harbor.agents.terminus_2.terminus_2 import Terminus2, Terminus2Options


class PersistentTerminus2Options(Terminus2Options):
    budget_sec: float = 7200.0
    margin_sec: float = 180.0


class PersistentTerminus2(Terminus2):
    options_model = PersistentTerminus2Options

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._budget_sec = float(self.options.budget_sec)
        self._margin_sec = float(self.options.margin_sec)
        self._started = time.monotonic()

    @staticmethod
    def name() -> str:
        return "persistent-terminus-2"

    async def run(self, instruction, environment, context) -> None:
        self._started = time.monotonic()
        await super().run(instruction, environment, context)

    def _get_completion_confirmation_message(self, terminal_output: str) -> str:
        remaining = self._budget_sec - (time.monotonic() - self._started)
        if remaining <= self._margin_sec:
            return super()._get_completion_confirmation_message(terminal_output)
        self._pending_completion = False
        return (
            f"Current terminal state:\n{terminal_output}\n\n"
            f"The task is not over: about {remaining / 60:.0f} minutes of your budget remain, and the "
            "run only ends when the budget is over. Keep improving your policies until then, keeping "
            "/app/output/ up to date with your best ones."
        )
