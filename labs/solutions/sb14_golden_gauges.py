"""Chapter 14, exercise 3: the nightly golden-set summary as Prometheus gauges."""

from __future__ import annotations


def golden_gauges(summary: dict[str, float], passed_gate: bool, ran_at: float) -> str:
    """Gauges, not counters: each night's value replaces the last. Bracketed names become labels."""
    lines = ["# TYPE policydesk_golden_score gauge"]
    for name, value in sorted(summary.items()):
        metric, _, register = name.partition("[")
        labels = f'metric="{metric}"' + (f',register="{register.rstrip("]")}"' if register else "")
        lines.append(f"policydesk_golden_score{{{labels}}} {value}")
    lines += ["# TYPE policydesk_golden_gate_passed gauge", f"policydesk_golden_gate_passed {int(passed_gate)}",
              "# TYPE policydesk_golden_last_run_timestamp_seconds gauge",
              f"policydesk_golden_last_run_timestamp_seconds {ran_at:.0f}"]
    return "\n".join(lines) + "\n"
