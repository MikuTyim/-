"""Experiment-only timing summaries; no localization decisions or waiting."""
import math

from src.vision.player_localization_core import StageTimings


class LabTimings(StageTimings):
    def grouped_summary(self):
        # All groups use the SAME recent-frame window, not 240 frames per group.
        with self.lock:
            samples = list(self.samples)
        total = len(samples)
        result = {}
        for name, selected in (
            ('all', samples),
            ('with_flow', [s for s in samples if 'background_flow' in s]),
            ('without_flow', [s for s in samples if 'background_flow' not in s]),
        ):
            metrics = {}
            for key in ('localization_total', 'player_matching', 'background_flow', 'camera_prior'):
                values = sorted(s[key] for s in selected if key in s)
                if values:
                    metrics[key] = dict(mean_ms=sum(values)/len(values),
                        p95_ms=values[math.ceil(len(values)*.95)-1], count=len(values))
            result[name] = dict(count=len(selected), share=len(selected)/total if total else 0.,
                                metrics=metrics)
        return result
