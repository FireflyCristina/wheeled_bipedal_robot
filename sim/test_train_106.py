"""Exercise selection, serialized recovery and STOP handling independently of the solver."""

from unittest import TestCase
from unittest.mock import patch
import tempfile
from pathlib import Path
import contextlib
import io
import json
import torch
import train_106 as t


class Lifecycle(TestCase):
    def test_pause_resume_early_stop(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(
            io.StringIO()
        ):
            root = Path(tmp) / "run"

            def update(net, *args):
                net.actor[0].weight.sum().backward()
                return {"loss": 1.0}

            scores = iter([0.1, 0.2, 0.2, 0.19, 0.18, 0.2, 0.1])

            def evaluate(*args):
                return dict(
                    validation_return=next(scores), falls=0, short={}, hold106={}
                )

            def run(resume):
                t.train(
                    root=root, device="cpu", resume=resume, steps=150 if resume else 100
                )

            def load(name):
                return torch.load(
                    root / (name + ".pt"), map_location="cpu", weights_only=True
                )

            with patch.object(t, "rollout", side_effect=update), patch.object(
                t, "evaluate", side_effect=evaluate
            ) as mock:

                def first(net, seed, *args):
                    if seed == 104069 + 17:
                        raise InterruptedError
                    return update(net)

                with patch.object(t, "rollout", side_effect=first):
                    run(False)
                self.assertEqual(
                    (load("latest")["step"], load("latest")["stale"]), (16, 2)
                )
                (root / "STOP").touch()
                run(True)
                self.assertEqual(load("latest")["step"], 16)
                (root / "STOP").unlink()
                with self.assertRaises(ValueError):
                    t.train(root=root, device="cpu", resume=True, steps=150, patience=6)
                run(True)
                self.assertEqual(load("latest")["config"]["steps"], 150)
                self.assertEqual(
                    json.loads((root / "recipe.json").read_text())["steps"], 150
                )
                self.assertEqual(
                    (load("latest")["step"], load("latest")["stale"]), (30, 5)
                )
                self.assertEqual(load("best")["step"], 5)
                self.assertEqual(load("latest")["best"], {"step": 5, "score": 0.2})
                torch.testing.assert_close(
                    load("best")["model"], load("step005")["model"]
                )
                run(True)
                self.assertEqual(mock.call_count, 7)
                rows = [
                    json.loads(line)
                    for line in (root / "training.jsonl").read_text().splitlines()
                ]
                self.assertEqual(
                    [r["step"] for r in rows if "validation_return" in r],
                    list(range(0, 31, 5)),
                )
                self.assertEqual([r["step"] for r in rows], list(range(31)))

    def test_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            from train_104 import initial

            net = initial()
            result = t.hold106(net.state_dict(), Path(tmp) / "STOP")
            self.assertTrue(result["complete"], result)
            self.assertEqual(len(result["pitch_dps_15_19"]), 5)
