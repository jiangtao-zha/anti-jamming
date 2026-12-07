import csv
import gzip
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from scripts.benchmark_ticket_routing import CORRECT_DESK
from scripts.chapter4 import baseline, observation_objective as study, run
from scripts.chapter4.missing import Scenario


class TestActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(7, 5)
        with torch.no_grad():
            self.head.weight.copy_(torch.eye(5, 7).roll(2, dims=1))
            self.head.weight[:, 0] = torch.arange(5, dtype=torch.float32)
            self.head.bias.zero_()

    def forward(self, feature):
        return torch.distributions.Categorical(logits=self.head(feature)), None, None


class ObservationObjectiveTests(unittest.TestCase):
    def test_redaction_keeps_truth_only_as_training_supervision(self):
        categories = np.array([[2, 0, 1], [3, 4, 0]])
        masks = np.array([np.zeros_like(categories, dtype=bool),
                          [[True, False, True], [False, True, False]],
                          [[False, True, False], [True, False, True]]])
        partial, actions = study.masked_decision_data(categories, masks, hide_category=False)
        complete, hidden_actions = study.masked_decision_data(categories, masks, hide_category=True)
        expected = np.concatenate([categories[m] for m in masks[1:]])
        torch.testing.assert_close(partial, baseline.category_codes(expected))
        torch.testing.assert_close(complete, torch.zeros_like(partial))
        torch.testing.assert_close(actions, torch.from_numpy(CORRECT_DESK[expected]))
        torch.testing.assert_close(actions, hidden_actions)

    def test_classification_loss_only_passes_gradient_to_the_features(self):
        actor = TestActor().eval().requires_grad_(False)
        cats = np.array([[1, 3]])
        masks = np.array([[[False, False]], [[True, True]]])
        objective = study.classification_loss(actor, cats, masks, hide_category=True)
        features = torch.zeros((2, 2), requires_grad=True)
        objective(features, slice(None)).backward()
        self.assertGreater(features.grad.abs().sum().item(), 0)
        self.assertTrue(all(param.grad is None for param in actor.parameters()))

    def test_actual_complete_evaluator_ignores_current_hidden_category(self):
        agent = SimpleNamespace(actor=TestActor().eval().requires_grad_(False))
        prototypes = np.arange(10, dtype=np.float32).reshape(5, 2)
        masks = np.array([[[True, False]]], dtype=bool)
        scenario = Scenario("random", 0.5)
        with tempfile.TemporaryDirectory() as temporary, patch.object(run, "SCENARIOS", (scenario,)):
            choices = {}
            for hide in (True, False):
                for hidden in (1, 4):
                    folder = Path(temporary) / f"{hide}-{hidden}"
                    folder.mkdir()
                    run.evaluate(agent, prototypes, np.array([[hidden, 0]]), masks, {}, 1, folder,
                                 variants=(), hide_category=hide)
                    with gzip.open(folder / "test_steps.csv.gz", "rt") as handle:
                        choices[hide, hidden] = next(csv.DictReader(handle))["zero_choice"]
        self.assertEqual(choices[True, 1], choices[True, 4])
        self.assertNotEqual(choices[False, 1], choices[False, 4])


if __name__ == "__main__":
    unittest.main()
