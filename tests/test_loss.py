import unittest

import torch

from train import balanced_prompt_shards, jsd_loss


class JSDTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.student = torch.randn(7, 13, requires_grad=True)
        self.teacher = torch.randn(7, 13)

    def test_all_objectives_have_finite_gradients(self):
        for beta in (0.0, 0.5, 1.0):
            student = self.student.detach().clone().requires_grad_(True)
            loss = jsd_loss(
                student, self.teacher, beta, 0.05, 1.1).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(student.grad).all())

    def test_identical_distributions_have_zero_loss(self):
        loss = jsd_loss(self.teacher, self.teacher, 0.0, None, 1.1)
        torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-6, rtol=0)


class PromptShardingTest(unittest.TestCase):
    def test_shards_preserve_order_and_balance_weighted_load(self):
        prompts = ["a", "bbbbbbbb", "cc", "dddddd", "eee"]
        weights = [1, 8, 2, 6, 3]
        shards = balanced_prompt_shards(prompts, n_shards=2, weights=weights)

        flattened = [index for shard in shards for index, _ in shard]
        self.assertCountEqual(flattened, range(len(prompts)))
        self.assertEqual(
            [prompt for shard in shards for _, prompt in shard],
            [prompts[index] for shard in shards for index, _ in shard],
        )
        loads = [sum(weights[index] for index, _ in shard) for shard in shards]
        self.assertLessEqual(max(loads) - min(loads), 2)

    def test_empty_input_has_no_shards(self):
        self.assertEqual(balanced_prompt_shards([], n_shards=4), [])


if __name__ == "__main__":
    unittest.main()
