import unittest

import torch

from train import jsd_loss, topk_with_tail_log_probs


class TopKDistillationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.student = torch.randn(7, 13, requires_grad=True)
        self.teacher = torch.randn(7, 13)

    def test_projected_distributions_are_normalized(self):
        student, teacher = topk_with_tail_log_probs(
            self.student, self.teacher, k=4, temperature=1.1)
        self.assertEqual(student.shape, (7, 5))
        self.assertEqual(teacher.shape, (7, 5))
        torch.testing.assert_close(student.exp().sum(-1), torch.ones(7))
        torch.testing.assert_close(teacher.exp().sum(-1), torch.ones(7))

    def test_tail_is_exact_probability_mass(self):
        student, teacher = topk_with_tail_log_probs(
            self.student, self.teacher, k=4, temperature=1.1)
        top_idx = torch.topk(self.teacher / 1.1, 4, dim=-1).indices
        student_full = torch.softmax(self.student / 1.1, dim=-1)
        teacher_full = torch.softmax(self.teacher / 1.1, dim=-1)
        expected_student_tail = 1 - student_full.gather(-1, top_idx).sum(-1)
        expected_teacher_tail = 1 - teacher_full.gather(-1, top_idx).sum(-1)
        torch.testing.assert_close(student[:, -1].exp(), expected_student_tail)
        torch.testing.assert_close(teacher[:, -1].exp(), expected_teacher_tail)

    def test_full_vocab_modes_match(self):
        full = jsd_loss(self.student, self.teacher, 0.0, None, 1.1)
        zero = jsd_loss(self.student, self.teacher, 0.0, None, 1.1, top_k=0)
        oversized = jsd_loss(self.student, self.teacher, 0.0, None, 1.1, top_k=13)
        torch.testing.assert_close(zero, full)
        torch.testing.assert_close(oversized, full)

    def test_topk_forward_kl_matches_manual_coarse_graining(self):
        student, teacher = topk_with_tail_log_probs(
            self.student, self.teacher, k=4, temperature=1.1)
        expected = (teacher.exp() * (teacher - student)).sum(-1)
        actual = jsd_loss(
            self.student, self.teacher, 0.0, None, 1.1, top_k=4)
        torch.testing.assert_close(actual, expected)

    def test_all_objectives_have_finite_gradients(self):
        for beta in (0.0, 0.5, 1.0):
            student = self.student.detach().clone().requires_grad_(True)
            loss = jsd_loss(
                student, self.teacher, beta, 0.05, 1.1, top_k=4).mean()
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(student.grad).all())

    def test_identical_distributions_have_zero_loss(self):
        for k in (0, 1, 4, 12):
            loss = jsd_loss(
                self.teacher, self.teacher, 0.0, None, 1.1, top_k=k)
            torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
