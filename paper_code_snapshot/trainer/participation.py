"""
Work-A: participation instability (client dropout after invitation).

Strategies
----------
- none: no dropout (default FedAvg / Proposed behavior)
- naive: invite S clients, each drops with prob p; aggregate survivors only
- oversample: invite ceil(|S|/(1-p)) then apply dropout
- fedpar: oversample + reliability-EMA sampling/aggregation
  (Participation-Aware Robust aggregation)
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence


def _ema(old: float, new: float, beta: float) -> float:
    return beta * old + (1.0 - beta) * new


class ParticipationMixin:
    """Mixin for FederatedAveraging / CAGANFL client selection under dropout."""

    def _init_participation(self, params: dict) -> None:
        self.client_dropout_prob = float(params.get("client_dropout_prob", 0.0))
        self.participation_strategy = str(
            params.get("participation_strategy", "none")
        ).lower()
        # none | naive | oversample | fedpar
        if self.client_dropout_prob > 0 and self.participation_strategy == "none":
            self.participation_strategy = "naive"
        self.reliability_beta = float(params.get("reliability_beta", 0.9))
        self.reliability_mix = float(params.get("reliability_mix", 0.7))
        # sampling ~ mix * reliability + (1-mix) * uniform
        of = params.get("oversample_factor", None)
        if of is None and self.client_dropout_prob > 0:
            of = 1.0 / max(1e-6, 1.0 - self.client_dropout_prob)
        self.oversample_factor = float(of) if of is not None else 1.0
        self.client_reliability: Dict[int, float] = {}
        self.invited_clients: List[int] = []
        self.last_dropout_count = 0

    def _ensure_reliability(self, available: Sequence[int]) -> None:
        for i in available:
            if i not in self.client_reliability:
                self.client_reliability[i] = 1.0

    def _base_num_sampled(self, n_available: int) -> int:
        base = int(self.num_clients * self.sampled_ratio)
        return min(max(base, 1), n_available)

    def _target_num_invited(self, n_available: int) -> int:
        base = self._base_num_sampled(n_available)
        if self.participation_strategy in ("oversample", "fedpar") and self.client_dropout_prob > 0:
            n = int(math.ceil(base * self.oversample_factor))
            return min(max(n, 1), n_available)
        return base

    def _sample_clients(self, available: List[int], k: int) -> List[int]:
        if k >= len(available):
            return list(available)
        if self.participation_strategy != "fedpar":
            return random.sample(available, k)

        self._ensure_reliability(available)
        # Mixed reliability sampling without replacement
        scores = []
        for cid in available:
            rel = max(self.client_reliability.get(cid, 1.0), 1e-3)
            scores.append(
                self.reliability_mix * rel + (1.0 - self.reliability_mix) * 1.0
            )
        chosen = []
        pool = list(available)
        pool_scores = list(scores)
        for _ in range(k):
            total = sum(pool_scores)
            r = random.random() * total
            cum = 0.0
            idx = 0
            for j, s in enumerate(pool_scores):
                cum += s
                if r <= cum:
                    idx = j
                    break
            chosen.append(pool.pop(idx))
            pool_scores.pop(idx)
        return chosen

    def _apply_dropout(self, invited: List[int]) -> List[int]:
        self.invited_clients = list(invited)
        if self.client_dropout_prob <= 0 or self.participation_strategy == "none":
            self.last_dropout_count = 0
            return list(invited)

        survivors = [
            c for c in invited if random.random() >= self.client_dropout_prob
        ]
        self.last_dropout_count = len(invited) - len(survivors)
        if not survivors:
            survivors = [random.choice(invited)]
            self.last_dropout_count = len(invited) - 1

        # Update reliability EMA for invited clients
        self._ensure_reliability(invited)
        survived = set(survivors)
        for c in invited:
            success = 1.0 if c in survived else 0.0
            self.client_reliability[c] = _ema(
                self.client_reliability[c], success, self.reliability_beta
            )
        return survivors

    def participation_client_selection(self) -> None:
        available = list(self.client_train_loader.keys())
        if not available:
            raise RuntimeError("No clients with training data after partition.")
        k = self._target_num_invited(len(available))
        invited = self._sample_clients(available, k)
        self.selected_clients = self._apply_dropout(invited)

    def participation_clients_weight(self) -> Dict[int, float]:
        """n_k weights; FedPAR multiplies by reliability then renormalizes."""
        clients_weight = {}
        total = 0.0
        for client in self.selected_clients:
            n = float(len(self.dataset["train"].indices[client]))
            if self.participation_strategy == "fedpar":
                n *= max(self.client_reliability.get(client, 1.0), 1e-3)
            clients_weight[client] = n
            total += n
        if total <= 0:
            u = 1.0 / max(len(self.selected_clients), 1)
            return {c: u for c in self.selected_clients}
        for c in clients_weight:
            clients_weight[c] = clients_weight[c] / total
        return clients_weight

    def participation_log_suffix(self) -> str:
        if self.client_dropout_prob <= 0:
            return ""
        return (
            f", drop:{self.last_dropout_count}/{len(self.invited_clients)}"
            f"(p={self.client_dropout_prob}, strat={self.participation_strategy})"
        )
