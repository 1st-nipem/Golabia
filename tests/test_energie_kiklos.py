"""Régressions liées à l'énergie des Kiklos."""

import pytest

from src.monde import Agent


def test_energy_recovery_cap_is_lifetime_and_not_reset_on_home_return():
    agent = Agent(0)
    agent.energie = 0.0

    # 375 séjours de repos consécutifs consomment le budget brut de 75 points.
    for _ in range(375):
        agent.recuperer()

    assert agent.energie_recuperee_repos == pytest.approx(75.0)
    agent.reset_a_home()
    energie_avant = agent.energie

    # Revenir au Home ne doit pas recréer le quota de récupération.
    agent.recuperer()
    assert agent.energie == pytest.approx(energie_avant - 0.03)
