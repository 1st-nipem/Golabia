from src.monde import Agent
from src.genetique import Genome


def test_agent_initializes_cached_local_shape_from_its_genome():
    genome = Genome.aleatoire()
    agent = Agent(1, genome=genome)

    assert agent._forme_locale == tuple(genome.points_forme(rayon=1.0))
    assert len(agent._forme_locale) == genome.nombre_sommets * 4
    assert all(len(point) == 2 for point in agent._forme_locale)
