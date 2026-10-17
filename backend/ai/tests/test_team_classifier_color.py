import numpy as np

from src.teams.team_classifier_color import TeamClassifierColor

WHITE, NAVY, GREEN = (235, 235, 235), (90, 40, 30), (120, 200, 80)  # BGR


def make_crops(color, n, seed):
    rng = np.random.default_rng(seed)
    crops = []
    for _ in range(n):
        noise = rng.integers(-12, 13, size=(96, 48, 3))
        crops.append(np.clip(np.array(color) + noise, 1, 255).astype(np.uint8))
    return crops


def test_two_groups_orders_teams_by_brightness():
    crops = make_crops(NAVY, 20, 0) + make_crops(WHITE, 20, 1)
    classifier = TeamClassifierColor()
    classifier.fit(crops)

    teams, _ = classifier.predict_with_confidence(crops)

    assert set(teams[:20]) == {1}  # escuro
    assert set(teams[20:]) == {0}  # claro


def test_third_group_is_discarded_as_non_team():
    # Árbitros entram como jogador: terceira cor, em menor número
    crops = make_crops(WHITE, 30, 0) + make_crops(NAVY, 28, 1) + make_crops(GREEN, 9, 2)
    classifier = TeamClassifierColor(n_groups=3)
    classifier.fit(crops)

    teams, _ = classifier.predict_with_confidence(crops)

    assert set(teams[:30]) == {0}
    assert set(teams[30:58]) == {1}
    assert set(teams[58:]) == {-1}
    assert classifier.n_clusters == 2  # o resto do pipeline continua vendo 2 times


def test_without_third_group_referees_break_the_split():
    # Documenta o defeito que n_groups=3 corrige: com 2 grupos, as cores dos times se misturam
    crops = make_crops(WHITE, 30, 0) + make_crops(NAVY, 28, 1) + make_crops(GREEN, 9, 2)
    classifier = TeamClassifierColor()
    classifier.fit(crops)

    teams, _ = classifier.predict_with_confidence(crops)

    assert -1 not in teams
    assert len({tuple(sorted(set(teams[:30]))), tuple(sorted(set(teams[30:58]))), tuple(sorted(set(teams[58:])))}) < 3
