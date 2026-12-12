from matchtracker.detection.classes import PLAYER, REFEREE
from matchtracker.tracking.tracker import RoleVotes


def test_one_wrong_guess_does_not_change_a_role():
    roles = RoleVotes()
    guesses = [REFEREE, REFEREE, PLAYER, REFEREE]
    assert [roles.vote(1, g) for g in guesses] == [REFEREE] * 4


def test_people_vote_separately():
    roles = RoleVotes()
    roles.vote(1, REFEREE)
    assert roles.vote(2, PLAYER) == PLAYER
