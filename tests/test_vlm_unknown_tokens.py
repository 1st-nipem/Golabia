from src.constantes import TOKEN_TO_ID
from src.cerveaux.vlm import _encoder_phrase_navigation, _token_id


def test_exploration_est_un_token_special_du_vocabulaire():
    assert "EXPLORATION" in TOKEN_TO_ID
    assert _token_id("EXPLORATION") == TOKEN_TO_ID["EXPLORATION"]


def test_un_token_de_navigation_inconnu_est_remplace_par_unk():
    encoded = _encoder_phrase_navigation(
        ["ALLER", "EXPLORATION_INEDITE", "HOME", "EOS"],
        max_len=6,
    )

    assert encoded == [
        TOKEN_TO_ID["ALLER"],
        TOKEN_TO_ID["UNK"],
        TOKEN_TO_ID["HOME"],
        TOKEN_TO_ID["EOS"],
        TOKEN_TO_ID["<PAD>"],
        TOKEN_TO_ID["<PAD>"],
    ]


def test_encodage_navigation_conserve_les_tokens_connus():
    encoded = _encoder_phrase_navigation(
        ["ALLER", "EXPLORATION", "HOME", "RETOUR", "EOS"],
        max_len=5,
    )

    assert encoded == [
        TOKEN_TO_ID["ALLER"],
        TOKEN_TO_ID["EXPLORATION"],
        TOKEN_TO_ID["HOME"],
        TOKEN_TO_ID["RETOUR"],
        TOKEN_TO_ID["EOS"],
    ]
