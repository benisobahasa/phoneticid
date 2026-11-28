from phoneticid.articulatory import ALL, hierarchy, normalize_phone


def test_basic_classes():
    assert hierarchy("s") == ("C", "C:fricative", "C:fricative:voiceless:coronal")
    assert hierarchy("b")[2] == "C:plosive:voiced:labial"
    assert hierarchy("i")[2] == "V:high:front:unrounded"


def test_normalisation_variants():
    assert normalize_phone("ˈa") == "a"
    assert normalize_phone("ʃː") == "ʃ"
    assert normalize_phone("AH0") == "ʌ"
    assert normalize_phone("t͡ʃ") == "tʃ"
    assert normalize_phone("aɪ") == "a"           # diphthong -> onset
    assert normalize_phone("ç") == "ç"            # precomposed symbol must survive
    assert normalize_phone("ɛ̃") == "ɛ"           # nasalisation diacritic stripped


def test_silence_and_unknown():
    for p in ("sil", "", "spn", "<eps>", "???"):
        assert hierarchy(p) is None
    assert hierarchy(ALL) == (ALL, ALL, ALL)


def test_cross_language_class_sharing():
    # English /ʃ/ and German /ʃ/ and Indonesian /s/-like coronal fricatives share the mid class
    assert hierarchy("ʃ")[1] == hierarchy("s")[1] == "C:fricative"
