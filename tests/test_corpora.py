"""Small fixtures for the optional external corpus formats."""

from funcorg.materials import arithmetic, bigtom, envent, language


def test_arithmetic_reconstructs_published_counts():
    groups = arithmetic()
    assert groups == arithmetic()
    assert len(groups["hard"]) == len(groups["easy"]) == 100
    assert len(set(groups["easy"])) == 89
    assert groups["hard"][0] == "Question: Solve 151 + 192?\nAnswer: 343"


def test_language_csv(tmp_path):
    (tmp_path / "langloc_fmri_demo.csv").write_text("id,w1,w2,type\n1,Birds,sing,S\n2,Bla,xup,N\n")
    assert language(tmp_path) == {"sentences": ["birds sing"], "nonwords": ["bla xup"]}


def test_bigtom_stories(tmp_path):
    for name in ("false_belief", "true_belief"):
        directory = tmp_path / f"0_forward_belief_{name}"
        directory.mkdir()
        (directory / "stories.csv").write_text(
            f'story;question;answer\n"She goes; he stays";Where?;{name}\n'
        )
    assert bigtom(tmp_path)["true_belief"] == [
        "She goes; he stays\nQuestion: Where?\nAnswer: true_belief"
    ]


def test_envent_csv(tmp_path):
    path = tmp_path / "enVent_gen_Data.csv"
    path.write_text("hidden_emo_text,emotion\nI won,joy\nI won,joy\n")
    groups = envent(path)
    assert len(groups["emotion"]) == len(groups["first_word"]) == 1
    assert groups["emotion"] != groups["first_word"]
