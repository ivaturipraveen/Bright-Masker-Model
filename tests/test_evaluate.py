from train.evaluate import score


def test_score_counts_labels_leaks_and_ignored_text():
    text = "Ann Lee, 4111, maybe Bob, Rome"
    row = {"text": text, "ignore": [{"start": 21, "end": 24}],
           "spans": [{"start": 0, "end": 7, "ids": ["person_name"]}, {"start": 9, "end": 13, "ids": ["card_last4"]}, {"start": 26, "end": 30, "ids": ["city_name"]}]}
    r = score([row], [[(0, 7, "person_name"), (9, 13, "card_pin"), (21, 24, "person_name")]])
    assert (r["label"]["tp"], r["label"]["fp"], r["label"]["fn"]) == (1, 1, 2)      # wrong label = one false find and one miss; Bob is ignored
    assert r["masked"] == 0.667                                                    # 4111 is hidden although its label is wrong; Rome is visible
