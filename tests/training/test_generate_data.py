"""train/generate_data.py: messages with blanks become labelled rows, bad ones are refused with a reason, and a build keeps the earlier rows as they are."""
import copy
import hashlib
import json
import random
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
import generate_data as M  # noqa: E402
from pipeline.validators import VALIDATORS  # noqa: E402

if not (ROOT / yaml.safe_load(M.CONFIG.read_text())["model_config"]).is_file():
    pytest.skip("needs the model's gliner_config.json (weights folder is not in git)", allow_module_level=True)

BASE = {"family": "chat", "field": "bank", "type": "chat", "author": "t", "aims": ["x"]}
msg = lambda text, id="m1", **kw: {**BASE, "id": id, "text": text, **kw}


def one_each(*args, **kw):
    """A builder that makes one row of each message."""
    b = M.Builder(*args, **kw)
    b.s = {**b.s, "copies": {}}
    return b


@pytest.fixture(scope="module")
def builder():
    return one_each(tests=[("t1", "please look at the red folder on my desk before friday noon today", ["ZX-998877"])])


def test_labels_sit_exactly_on_the_values_and_one_person_stays_one_person(builder):
    rows, refused = builder.build([msg('Hi, {person_name:a} here. {last_name:a}, {first_name:a}. Mail {email_address:a}. Same again: {person_name:a}. {"k": 1}')])
    assert not refused
    text, by = rows[0]["text"], {}
    for s, e, label in rows[0]["spans"]:
        by.setdefault(label, []).append(text[s:e])
    first, last = by["first_name"][0], by["last_name"][0]
    assert by["person_name"] == [f"{first} {last}"] * 2 and "{" + '"k": 1}' in text
    assert by["email_address"][0].split("@")[0].isascii() and "{person" not in text


def test_the_writer_can_choose_a_value_that_must_fit_the_story(builder):
    rows, _ = builder.build([msg("Pt is {age_value=64 y/o}, on {medication_dosage=5 mg twice daily}.")])
    assert [rows[0]["text"][s:e] for s, e, _ in rows[0]["spans"]] == ["64 y/o", "5 mg twice daily"]


def test_a_random_value_that_is_in_the_tests_is_drawn_again():
    m = [msg("Badge {employee_id} was handed in.")]
    row = one_each(tests=[]).build(m)[0][0]
    taken = row["text"][slice(*row["spans"][0][:2])] + "-00000000"
    b, values = one_each(tests=[]), iter([taken, "ZZ-5550001"])
    b.value = lambda eid, rng: next(values)
    b.guard = M.Guard([("t", "x", [taken])], 6, 2, 8, 3)
    rows, refused = b.build(m)
    assert not refused and "ZZ-5550001" in rows[0]["text"]


def test_same_seed_same_rows(builder):
    m = [msg("Ref {case_number}, badge {employee_id}.")]
    assert builder.build(m)[0] == one_each(tests=[]).build(m)[0]


@pytest.mark.parametrize("text, why", [
    ("My number is {no_such_entity}.", "unknown blank"),
    ("Call me on 415-555-0132 please, {person_name}.", "looks private"),
    ("Mail bob@example.com about {case_number}.", "looks private"),
    ("please look at the red folder on my desk before friday noon today {case_number}", "test"),
    ("word " * 400 + "{case_number}", "longer than"),
])
def test_a_bad_message_is_refused_with_its_reason(builder, text, why):
    rows, refused = builder.build([msg(text)])
    assert not rows and why in refused[0]["why"]


def test_a_declared_ordinary_number_is_allowed(builder):
    rows, refused = builder.build([msg("Part 88213457 is back in stock.", plain=["88213457"])])
    assert not refused and rows[0]["spans"] == []


def test_near_copies_are_refused_and_new_wording_is_kept(builder):
    a = "I called last week about my case {case_number} and nobody has got back to me yet"
    rows, refused = builder.build([msg(a), msg(a + " today", id="m2"), msg("Could someone tell me where {case_number} stands with the judge?", id="m3")])
    assert [r["id"] for r in rows] == ["m1", "m3"] and "m1" in refused[0]["why"]


def test_every_message_in_the_repo_is_accepted():
    msgs = M.load_messages()
    rows, refused = one_each(tests=[]).build(msgs)
    assert not refused and {m["id"] for m in msgs} <= {r["id"] for r in rows}
    assert {m["family"] for m in msgs} <= {"chat", "document", "short"}


def test_a_message_keeps_its_values_when_other_messages_are_added(builder):
    m = msg("SSN {ssn}, VIN {vehicle_vin}, {person_name}, {city_name}.")
    other = msg("Someone else entirely: {person_name}, {ssn}, {vehicle_vin}, {city_name}.", id="m0")
    assert builder.build([m])[0][0]["text"] == builder.build([other, m])[0][1]["text"]


def test_every_entity_can_be_written_and_fits_the_model(builder):
    assert builder.known == set(M.entity_labels())
    for eid in sorted(builder.known - {"person_name"}):
        for i in range(20):
            rng = M.random.Random(f"{eid}{i}")
            builder.vals.use(rng)
            v = builder.value(eid, rng)
            assert v == v.strip() and v and "<pool" not in v and "<fn" not in v, (eid, v)


@pytest.mark.parametrize("eid, check", [("credit_card_number", "luhn"), ("imei", "luhn")])
def test_numbers_with_a_check_digit_are_valid(builder, eid, check):
    for i in range(50):
        rng = M.random.Random(i)
        builder.vals.use(rng)
        assert VALIDATORS[check](re.sub(r"\D", "", builder.value(eid, rng)))


@pytest.fixture
def cfg(tmp_path):
    """Settings that point at a two-row earlier dataset."""
    old, files = tmp_path / "old", {}
    old.mkdir()
    for split in ("train", "dev"):
        row = {"id": f"o-{split}", "source": "kind_a" if split == "train" else "kind_b", "split": split, "text": "Hi Ann", "spans": [[3, 6, "first_name"]]}
        (old / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
        (old / f"{split}_gliner.json").write_text(json.dumps([{"tokenized_text": ["Hi", "Ann"], "ner": [[1, 1, "first name"]], "ner_negatives": ["email"]}]))
    for f in old.iterdir():
        files[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    (old / "manifest.json").write_text(json.dumps({"file_sha256": files}))
    c = copy.deepcopy(yaml.safe_load(M.CONFIG.read_text()))
    c["earlier_rows"] = {"folder": str(old), "leave_out": []}
    return c


def test_a_dataset_holds_the_messages_and_the_earlier_rows_unchanged(builder, cfg, tmp_path):
    rows, refused = builder.build([msg("Badge {employee_id} " + w, id=f"m{i}") for i, w in enumerate(["was lost", "opens the lab door", "expired on Monday morning"])])
    m = M.write_dataset(tmp_path / "new", rows, refused, cfg)
    got = [g for s in ("train", "dev") for g in json.loads((tmp_path / "new" / f"{s}_gliner.json").read_text())]
    assert sum(m["rows"].values()) == 5 == len(got) and m["rows_by_source"] == {"message": 3, "kind_a": 1, "kind_b": 1}
    assert got.count({"tokenized_text": ["Hi", "Ann"], "ner": [[1, 1, "first name"]], "ner_negatives": ["email"]}) == 2
    assert sum(any(l == M.entity_labels()["employee_id"] for *_, l in g["ner"]) for g in got) == 3
    with pytest.raises(SystemExit, match="not empty"):
        M.write_dataset(tmp_path / "new", rows, refused, cfg)


def test_earlier_rows_can_be_left_out_and_changed_files_are_refused(cfg):
    cfg["earlier_rows"]["leave_out"] = ["kind_a"]
    assert [r["id"] for r, _ in M.load_earlier(cfg)] == ["o-dev"]
    cfg["earlier_rows"]["leave_out"] = ["typo"]
    with pytest.raises(SystemExit, match="typo"):
        M.load_earlier(cfg)
    (Path(cfg["earlier_rows"]["folder"]) / "dev.jsonl").write_text("{}")
    with pytest.raises(SystemExit, match="was changed"):
        M.load_earlier(cfg)


def test_a_person_can_be_marked_female_or_male(builder):
    from faker.providers.person.en_US import Provider as P
    builder.names["locales"], keep = ["en_US"], builder.names["locales"]
    try:
        for i in range(20):
            row = builder.build([msg("My mother {first_name:mum_f} and my son {first_name:kid_m} are here, {person_name:mum_f} signed.", id=f"g{i}")])[0][0]
            mum, kid, full = [row["text"][s:e] for s, e, _ in row["spans"]]
            assert mum in P.first_names_female and kid in P.first_names_male and full.startswith(mum + " ")
    finally:
        builder.names["locales"] = keep


def test_a_file_can_give_fields_shared_by_all_its_messages(tmp_path):
    (tmp_path / "old.yaml").write_text("shared: {author: a, family: short, field: old, type: line, aims: []}\nmessages:\n- {id: o1, text: 'Case {case_number}'}\n- {id: o2, text: 'x', family: chat}\n")
    got = M.load_messages(tmp_path)
    assert [(m["id"], m["family"], m["field"]) for m in got] == [("o1", "short", "old"), ("o2", "chat", "old")]


def test_copies_make_more_rows_of_one_message_with_other_values(builder):
    rows, refused = builder.build([msg("ss# {ssn} on file", id="c", copies=3), msg("nothing private here", id="d")])
    assert not refused and [r["id"] for r in rows] == ["c", "c-2", "c-3", "d"]
    assert len({r["text"] for r in rows}) == 4 and len({r["split"] for r in rows[:3]}) == 1      # one message never sits in both train and dev


PLAIN = "<d:2>-<d:6>"
POLICE = ["missing_person_report", "wanted_person_report", "sex_offender_report", "protection_orders", "foreign_fugitives", "identity_theft_victims", "gang_terrorist_member",
          "supervised_release", "probation_record", "parole_record", "stolen_vehicle", "stolen_guns", "stolen_license_plate", "stolen_boats", "stolen_securities", "stolen_articles",
          "warrant_data", "arrest_record"]


def test_a_value_does_not_always_carry_its_own_keyword():
    """A VIN label never includes the word VIN, and record numbers also come as plain numbers; otherwise the model learns the word, not the value."""
    recipes = M._yaml(M.ROOT / "train/content/values.yaml")["entities"]
    assert set(recipes["vehicle_vin"]) == {"<fn:vin>"}
    assert not [e for e in POLICE if PLAIN not in recipes[e]]


def test_earlier_rows_are_corrected_by_the_settings():
    label, fixes = M.entity_labels(), M._yaml(M.CONFIG)["earlier_rows"]["corrections"]

    def pair(text, *vals):
        spans = [[text.index(v), text.index(v) + len(v), e] for v, e in vals]
        g = M.to_gliner(text, [(s, e, label[i]) for s, e, i in spans])
        return {"id": "x", "text": text, "spans": spans}, {**g, "ner_negatives": [label["access_token"], label["iban"]]}

    def values(r):
        return [(r["text"][s:e], i) for s, e, i in r["spans"]]
    r, g = M.correct(*pair("Car VIN-1HGCM82633A004352 of Ann", ("VIN-1HGCM82633A004352", "vehicle_vin"), ("Ann", "first_name")), fixes, label)
    assert r["text"] == "Car 1HGCM82633A004352 of Ann" and values(r) == [("1HGCM82633A004352", "vehicle_vin"), ("Ann", "first_name")]
    assert g["tokenized_text"] == ["Car", "1HGCM82633A004352", "of", "Ann"] and [x[:2] for x in g["ner"]] == [[1, 1], [3, 3]]
    r, g = M.correct(*pair("key AKIAABCDEFGHIJKLMNOP", ("AKIAABCDEFGHIJKLMNOP", "cookie_session_token")), fixes, label)
    assert values(r)[0][1] == "access_token" and g["ner"][0][2] == label["access_token"] and g["ner_negatives"] == [label["iban"]]
    r, _ = M.correct(*pair("Probation file PROB-ID-395304", ("PROB-ID-395304", "probation_record")), fixes, label)
    assert values(r) == [("395304", "probation_record")]                                        # the sentence already says what it is
    same = pair("He mentioned PROB-ID-395304 twice", ("PROB-ID-395304", "probation_record"))
    assert M.correct(*same, fixes, label) == same                                                      # nothing else says it, so the value stays


def test_dates_prices_and_countries_are_always_labelled(builder):
    found = M.unlabelled("Invoice 2023-01-01, due March 5, 2024: a latte at £5.17, 40 USD, sent from Poland to Jordan on 2024-02-03T10:14:22Z.", [])
    assert [i for *_, i in found] == ["date_general", "date_general", "financial_amount", "financial_amount", "country_name", "date_time_stamp"]
    assert M.unlabelled("Invoice 2023-01-01", [[8, 18, "clinical_date"]]) == []                              # labelled already, whatever the label
    assert M.unlabelled("Version 1.2.3, ratio 12:10, page 4 of 5, Poland Street, 50%, 10.0.0.1, model 2023-A", []) == []
    assert "always labelled" in builder.build([msg("The latte is £5.17 here", id="p")])[1][0]["why"]


def test_earlier_rows_get_their_missing_labels():
    label = M.entity_labels()
    r = {"id": "x", "text": "Ann paid $40.00 in France", "spans": [[0, 3, "nv:first_name"]]}
    g = {**M.to_gliner(r["text"], [(0, 3, "first name")]), "ner_negatives": [label["country_name"], label["iban"]]}
    r2, g2 = M.correct(r, g, [], label)
    assert [(r2["text"][s:e], i) for s, e, i in r2["spans"]] == [("Ann", "nv:first_name"), ("$40.00", "financial_amount"), ("France", "country_name")]
    assert [x[2] for x in sorted(g2["ner"])] == ["first name", label["financial_amount"], label["country_name"]] and g2["ner_negatives"] == [label["iban"]]


def test_full_messages_are_made_several_times_and_short_lines_once(builder):
    builder.s = {**builder.s, "copies": {"chat": 3}}
    rows, _ = builder.build([msg("my badge {employee_id} is gone", id="f", family="chat"), msg("Badge {employee_id}", id="s", family="short")])
    assert [r["id"] for r in rows] == ["f", "f-2", "f-3", "s"]


def test_a_row_never_says_a_value_it_holds_is_not_there():
    """Two names for one thing: the base model's own (`postcode`) and ours."""
    label, same = {"zipcode": "ZIP code or postal code", "ssn": "social security number"}, {"postcode": ["zipcode"]}
    g = {"tokenized_text": ["94103"], "ner_negatives": ["ZIP code or postal code", "social security number"]}
    assert M.truthful({**g, "ner": [[0, 0, "postcode"]]}, same, label)["ner_negatives"] == ["social security number"]
    assert M.truthful({**g, "ner": [[0, 0, "ZIP code or postal code"]], "ner_negatives": ["postcode", "email"]}, same, label)["ner_negatives"] == ["email"]
    row = {**g, "ner": []}
    assert M.truthful(row, same, label) == row


def test_the_same_meaning_names_exist():
    ids = set(M.entity_labels())
    same = yaml.safe_load(M.CONFIG.read_text())["negatives"]["same_meaning"]
    assert not {e for ours in same.values() for e in ours} - ids


def test_one_template_is_not_repeated_without_end():
    rows = [({"source": "a", "text": f"Paid on 2024-01-{d:02}", "spans": [[8, 18, "date_general"]]}, {}) for d in range(1, 9)]
    other = [({"source": "b", "text": "Paid on 2024-01-01", "spans": [[8, 18, "date_general"]]}, {})]
    assert M.limit_templates(rows + other, 3) == rows[:3] + other


def test_a_zip_code_after_a_state_is_always_labelled():
    text = "12 Oak St, Reno, NV 89501 and Troy, NY, 12180-1234, part CA 1234567"
    assert [(text[s:e], i) for s, e, i in M.unlabelled(text, [])] == [("89501", "zipcode"), ("12180-1234", "zipcode")]


@pytest.mark.parametrize("text, job, tied", [
    ("Rebecca Goulding, a certified trainer, wrote this", "trainer", True),
    ("| Amy Collins | Nurse Practitioner | x |", "Nurse Practitioner", True),
    ("He works as a machinist. The line was down", "machinist", True),
    ("I am an experienced nurse", "nurse", True),
    ("Occupation: food preparation worker", "food preparation worker", True),
    ('"jobTitle": "mail carrier"', "mail carrier", True),
    ("the position of Senior Data Analyst", "Senior Data Analyst", True),
    ("| Amy Collins | Staff Accountant | x |", "Staff Accountant", True),
    ("The patient, a hairdresser, felt well", "hairdresser", True),
    ("The applicant is a white welder", "welder", True),
    ('{"JOB":"mechanic"}', "mechanic", True),
    ("The landlord, occupation: [analyst], pays", "analyst", True),
    ("Channel,job title,Reference\n778,teacher,#39", "teacher", True),
    ("David, a 49 year old plumber with a degree", "plumber", True),
    ("excited to have you join us as a chef.", "chef", True),
    ("Technical staff", "Technical staff", False),
    ("A customer service representative logged in", "customer service representative", False),
    ("The electrician will come on Monday", "electrician", False),
    ("Supervisor's Signature: ____", "Supervisor", False),
    ("Dear Hiring Manager, I am writing", "Hiring Manager", False),
    ("Ann Lee left.\nPlease contact our retail salesperson", "retail salesperson", False),
    ("Policyholder: Ann Lee", "Policyholder", False),
    ("Employment Application for Ann Lee", "Employment Application", False),
])
def test_a_job_word_counts_only_when_it_is_tied_to_a_person(text, job, tied):
    names = [(text.index(n), text.index(n) + len(n)) for n in ("Rebecca Goulding", "Amy Collins", "Ann Lee") if n in text]
    assert M.job_of_a_person(text, text.index(job), text.index(job) + len(job), names) is tied


def test_earlier_rows_lose_general_job_words_and_say_so():
    label, text = M.entity_labels(), "The electrician met Ann. Bob is a plumber."
    spans = [[4, 15, "occupation_title"], [20, 23, "nv:first_name"], [25, 28, "first_name"], [34, 41, "occupation_title"]]
    g = {**M.to_gliner(text, [(s, e, "occupation" if "occ" in i else "first name") for s, e, i in spans]), "ner_negatives": ["iban"]}
    r2, g2 = M.correct({"id": "x", "text": text, "spans": spans}, g, [], label)
    assert [text[s:e] for s, e, i in r2["spans"] if i == "occupation_title"] == ["plumber"] and len(g2["ner"]) == 3 and g2["ner_negatives"] == ["iban"]      # one job is still there, so "no job here" would be wrong
    text = "The electrician came late."
    g = {**M.to_gliner(text, [(4, 15, "occupation")]), "ner_negatives": ["iban"]}
    r2, g2 = M.correct({"id": "x", "text": text, "spans": [[4, 15, "occupation_title"]]}, g, [], label)
    assert r2["spans"] == [] and g2["ner"] == [] and g2["ner_negatives"] == [*sorted(["occupation", label["occupation_title"]]), "iban"]


def test_dates_prices_and_country_codes_in_files_are_always_labelled():
    found = lambda t: [(t[s:e], i) for s, e, i in M.unlabelled(t, [])]
    assert found("T1|20220315|x :62F:/2021-05-01/") == [("20220315", "date_general"), ("2021-05-01", "date_general")]
    assert found('"amount": "59.90", price=140.05') == [("59.90", "financial_amount"), ("140.05", "financial_amount")]
    assert found("a bank in New York, US (sender)") == [("US", "country_name")]
    assert found("CONTACT US today, version 59.90, case ARR-2021-05-01, http://x.org/tax/2013-01-31, id 120220315, US-based") == []


def test_a_message_can_name_what_is_not_in_it(cfg, tmp_path):
    rows, refused = one_each([], cfg).build([msg("ask your pharmacist first", id="n", not_here=["occupation_title"])])
    assert not refused
    M.write_dataset(tmp_path / "new", rows, [], cfg)
    records = [g for s in ("train", "dev") for g in json.loads((tmp_path / "new" / f"{s}_gliner.json").read_text())]
    assert any("pharmacist" in g["tokenized_text"] and M.entity_labels()["occupation_title"] in g["ner_negatives"] for g in records)


def test_a_corrected_row_stays_inside_the_models_label_limit(cfg):
    old, most = Path(cfg["earlier_rows"]["folder"]), M.model_limits(cfg)["max_types"]
    row = {"id": "o-dev", "source": "kind_b", "split": "dev", "text": "The electrician met Ann", "spans": [[4, 15, "occupation_title"], [20, 23, "first_name"]]}
    g = {**M.to_gliner(row["text"], [(4, 15, "occupation"), (20, 23, "first name")]), "ner_negatives": [f"label {n}" for n in range(most - 2)]}
    (old / "dev.jsonl").write_text(json.dumps(row) + "\n")
    (old / "dev_gliner.json").write_text(json.dumps([g]))
    (old / "manifest.json").write_text(json.dumps({"file_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in old.iterdir() if f.name != "manifest.json"}}))
    got = next(g for r, g in M.load_earlier(cfg) if r["id"] == "o-dev")
    assert len({x for *_, x in got["ner"]} | set(got["ner_negatives"])) == most and M.entity_labels()["occupation_title"] in got["ner_negatives"]


def test_only_fully_labelled_sources_are_asked_many_kinds():
    label, rng = M.entity_labels(), random.Random(1)
    cfg = {"same": [["cookie_session_token", "access_token"]], "max_per_row": 6, "fully_labelled": ["single"], "same_meaning": {}}
    g = {"tokenized_text": ["key", "abc"], "ner": [[1, 1, label["access_token"]]], "ner_negatives": [label["religion"]]}
    full, part = (M.more_kinds({"source": s}, g, cfg, label, 25, rng)["ner_negatives"] for s in ("single", "longdoc"))
    assert part == [label["religion"]]                          # a value there may have no label, so nothing new is called absent
    assert len(full) == len(set(full)) == 24 and full[0] == label["religion"]
    assert not {label["access_token"], label["cookie_session_token"]} & set(full)


def test_a_label_that_the_words_before_it_contradict_is_corrected():
    label = M.entity_labels()
    fixes = [{"entities": ["phone_number"], "match": ".", "after": r"(?i)\bfax(?: number)?(?: is)?[:\s]*$", "becomes": "fax_number"}]

    def fixed(text, value):
        s = text.index(value)
        r = {"id": "x", "text": text, "spans": [[s, s + len(value), "phone_number"]]}
        g = {**M.to_gliner(text, [(s, s + len(value), label["phone_number"])]), "ner_negatives": [label["fax_number"]]}
        return M.correct(r, g, fixes, label)
    r, g = fixed("Fax Number: 329-825-5390 today", "329-825-5390")
    assert r["spans"][0][2] == "fax_number" and g["ner"][0][2] == label["fax_number"] and label["fax_number"] not in g["ner_negatives"]
    r, _ = fixed("Phone: 329-825-5390 today", "329-825-5390")
    assert r["spans"][0][2] == "phone_number"
