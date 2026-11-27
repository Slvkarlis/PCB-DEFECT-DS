from pcbdet.service.bom import classify, parse_bom, split_designators, verify


def test_split_designators_ranges_and_lists():
    assert split_designators("R1, R2 R5-R7") == ["R1", "R2", "R5", "R6", "R7"]
    assert split_designators("C10-C12") == ["C10", "C11", "C12"]


def test_classify_by_text_then_prefix():
    assert classify("100uF electrolytic", "C1") == "electrolytic_capacitor"
    assert classify("Condensateur 100nF", "") == "capacitor"
    assert classify("", "R12") == "resistor"
    assert classify("", "U3") == "ic"
    assert classify("LED rouge", "D2") == "led"
    assert classify("STM32F103 microcontroller", "U1") == "ic"
    assert classify("", "ZZ9") is None


def test_parse_kicad_like_semicolon_bom():
    csv = "Designator;Quantity;Comment\nR1,R2,R3;3;10k\nC1-C4;4;100nF capacitor\nU1;1;LM7805 regulator\nZZ1;1;mystery\n"
    b = parse_bom(csv)
    assert b["expected"] == {"resistor": 3, "capacitor": 4, "ic": 1}
    assert len(b["unrecognised"]) == 1


def test_quantity_inferred_from_designators_when_missing():
    b = parse_bom("Reference,Value\nR1 R2,1k\nC5,10nF\n")
    assert b["expected"] == {"resistor": 2, "capacitor": 1}


def test_verify_statuses():
    b = parse_bom("Designator,Quantity\nR1-R3,3\nC1-C2,2\nTP1,1\n")
    res = verify(b, {"resistor": 3, "capacitor": 1, "ic": 1}, supported={"resistor", "capacitor", "ic"})
    st = {r["class"]: r["status"] for r in res["rows"]}
    assert st == {"resistor": "OK", "capacitor": "manquant", "ic": "en trop", "test_point": "non vérifiable"}
    assert res["overall"] == "ÉCARTS"
