from documind import DocuMind, recall_at_k
DOCS = [("handbook.md", "Refunds are issued within 14 days of approval.\n\nShipping takes 3 to 5 business days."),
        ("policy.md", "Employees get 20 days of annual leave.\n\nRemote work is allowed two days a week.")]
def test_citation_points_to_right_passage():
    r = DocuMind(DOCS).answer("How long do refunds take?")
    assert r["citations"][0] == "handbook.md#p1" and "14 days" in r["answer"]
def test_recall_at_5():
    e = DocuMind(DOCS)
    labelled = [("refund timeline", "handbook.md#p1"), ("annual leave days", "policy.md#p1"),
                ("remote work days", "policy.md#p2")]
    assert recall_at_k(e, labelled, k=5) == 1.0
def test_no_match_is_honest():
    assert DocuMind(DOCS).answer("quantum chromodynamics lattice")["citations"] == []
