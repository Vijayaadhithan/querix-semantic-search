import pytest

from tenants.gainr.boosts import match_boosts, promote, scoring_documents

ROWS = [
    {
        "id": 10,
        "title": "Volkswagen Tiguan Car for Daily Rent",
        "subcategory_name": "Car",
        "city_name": "Chennai",
    },
    {
        "id": 11,
        "title": "Wedding and Pre Wedding Photographer",
        "subcategory_name": "Photographer",
        "city_name": "Coimbatore",
    },
    {
        "id": 12,
        "title": "Ashok Leyland Dost Mini Truck",
        "subcategory_name": "Mini Truck",
        "city_name": "Coimbatore",
    },
    {"id": 13, "title": "Bike Cargo Rider", "subcategory_name": "Bike Cargo Rider"},
    {
        "id": 14,
        "title": "Male Massage Therapist",
        "subcategory_name": "Massage Therapist",
        "rental_fee": 500,
    },
    {
        "id": 15,
        "title": "Ayurvedic Massage Therapist",
        "subcategory_name": "Massage Therapist",
        "rental_fee": 300,
    },
]


def matched(query, **plan):
    return match_boosts(
        ROWS,
        query,
        plan,
        {},
        {"camara": "camera"},
        {"subcategory_name": {"bike": 1, "car": 2}},
    )


@pytest.mark.parametrize(
    "query,expected",
    [
        ("I need a car for rent", ["10"]),
        ("Volkswagen Tiguan Chennai", ["10"]),
        ("kalyanathuku photographer", ["11"]),
        ("wedding photographer in Coimbatore", ["11"]),
        ("Toyota Innova car", []),
        ("Innova car", []),
        ("Bike rental Chennai", []),
        ("Chennai", []),
        ("car painting", []),
        ("male massage therapist", ["14"]),
    ],
)
def test_only_relevant_campaigns_can_lead(query, expected):
    result = {"product_ids": [1, "10", 2, 11, 13]}
    assert promote(matched(query), result, None, 5) == expected
    assert len({str(i) for i in result["product_ids"]}) == 5
    if not expected:
        assert result["product_ids"] == [1, "10", 2, 11, 13]


@pytest.mark.parametrize(
    "query,plan,boost_id",
    [
        ("I need a mini truck to shift furniture", {}, "12"),
        ("திருமண புகைப்படக்காரர்", {"keyword_query": "wedding photographer"}, "11"),
    ],
)
def test_semantic_matches_need_a_competitive_score(query, plan, boost_id):
    matches = matched(query, **plan)
    assert boost_id in scoring_documents(matches)
    result = {"product_ids": [20, 21, 22], "best_score": 1.0}
    assert not promote(matches, result, None, 3)
    result["supplemental_scores"] = {boost_id: 0.20}
    assert not promote(matches, result, None, 3)
    result["supplemental_scores"] = {boost_id: 0.85}
    assert promote(matches, result, None, 3) == [boost_id]
    assert result["product_ids"] == [boost_id, "20", "21"]


def test_body_pain_policy_still_filters_boosted_massage_listings():
    assert not matched("massage therapist", route_reason="gainr_body_pain")


def test_multiple_matches_keep_price_or_relevance_order():
    matches = matched("massage therapist")
    result = {
        "product_ids": [1, 15, "14", 2],
        "supplemental_scores": {"14": 0.94, "15": 0.8},
    }
    assert promote(matches, result, None, 20) == ["14", "15"]
    assert promote(matches, result, "price_asc", 20) == ["15", "14"]
    assert result["product_ids"] == ["15", "14", "1", "2"]
