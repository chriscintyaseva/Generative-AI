
def recommend_memory_strategy(
    expected_turns_per_session: int,
    sessions_per_user: int,
    needs_entity_tracking: bool,
    privacy_sensitive: bool
) -> dict:
    """
    Menentukan strategi memory berdasarkan kebutuhan sistem.
    """

    if expected_turns_per_session < 0:
        raise ValueError("Jumlah turns tidak boleh negatif.")

    if sessions_per_user < 1:
        raise ValueError("Jumlah sessions minimal 1.")

    recommendations = []

    if expected_turns_per_session <= 20:
        primary = "WindowMemory"
        reason = (
            "Short sessions fit within a limited window; "
            "this is the simplest approach."
        )

    elif expected_turns_per_session <= 100:
        primary = "SummaryMemory"
        reason = (
            "Medium sessions benefit from compression "
            "of older conversation history."
        )

    else:
        primary = "VectorMemory"
        reason = (
            "Long sessions benefit from retrieving "
            "relevant historical conversations."
        )

    recommendations.append({
        "strategy": primary,
        "reason": reason
    })

    if needs_entity_tracking:
        recommendations.append({
            "strategy": "EntityMemory (add-on)",
            "reason": (
                "Tracks structured facts about people, "
                "products, and concepts."
            )
        })

    if sessions_per_user > 1:
        recommendations.append({
            "strategy": "PersistentSession (SQLite)",
            "reason": (
                "Stores conversation history across "
                "multiple sessions."
            )
        })

    if privacy_sensitive:
        recommendations.append({
            "note": (
                "Use local storage such as SQLite "
                "and local ChromaDB. Avoid hosted "
                "storage for sensitive conversation data."
            )
        })

    return {
        "primary": primary,
        "all_strategies": recommendations,
        "session_turns": expected_turns_per_session,
        "multi_session": sessions_per_user > 1
    }


# ==========================================
# TESTING
# ==========================================

examples = [
    (8, 1, False, False),
    (50, 5, True, False),
    (500, 20, True, True)
]

for turns, sessions, entities, private in examples:

    result = recommend_memory_strategy(
        expected_turns_per_session=turns,
        sessions_per_user=sessions,
        needs_entity_tracking=entities,
        privacy_sensitive=private
    )

    print("=" * 60)

    print(
        f"Turns={turns}, "
        f"Sessions={sessions}, "
        f"Entities={entities}, "
        f"Private={private}"
    )

    print(f"Primary: {result['primary']}")

    for strategy in result["all_strategies"]:
        if "strategy" in strategy:
            print(
                f"+ {strategy['strategy']}: "
                f"{strategy['reason']}"
            )

        if "note" in strategy:
            print(f"Note: {strategy['note']}")

    print()
