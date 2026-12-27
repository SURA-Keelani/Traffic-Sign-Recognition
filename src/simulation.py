"""Text-only educational response concepts; never commands a vehicle."""
RESPONSES = {
    14: "Stop sign scenario",
    13: "Yield scenario",
    33: "Right-turn sign scenario",
    34: "Left-turn sign scenario",
    35: "Straight-ahead sign scenario",
    17: "No-entry scenario",
}


def describe(result):
    if not result["accepted"]:
        return "Uncertain classification — no simulated response"
    return RESPONSES.get(result["top3"][0]["class_id"],
                         "Sign recognized — no simulated response configured")
