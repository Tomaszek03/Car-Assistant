"""Translate extracted query criteria into a ChromaDB `where` filter."""

# The dataset uses different labels for the same class depending on the year
# (e.g. "SUV - SMALL" before 2015 and "SUV: Small" later), so every canonical
# class maps to all labels that occur in the database.
CLASS_ALIASES = {
    "COMPACT": ["COMPACT", "Compact"],
    "FULL-SIZE": ["FULL-SIZE", "Full-size"],
    "MID-SIZE": ["MID-SIZE", "Mid-size"],
    "MINICOMPACT": ["MINICOMPACT", "Minicompact"],
    "MINIVAN": ["MINIVAN", "Minivan"],
    "SUBCOMPACT": ["SUBCOMPACT", "Subcompact"],
    "TWO-SEATER": ["TWO-SEATER", "Two-seater"],
    "SPECIAL PURPOSE VEHICLE": [
        "SPECIAL PURPOSE VEHICLE", "Special purpose vehicle"
    ],
    "PICKUP TRUCK - SMALL": ["PICKUP TRUCK - SMALL", "Pickup truck: Small"],
    "PICKUP TRUCK - STANDARD": [
        "PICKUP TRUCK - STANDARD", "Pickup truck: Standard"
    ],
    "STATION WAGON - SMALL": ["STATION WAGON - SMALL", "Station wagon: Small"],
    "STATION WAGON - MID-SIZE": [
        "STATION WAGON - MID-SIZE", "Station wagon: Mid-size"
    ],
    "SUV - SMALL": ["SUV - SMALL", "SUV: Small"],
    "SUV - STANDARD": ["SUV - STANDARD", "SUV: Standard"],
    "VAN - CARGO": ["VAN - CARGO"],
    "VAN - PASSENGER": ["VAN - PASSENGER", "Van: Passenger"],
}

# Generic classes used when the user does not specify the size.
CLASS_ALIASES["SUV"] = (
    ["SUV"] + CLASS_ALIASES["SUV - SMALL"] + CLASS_ALIASES["SUV - STANDARD"]
)
CLASS_ALIASES["PICKUP TRUCK"] = (
    CLASS_ALIASES["PICKUP TRUCK - SMALL"]
    + CLASS_ALIASES["PICKUP TRUCK - STANDARD"]
)
CLASS_ALIASES["STATION WAGON"] = (
    CLASS_ALIASES["STATION WAGON - SMALL"]
    + CLASS_ALIASES["STATION WAGON - MID-SIZE"]
)
CLASS_ALIASES["VAN"] = (
    CLASS_ALIASES["VAN - CARGO"] + CLASS_ALIASES["VAN - PASSENGER"]
)


# Transmission codes present in the dataset, grouped by gearbox type.
TRANSMISSION_CODES = {
    "AUTOMATIC": [
        "A10", "A3", "A4", "A5", "A6", "A7", "A8", "A9",
        "AS10", "AS4", "AS5", "AS6", "AS7", "AS8", "AS9",
        "AV", "AV1", "AV10", "AV6", "AV7", "AV8"
    ],
    "MANUAL": ["M4", "M5", "M6", "M7"],
    "AUTOMATED_MANUAL": ["AM5", "AM6", "AM7", "AM8", "AM9"]
}


def build_where(criteria):
    """Build a ChromaDB `where` filter from extracted criteria."""

    conditions = []

    for key, value in criteria.items():
        if key == "vehicle_class":
            aliases = CLASS_ALIASES.get(value, [value])
            conditions.append({"vehicle_class": {"$in": aliases}})

        elif key == "transmission_type":
            codes = TRANSMISSION_CODES[value]
            conditions.append({"transmission": {"$in": codes}})

        else:
            conditions.append({key: value})

    if not conditions:
        return None

    if len(conditions) == 1:
        return conditions[0]

    return {"$and": conditions}
