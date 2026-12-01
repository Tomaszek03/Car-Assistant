"""Rule-based extraction of search criteria from a user question."""

import re


NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10
}

NUMBER_PATTERN = r"\d+|" + "|".join(NUMBER_WORDS)

YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")


def parse_number(text):
    text = text.lower()
    return int(text) if text.isdigit() else NUMBER_WORDS[text]


class QueryExtractor:

    # Checked in order, so more specific phrases come first.
    VEHICLE_CLASSES = [
        (r"small suv", "SUV - SMALL"),
        (r"standard suv", "SUV - STANDARD"),
        (r"suv", "SUV"),
        (r"small pickup", "PICKUP TRUCK - SMALL"),
        (r"standard pickup", "PICKUP TRUCK - STANDARD"),
        (r"pickup", "PICKUP TRUCK"),
        (r"small (?:station )?wagon", "STATION WAGON - SMALL"),
        (r"mid[- ]?size (?:station )?wagon", "STATION WAGON - MID-SIZE"),
        (r"(?:station )?wagon", "STATION WAGON"),
        (r"cargo van", "VAN - CARGO"),
        (r"passenger van", "VAN - PASSENGER"),
        (r"minivan", "MINIVAN"),
        (r"van", "VAN"),
        (r"minicompact", "MINICOMPACT"),
        (r"subcompact", "SUBCOMPACT"),
        (r"compact", "COMPACT"),
        (r"mid[- ]?size", "MID-SIZE"),
        (r"full[- ]?size", "FULL-SIZE"),
        (r"two[- ]?seater", "TWO-SEATER"),
    ]

    LIMIT_WORDS = r"(?:under|below|less than|lower than|at most|max(?:imum)?)"

    def extract(self, question):
        """Extract metadata criteria used to filter recommendation queries."""

        text = question.lower()
        criteria = {}

        year_match = YEAR_PATTERN.search(text)
        if year_match:
            criteria["year"] = int(year_match.group())

        for pattern, vehicle_class in self.VEHICLE_CLASSES:
            if re.search(rf"\b{pattern}s?\b", text):
                criteria["vehicle_class"] = vehicle_class
                break

        engine_match = re.search(
            r"\b(\d+(?:\.\d+)?)\s*l\b(?!\s*/\s*100)", text
        )
        if engine_match:
            criteria["engine_size_l"] = float(engine_match.group(1))

        cylinder_match = re.search(
            rf"\b({NUMBER_PATTERN})[ -]?cylinder", text
        )
        if cylinder_match:
            criteria["cylinders"] = parse_number(cylinder_match.group(1))

        consumption_match = re.search(
            rf"{self.LIMIT_WORDS}\s*(\d+(?:\.\d+)?)\s*l\s*/\s*100\s*km", text
        )
        if consumption_match:
            criteria["combined_l_100km"] = {
                "$lt": float(consumption_match.group(1))
            }

        emissions_match = re.search(
            rf"{self.LIMIT_WORDS}\s*(\d+(?:\.\d+)?)\s*g\s*/\s*km", text
        )
        if emissions_match:
            criteria["emissions_g_km"] = {
                "$lt": float(emissions_match.group(1))
            }

        if re.search(r"\bmanual\b", text):
            criteria["transmission_type"] = "MANUAL"
        elif re.search(r"\bautomatic\b", text):
            criteria["transmission_type"] = "AUTOMATIC"

        return criteria

    def extract_comparison(self, question):
        """
        Detect a comparison of vehicles and split it into vehicle mentions.

        Every vehicle mention is expected to start with a model year
        (e.g. "a 2005 Ford F-150 4.2 automatic"). The text between two
        years describes one vehicle. Returns None for non-comparisons.
        """

        years = list(YEAR_PATTERN.finditer(question))

        is_comparison = re.search(
            r"\b(?:or|vs\.?|versus|compare[ds]?|comparison|than)\b",
            question,
            re.IGNORECASE
        )

        if len(years) < 2 or not is_comparison:
            return None

        vehicles = []

        for index, year_match in enumerate(years):
            end = (
                years[index + 1].start()
                if index + 1 < len(years)
                else len(question)
            )

            vehicles.append({
                "year": int(year_match.group()),
                "text": self.clean_vehicle_text(question[year_match.start():end])
            })

        return {
            "vehicles": vehicles,
            "metrics": self.extract_comparison_metrics(question)
        }

    @staticmethod
    def clean_vehicle_text(text):
        """Remove connectors such as 'or a', 'and the', '?' from the end."""

        trailing = re.compile(
            r"(?:[\s,;:?!.]+|\s+(?:or|and|vs|versus|with|to|a|an|the))$",
            re.IGNORECASE
        )

        previous = None
        while previous != text:
            previous = text
            text = trailing.sub("", text)

        return text.strip()

    @staticmethod
    def extract_comparison_metrics(question):
        """Return the metrics to compare; both when none is mentioned."""

        text = question.lower()
        metrics = []

        if re.search(r"fuel|consumption|l/100|mpg|efficient|economical", text):
            metrics.append("combined_l_100km")

        if re.search(r"co2|emission", text):
            metrics.append("emissions_g_km")

        return metrics or ["combined_l_100km", "emissions_g_km"]
