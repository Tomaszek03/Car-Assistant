"""Match a free-text vehicle description to a record in ChromaDB."""

import re

from src.advanced_rag.metadataFilter import TRANSMISSION_CODES
from src.advanced_rag.queryExtractor import NUMBER_PATTERN, parse_number


# Trim/drive variants that change fuel consumption. If the user mentions
# one of them, records without it are penalised.
VARIANT_TOKENS = {
    "AWD", "4WD", "4X4", "4MATIC", "TURBO", "TDI", "DIESEL",
    "HYBRID", "GTS", "LWB", "CONV"
}

MIN_SCORE = 8


def tokenize(text):
    return re.findall(r"[A-Z0-9]+", str(text).upper())


def add_joined_tokens(tokens):
    """Add concatenated neighbour tokens, e.g. F 150 -> F150."""

    joined = [first + second for first, second in zip(tokens, tokens[1:])]
    return set(tokens) | set(joined)


def tokens_match(user_token, record_token):
    """
    Exact match, or one word abbreviates the other
    (e.g. EXPLORER ~ EX, CONVERSION ~ CONV). Abbreviations are accepted
    only for alphabetic tokens to avoid matching numbers like 150 ~ 1500.
    """

    if user_token == record_token:
        return True

    if not (user_token.isalpha() and record_token.isalpha()):
        return False

    shorter, longer = sorted((user_token, record_token), key=len)
    return len(shorter) >= 2 and longer.startswith(shorter)


class VehicleMatcher:

    def __init__(self, collection):
        self.collection = collection
        self.records_by_year = {}

    def get_records(self, year):
        if year not in self.records_by_year:
            result = self.collection.get(
                where={"year": year},
                include=["documents", "metadatas"]
            )
            self.records_by_year[year] = [
                {"id": record_id, "document": document, "metadata": metadata}
                for record_id, document, metadata in zip(
                    result["ids"], result["documents"], result["metadatas"]
                )
            ]

        return self.records_by_year[year]

    def find(self, text, year):
        """Return the best matching record for the given year, or None."""

        best_record = None
        best_score = MIN_SCORE - 1

        for record in self.get_records(year):
            score = self.score(text, record["metadata"])

            if score > best_score:
                best_record, best_score = record, score

        return best_record

    def score(self, text, metadata):
        """Score how well the user's description matches one record."""

        user_tokens = add_joined_tokens(tokenize(text))
        make_tokens = tokenize(metadata.get("make", ""))
        model_tokens = tokenize(metadata.get("model", ""))

        def mentioned(record_token):
            return any(tokens_match(token, record_token) for token in user_tokens)

        matched_model = [token for token in model_tokens if mentioned(token)]

        # The base model name (first token) must be present, e.g. F150, JETTA.
        if not model_tokens or not mentioned(model_tokens[0]):
            return 0

        score = 3 * len(matched_model)

        # Prefer records without extra, unmentioned model words
        # (e.g. "F150" over "F150 4X4" when 4x4 was not mentioned).
        score -= len(model_tokens) - len(matched_model)

        # The make is optional in the question, but rewarded when present.
        matched_make = [token for token in make_tokens if token in user_tokens]
        if make_tokens and len(matched_make) == len(make_tokens):
            score += 5
        elif matched_make:
            score += 2

        for variant in VARIANT_TOKENS & user_tokens:
            score += 5 if variant in model_tokens else -5

        score += self.engine_score(text, metadata.get("engine_size_l"))
        score += self.transmission_score(text, metadata.get("transmission", ""))

        return score

    @staticmethod
    def engine_score(text, engine_size):
        mentioned_sizes = {
            float(value)
            for value in re.findall(r"(?<![\d.])(\d\.\d)(?![\d.])", text)
        }

        if not mentioned_sizes or engine_size is None:
            return 0

        return 5 if float(engine_size) in mentioned_sizes else -5

    @staticmethod
    def transmission_score(text, transmission):
        text = text.lower()
        score = 0

        if re.search(r"\bautomatic\b", text):
            score += 3 if transmission in TRANSMISSION_CODES["AUTOMATIC"] else 0

        if re.search(r"\bmanual\b", text):
            score += 3 if transmission in TRANSMISSION_CODES["MANUAL"] else 0

        # "seven-speed" / "7-speed" -> transmission code ending with 7.
        speed_match = re.search(rf"\b({NUMBER_PATTERN})[ -]speed\b", text)
        if speed_match:
            gears = re.sub(r"\D", "", transmission)
            score += 3 if gears == str(parse_number(speed_match.group(1))) else 0

        return score
