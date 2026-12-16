import re
from dataclasses import dataclass
from decimal import Decimal

NUMERIC = re.compile(
    r"(?<!\d)(?P<number>\d+(?:[ \u00a0\u202f.,]\d{3}){2,}(?!\d)|"
    r"\d+(?:[ \u00a0\u202f]\d{3})+(?!\d)|\d+(?:[.,]\d+)?)"
)
GAP = r"[ \t\u00a0\u202f]*"
THOUSANDS = r"тысяч(?:а|и|у|е|ей|ами)?|тыщ(?:а|и|у)?|тысч?|тыч|тсч|тисич|тис|[kк]|т"
MILLIONS = r"миллион(?:а|ов)?|милион(?:а|ов)?|мильон(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?|кк|м"
CURRENCY = r"₽|\$|€|руб(?:лей|ля|ль|ле)?|р(?:э)?|доллар(?:ов|а)?|дирхам|usd|eur|rub"
SUFFIX = re.compile(
    rf"(?:\.{GAP}|{GAP})(?:(?P<scale>{MILLIONS}|{THOUSANDS})"
    rf"(?:(?:\.{GAP}|{GAP})(?P<scaled_currency>{CURRENCY})(?![a-zа-яё])|(?![a-zа-яё]))"
    rf"|(?P<currency>{CURRENCY})(?![a-zа-яё]))", re.I
)
RATE = re.compile(r"(?:[ /]*(?:/|за +)(?:час|день|сутки|мес(?:яц)?|кг|кв\.? *м|м²|квадрат|куб|человека))\b", re.I)
THOUSAND_FULL = re.compile(rf"(?:{THOUSANDS})", re.I)
WORD_VALUES = {
    **dict(zip("один два три четыре пять шесть семь восемь девять".split(), range(1, 10))),
    **dict(zip("десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать "
               "шестнадцать семнадцать восемнадцать девятнадцать".split(), range(10, 20))),
    **dict(zip("двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят "
               "девяносто".split(), range(20, 100, 10))),
    **dict(zip("сто двести триста четыреста пятьсот шестьсот семьсот восемьсот "
               "девятьсот".split(), range(100, 1000, 100))),
    "одна": 1, "одну": 1, "две": 2, "пару": 2, "полтора": 1.5, "трёхсот": 300,
    "сотку": 100, "полтинник": 50, "десятку": 10, "десятка": 10, "пятёрку": 5,
    "единичку": 1, "двестиписят": 250, "пятьсят": 50, "полмиллиона": 500000,
}
WORD = re.compile(
    rf"(?<!\w)(?:{'|'.join(WORD_VALUES)}|"
    r"тысяч(?:а|и|у|е|ей)?|тыщ(?:а|и|у)?|миллион(?:а|ов)?|милион|мильон|млн|лям(?:он)?|лимон|тыс)(?!\w)",
    re.I,
)


@dataclass(frozen=True)
class Candidate:
    message: int
    start: int
    end: int
    text: str
    amount: float
    scale: int = 1
    currency: bool = False
    verbal: bool = False


def _scale(value):
    return 1000 if THOUSAND_FULL.fullmatch(value) else 1000000


def _word_amount(text):
    total = subtotal = 0
    for token in text.casefold().split():
        if token in WORD_VALUES:
            subtotal += WORD_VALUES[token]
        else:
            total += (subtotal or 1) * _scale(token)
            subtotal = 0
    return total + subtotal


def extract(message, index):
    candidates = {}

    def add(start, end, amount, scale=1, currency=False, verbal=False):
        fragment = message[start:end]
        candidates.setdefault((start, end), Candidate(
            index, start, end, fragment, amount, scale, currency, verbal
        ))

    for match in NUMERIC.finditer(message):
        start, end = match.span()
        number = re.sub(r"[ \u00a0\u202f]", "", match["number"]).replace(",", ".")
        if number.count(".") > 1:
            number = number.replace(".", "")
        amount = float(Decimal(number))
        if amount > 1e15:
            continue
        add(start, end, amount)
        units = SUFFIX.match(message, end)
        if units:
            if units["scale"]:
                scale = _scale(units["scale"])
                add(start, units.end("scale"), amount * scale, scale)
            else:
                scale = 1
            currency = bool(units["currency"] or units["scaled_currency"])
            end = units.end()
            add(start, end, amount * scale, scale, currency)
            if message[end:end + 1] == ".":
                add(start, end + 1, amount * scale, scale, currency)
        else:
            scale, currency = 1, False
        rate = RATE.match(message, end)
        if rate:
            add(start, rate.end(), amount * scale, scale, currency)
        if units and scale > 1 and not currency:
            tail = re.match(GAP + r"\d{1,3}(?!\d)", message[end:])
            if tail:
                add(start, end + tail.end(), amount * scale + int(tail[0]), scale)
        if start and message[start - 1] in "₽$€":
            add(start - 1, end, amount * scale, scale, True)

    words = list(WORD.finditer(message))
    for index_in_words, word in enumerate(words):
        start, end = word.span()
        add(start, end, _word_amount(word[0]), verbal=True)
        for following in words[index_in_words + 1:index_in_words + 5]:
            if not message[end:following.start()].isspace():
                break
            end = following.end()
            add(start, end, _word_amount(message[start:end]), verbal=True)
        for candidate_end in sorted({candidate.end for candidate in candidates.values()
                                     if candidate.start == start and candidate.verbal}):
            units = SUFFIX.match(message, candidate_end)
            if units:
                amount = _word_amount(message[start:candidate_end])
                scale = _scale(units["scale"]) if units["scale"] else 1
                add(start, units.end(), amount * scale, scale,
                    bool(units["currency"] or units["scaled_currency"]), verbal=True)
    return list(candidates.values())


def chat_candidates(chat):
    return [
        candidate
        for index, message in enumerate(chat.messages)
        if not message.seller
        for candidate in extract(message.text, index)
    ]
