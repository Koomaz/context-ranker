import re
from dataclasses import dataclass

from src.candidates import extract
from src.data import NONE
from src.postprocessing import Evidence

INTENT = re.compile(r"\b(?:бюджет\w*|готов[аы]?|могу|предлагаю|заплачу|располагаю|выделил[аи]?|устроит|потолок)\b", re.I)
SELLING = re.compile(r"\b(?:купите у меня|выкупите|скупаете|хочу продать|продам|забер[её]те у меня|сколько дадите)\b", re.I)
CREDIT = re.compile(r"\b(?:кредит\w*|одобр\w*|первоначальн\w* взнос|банк\w*|ипотек\w*|рассрочк\w*)\b", re.I)
TARIFF = re.compile(r"\b(?:тариф\w*|прайс\w*|в час|за час|за минут\w*|за шт\w*|стоит ли|стоит у вас|это цена)\b", re.I)
REVISION = re.compile(r"\b(?:тогда|в итоге|максимум|окончательно|последнее предложение|всё-таки|все-таки|добавлю|подниму)\b", re.I)
GROUPED_DECIMAL = re.compile(r"(?<![\d.,])\d{1,3}(?:[.,]\d{3})+(?![\d.,]\d)")
EXTENDED_TAIL = re.compile(
    r"(?:(?:[ \t\u00a0\u202f]*\+?[ \t\u00a0\u202f]*"
    r"(?:тыс(?:яч\w*)?|млн|миллион\w*|[кk]|т|₽|руб(?:лей|ля|ль)?|[р$€])"
    r"(?![\w])\.?){1,2})?"
    r"(?:[ \t\u00a0\u202f]*(?:\+\s*)?(?:с\s+)?(?:ку\b|к[./ ]у\b|коммунал\w*|"
    r"за\s+(?:комплект|месяц|сутки|час)\b|/\s*(?:месяц|сутки|час|мес\.?)(?!\w)))?", re.I
)
BOUNDARY = re.compile(r"[\s.,]|(?:руб(?:лей|ля|ль)?|[₽$€р])", re.I)

CONTEXT_FIELDS = ("offer", "budget", "neg", "third", "role", "credit", "tariff", "query", "seller_echo",
                  "currency", "whitespace", "terminal_dot", "length", "last_position",
                  "latest_revision", "price_after", "price_before", "repeated")


@dataclass(frozen=True)
class Context:
    vector: tuple
    spots: tuple

    @property
    def strong(self):
        offer, budget = self.vector[:2]
        return (offer or budget) and not any(self.vector[2:7])


def candidate_context(evidence, text, amount_spans, seller_amounts):
    spots = tuple(evidence.occurrences(text))
    if not spots:
        return Context((0.,) * len(CONTEXT_FIELDS), ())
    supported = []
    for spot in spots:
        message = evidence.buyers[spot.message]
        left, right = evidence.context(spot)
        near = message[max(0, spot.start - 42):spot.end + 30]
        role = bool(SELLING.search(near))
        credit, tariff = bool(CREDIT.search(near)), bool(TARIFF.search(near))
        offer = evidence.offer(spot)
        budget = bool(INTENT.search(left[-44:])) and not role and not credit
        issue = evidence.ownership_issue(spot)
        other_numbers = amount_spans.get(spot.message, ())
        echo = any(t == text and i < spot.message for i, t in seller_amounts)
        supported.append((offer, budget, evidence.non_price(spot), bool(issue), role, credit, tariff,
                          message.rstrip().endswith("?") and not offer, echo,
                          bool(re.search(r"[₽$€]|руб|\d\s*р\b", text, re.I)),
                          any(c.isspace() for c in text), text.endswith("."), min(len(text), 40) / 40,
                          spot.message / max(1, len(evidence.messages) - 1), bool(REVISION.search(left)),
                          any(s >= spot.end for s, _ in other_numbers), any(e <= spot.start for _, e in other_numbers),
                          len(spots) > 1))
    strongest = max(supported, key=lambda x: (2 * x[0] + x[1] - sum(x[2:7]), x[13]))
    return Context(strongest, spots)


def sources(evidence):
    buyer = {i: {(x.start, x.end) for x in extract(text, i) if not x.verbal}
             for i, text in evidence.buyers.items()}
    seller = [(i, x.text) for i, m in enumerate(evidence.messages) if m.seller
              for x in extract(m.text, i) if x.text]
    return buyer, seller


