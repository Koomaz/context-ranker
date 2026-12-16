import re
from dataclasses import dataclass

from src.candidates import NUMERIC, RATE, SUFFIX, extract
from src.data import NONE, Message

FLAGS = re.I
CURRENCY = re.compile(r"₽|\bруб(?:ль|ля|лей)?\b|\bр\b|\$|€|\b(?:usd|eur|rub|доллар\w*|евро)\b", FLAGS)
OFFER_BEFORE = re.compile(
    r"(?:\b(?:мой бюджет|бюджет|мой максимум|максимум|потолок|лимит|располагаю|"
    r"есть только|у меня только|готов\w*(?: заплатить| купить| отдать)?|могу(?: заплатить| предложить| отдать)?|"
    r"предлагаю|заплачу|дам|рассчитываю|устроит|подойд[её]т|куплю|беру|возьму|заберу)"
    r"\s*(?:[,=:—-]\s*)?(?:около\s+|до\s+|за\s+|по\s+)?)$", FLAGS
)
OFFER_AFTER = re.compile(
    r"^\s*(?:[,—-]\s*)?(?:(?:и\s+)?(?:заберу|куплю|беру|возьму|заплачу|устроит|"
    r"подойд[её]т|готов\w*\s+(?:купить|забрать)))\b", FLAGS
)
QUESTION_OFFER = re.compile(
    r"(?:\b(?:отдадите|уступите|продадите|сделаете|можно|давайте)\s+(?:мне\s+)?за\s*|"
    r"\bза\s*)$", FLAGS
)
QUESTION_AFTER = re.compile(r"^\s*(?:[,—-]\s*)?(?:отдадите|уступите|продадите|сделаете|готовы отдать)\b", FLAGS)
NON_PRICE_SUFFIX = re.compile(
    r"^\s*(?:[-‑–]?\s*(?:лет\b|год(?:а|ов)?\b|г\.\s*(?:р\.|в\.)|"
    r"месяц(?:а|ев)?\b|класс(?:а|е|ов)?\b|[-‑]?[ыйойи]{1,2}\s+класс\b|"
    r"см\b|мм\b|метр(?:а|ов)?\b|км\b|кг\b|гб\b|тб\b|мгц\b|вт\b|квт\b|"
    r"л\s*\.\s*с\b|дюйм\w*\b|штук\w*\b|шт\b|этаж\w*\b|м[²³]\b|%"
    r"|(?:январ|феврал|март|апрел|ма[йя]|июн|июл|август|сентябр|октябр|ноябр|декабр)\w*\b))", FLAGS
)
NON_PRICE_PREFIX = re.compile(
    r"\b(?:возраст|размер|модель|артикул|диагональ|пробег|память|мощность|объ[её]м|"
    r"класс|этаж|маркировка|iPhone|Redmi|Samsung\s+[as]|RTX|GTX|GeForce|Ryzen|"
    r"Intel\s+Core\s+i|ВАЗ|BMW\s+[exf]|Mercedes\s+[ces]|Audi\s+[aq]|"
    r"Land\s+Cruiser|Камри|реб[её]нку|доч(?:ке|ери)|сыну|учится\s+в|"
    r"переш[её]л\w*\s+в)\s*[:№-]?\s*$", FLAGS
)
DATE = re.compile(r"(?<!\d)\d{1,2}[./]\d{1,2}[./](?:\d{4}|\d{2})(?!\d)|(?<!\d)\d{1,2}:\d{2}(?!\d)")
GAP = r"[ \t\u00a0\u202f]"
RANGE_JOIN = re.compile(r"\s*(?:[–—-]|до)\s*", FLAGS)
RANGE_PREFIX = re.compile(r"\b(?:от|в районе|в пределах|бюджет\s*[:—-]?|готов\w*\s+(?:на|за)|за)\s*$", FLAGS)
TOTAL = re.compile(r"\b(?:итого|всего|общая\s+(?:сумма|цена|стоимость)|доставк\w*\s+(?:уже\s+)?включ\w*|вместе\s+с\s+доставк\w*|"
                   r"включая\s+доставк\w*|с\s+доставкой|за\s+всё|за\s+все)\b", FLAGS)
FEE_AFTER = re.compile(r"^\s*(?:(?:за|на)\s+)?(?:скидк\w*|доставк\w*|доплат\w*|"
                        r"сброс\w*|комисси\w*)\b", FLAGS)
FEE_BEFORE = re.compile(r"\b(?:скидк\w*|доплат\w*|доставк\w*|пересыл\w*|комисси\w*|"
                         r"скин\w*|сброс\w*|уступ\w*\s+на)\s*"
                         r"(?:стоит\s+|будет\s+|составит\s+|на\s+|в\s+|[:=—-]\s*)?$", FLAGS)
THIRD_PARTY = re.compile(
    r"\b(?:(?:мне|нам)\s+(?:(?:уже|раньше|тоже)\s+)?(?:предлагали|предложили|сказали)|(?:вы|они|он|она)\s+"
    r"(?:предлагали|предложили|предложил|предлагаете|писали|назвали|назвал[аи]?)|"
    r"у\s+(?:других|конкурентов|них|него|не[её]))\s*(?:было\s+|стоит\s+|по\s+|за\s+|[:=—-]\s*)?$", FLAGS
)
THIRD_AFTER = re.compile(
    r"^\s*(?:в\s+объявлени\w*|оценивают\b|(?:это\s+)?(?:оплата|тариф)\s+за\b)", FLAGS
)
RECAP = re.compile(r"\b(?:правильно\s+(?:я\s+)?понял[аи]?|то\s+есть|"
                    r"(?:это|у\s+вас)\s+(?:стоит|получается)|(?:вы|это)\s+имеете\s+в\s+виду)\s*"
                    r"(?:что\s+|за\s+|всего\s+|[,?:—-]\s*)?$", FLAGS)
NEGATED = re.compile(r"\b(?:не\s+(?:готов\w*|могу|возьму|куплю|возьм[её]м|заплачу|устроит|подойд[её]т)|"
                     r"не\s+мой\s+бюджет|минимум|не\s+(?:меньше|ниже)|дороже\s+чем)\b[^,;!?\n]{0,20}$", FLAGS)
CLAUSE = re.compile(r"[!?;\n]|[.,](?!\d)|(?<!\d)[.,]")
ISO_AMOUNT = re.compile(rf"(?:[₽$€]{GAP}*)?(?:\d+(?:{GAP}\d{{3}})+|\d+(?:[.,]\d+)?)(?=$|\D)")
MORE_RATES = re.compile(
    r"(?:\s+в\s+(?:час|день|сутки|месяц)|\s*(?:[./]|за\s+)\s*(?:шт(?:ук[ау])?|единицу|комплект))\b", FLAGS
)
ABBREVIATION = re.compile(r"(?i)(?:млн|тыс|т)$")


@dataclass(frozen=True)
class Occurrence:
    message: int
    start: int
    end: int


@dataclass(frozen=True)
class Edit:
    value: str
    reason: str


@dataclass(frozen=True)
class Price:
    spot: Occurrence
    text: str
    amount: float
    scale: int
    currency: str
    rate: str


class Evidence:
    def __init__(self, messages: tuple[Message, ...]):
        self.messages = messages
        self.buyers = {i: msg.text for i, msg in enumerate(messages) if not msg.seller}
        self._prices = None

    def occurrences(self, value):
        if value == NONE or not value:
            return []
        return [
            Occurrence(i, match.start(), match.start() + len(value))
            for i, text in self.buyers.items()
            for match in re.finditer(rf"(?={re.escape(value)})", text)
        ]

    def context(self, spot):
        text = self.buyers[spot.message]
        # Запятые и точки внутри суммы не считаются границами фразы.
        left = CLAUSE.split(text[:spot.start])[-1][-80:]
        right = CLAUSE.split(text[spot.end:])[0][:80]
        return left, right

    def non_price(self, spot):
        text = self.buyers[spot.message]
        if not any(char.isdigit() for char in text[spot.start:spot.end]):
            return False
        before, after = text[:spot.start], text[spot.end:]
        if any(match.start() <= spot.start and spot.end <= match.end() for match in DATE.finditer(text)):
            return True
        # Для части числа проверяем контекст всего числа, например модели товара или даты.
        for number in NUMERIC.finditer(text):
            contains_start = number.start() <= spot.start < number.end()
            after_currency = number.start() == spot.start + 1 and text[spot.start] in "$€₽"
            if contains_start or after_currency:
                before, after = text[:number.start()], text[number.end():]
                break
        if re.search(r"\bза\s*$", before, FLAGS) and re.match(r"^\s*штук[аиуы]?\b", after, FLAGS):
            return False
        return bool(NON_PRICE_PREFIX.search(before[-64:]) or NON_PRICE_SUFFIX.match(after))

    def ownership_issue(self, spot):
        left, right = self.context(spot)
        if THIRD_PARTY.search(left) or THIRD_AFTER.match(right):
            return "third_party_price"
        if RECAP.search(left) and not OFFER_AFTER.match(right):
            return "quoted_price_question"
        purchase_question = QUESTION_OFFER.search(left) and re.search(
            r"\b(?:отдадите|уступите|продадите|сделаете)\s+за\s*$", left, FLAGS
        )
        ambiguous_delivery = purchase_question and re.match(r"^\s*на\s+доставк\w*", right, FLAGS)
        if ((FEE_BEFORE.search(left) or FEE_AFTER.match(right))
                and not (ambiguous_delivery or TOTAL.search(left + " " + right))):
            return "fee_discount_or_exchange"
        return None

    def offer(self, spot):
        left, right = self.context(spot)
        if self.non_price(spot) or self.ownership_issue(spot) or NEGATED.search(left):
            return False
        if OFFER_AFTER.match(right) and not re.search(r"^\s*(?:за\s+)?(?:обмен|доставк)", right, FLAGS):
            return True
        if OFFER_BEFORE.search(left):
            return True
        return bool(QUESTION_OFFER.search(left) and QUESTION_AFTER.match(right))

    def prices(self):
        if self._prices is None:
            self._prices = {}
            for index, text in self.buyers.items():
                spans = {(item.start, item.end): item for item in extract(text, index)}
                for number in NUMERIC.finditer(text):
                    start, end = number.span()
                    suffix = SUFFIX.match(text, end)
                    if suffix and suffix.start() == end:
                        end = suffix.end()
                    rate = RATE.match(text, end) or MORE_RATES.match(text, end)
                    if start > 0 and text[start - 1] in "₽$€":
                        start -= 1
                    span_end = rate.end() if rate else end
                    candidate = spans.get((start, span_end)) or spans.get((start, end))
                    if candidate is None:
                        continue
                    end = span_end
                    suffix_currency = (suffix["currency"] or suffix["scaled_currency"]) if suffix else None
                    currency_text = CURRENCY.search(candidate.text)
                    currency = (suffix_currency or (currency_text[0] if currency_text else "")).lower()
                    if currency in {"₽", "р", "рэ", "rub"} or currency.startswith("руб"):
                        currency = "rub"
                    elif currency == "$" or currency.startswith("доллар"):
                        currency = "usd"
                    elif currency in {"€", "евро"}:
                        currency = "eur"
                    self._prices[Occurrence(index, start, end)] = Price(
                        Occurrence(index, start, end), text[start:end], candidate.amount,
                        candidate.scale, currency, re.sub(r"\s+", "", rate[0].lower()) if rate else "",
                    )
        return tuple(self._prices.values())


