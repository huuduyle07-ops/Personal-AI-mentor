"""Whole-message duration candidates. Only the dispatcher can turn them into proposals."""
import re
from dataclasses import dataclass

from dm_intents import CLARIFY, RECOVER, REPORT, clause_action, clauses, normalized

ABSOLUTE = "SET_DAILY_TARGET"
RELATIVE = "ADJUST_DAILY_TARGET"
RESTORE = "RESTORE_DAILY_TARGET"
TRANSFER = "TRANSFER_DURATION"
FRAGMENT = "DURATION_FRAGMENT"
UNSUPPORTED = "UNSUPPORTED_DURATION"
TARGETS = {ABSOLUTE, RELATIVE, RESTORE}


@dataclass(frozen=True)
class Candidate:
    intent: str
    slots: dict
    correction: bool = False


N = r"(?P<minutes>[0-9]{1,4})"
EN = rf"{N}\s*(?:minutes?|mins?)"
VI = rf"{N}\s*phút"
KO = rf"{N}\s*분"
EN_REQUEST = r"(?:please |(?:can|could|would) (?:we|i|you) |(?:i want|i'd like) to )?"
EN_SCOPE = r"(?P<scope>today|tomorrow|(?:every|each) day|from now on)"
VI_SCOPE = r"(?P<scope>hôm nay|(?:ngày )?mai|mỗi ngày|từ nay)"
KO_SCOPE = r"(?P<scope>오늘|내일|매일|앞으로)"
SCOPES = {"today": "today", "hôm nay": "today", "오늘": "today",
          "tomorrow": "tomorrow", "mai": "tomorrow", "ngày mai": "tomorrow", "내일": "tomorrow"}
PREFIX = re.compile(r"^(?:(?:actually|correction|ý tôi là|thật ra|아니요|정정)[:,]?|no,)\s+")
NEGATION = re.compile(r"\b(?:don'?t|do not|no need to|never|not|didn'?t|cannot|can'?t|đừng|chưa)\b|"
                      r"(?<!được )\bkhông\b|"
                      r"(?:말아|마세요|말고|지\s*않|지\s*마|안\s*(?:했|공부|줄|바꾸))")
TIMER = re.compile(r"\b(?:timers?|alarm|stopwatch|hẹn giờ|bấm giờ|báo thức)\b|타이머|알람|스톱워치")
TARGET_WORD = re.compile(r"\b(?:target|goal|restore|set back|mục tiêu|khôi phục|đặt lại)\b|목표|복원|되돌")
CHANGE_WORD = re.compile(r"\b(?:set|restore|reduce|lower|increase|raise|change|cut|adjust|giảm|tăng|đặt|đổi|"
                         r"khôi phục)\b|설정|바꿔|바꾸|줄|늘|낮|높|복원|되돌")
STUDY_WORD = re.compile(r"\b(?:stud(?:y|ied|ying)|completed|logged|học|ôn)\b|공부|학습")
TRANSFER_WORD = re.compile(r"\b(?:move|shift|transfer|carry over|roll over|chuyển|dời)\b|미루|넘기|옮기")
DURATION = re.compile(r"\d\s*(?:minutes?\b|mins?\b|hours?\b|phút\b|giờ\b|분|시간)")
PLANNED = re.compile(r"\b(?:plan to|will|going to|want to|should|intend to|dự định|sẽ)\b|예정|계획|할\s*거")
IMPERATIVE = re.compile(r"^(?:please )?study \d|^học \d|^\d+\s*분\s*(?:동안\s*)?공부해\s*(?:줘|주세요)")
CANCEL_TODAY = re.compile(r"(?:please )?(?:don't|do not) (?:adjust|change|modify|reduce|set) today's (?:target|goal)|"
                          r"đừng (?:đổi|giảm) mục tiêu hôm nay|오늘\s*목표(?:를|는)?\s*(?:바꾸|줄이)지\s*마세요")

# Operators and scope are identified by grammatical position, including the ending after Korean 분.
# The entire message must match before any slots can be proposed.
TARGET_PATTERNS = tuple(map(re.compile, (
    rf"{EN_REQUEST}(?:(?P<early>today) )?"
    rf"(?P<verb>restore|set back|set|change|adjust|reduce|lower|cut|increase|raise)"
    rf"(?: (?:(?:my|the) )?(?:(?P<poss>today's|tomorrow's|daily|recurring|weekly) )?(?:study )?(?:target|goal)| it)?"
    rf"(?: back)?(?: (?P<operator>to|by) {EN})?(?: (?:for )?{EN_SCOPE})?(?: please)?",
    rf"(?:làm ơn |có thể |(?:tôi |mình )?muốn )?"
    rf"(?:(?P<early>hôm nay) )?(?P<verb>khôi phục|đặt lại|đặt|đổi|điều chỉnh|giảm|tăng)"
    rf"(?: mục tiêu(?: học)?(?: (?P<poss>hôm nay|ngày mai|hằng ngày|hàng ngày))?)?"
    rf"(?: (?P<operator>về|lại|xuống|lên|còn|thành|đi|thêm|bớt) {VI})?(?: (?:cho )?{VI_SCOPE})?"
    rf"(?: được không)?",
    rf"(?:{KO_SCOPE}(?:의)?\s*)?(?:공부\s*)?목표(?:를|는)?\s*"
    rf"(?:{KO}\s*(?P<operator>으로|로|만큼)?\s*)?"
    rf"(?P<verb>되돌려|복원해|원래대로\s*설정해|설정해|바꿔|조정해|줄여|낮춰|늘려|높여)"
    rf"(?:\s*(?:줘(?:요)?|주세요|주시겠어요|도 될까요|요))?",
    rf"(?:{KO_SCOPE}\s*)?(?:{KO}\s*(?P<operator>으로|로)\s*)"
    rf"(?P<verb>되돌려|복원해)(?:\s*(?:줘(?:요)?|주세요|요))?",
)))

TRANSFER_PATTERNS = tuple(map(re.compile, (
    rf"{EN_REQUEST}(?:move|shift|transfer|carry over|roll over) (?:the )?(?:remaining )?{EN}"
    rf"(?: over)?(?: from today)?(?: to {EN_SCOPE})?(?: please)?",
    rf"(?:làm ơn |(?:tôi |mình )?muốn )?(?:chuyển|dời) {VI}(?: còn lại)?(?: từ hôm nay)?"
    rf"(?: sang {VI_SCOPE})?(?: được không)?",
    rf"(?:남은\s*)?{KO}(?:을|은)?\s*(?:{KO_SCOPE}(?:로)?\s*)?"
    rf"(?:미뤄|넘겨|옮겨)(?:\s*(?:줘(?:요)?|주세요|요))?",
    rf"{EN_REQUEST}(?:move|shift|transfer|carry over) (?:the )?(?:remaining )?(?:study )?minutes"
    rf"(?: from today)?(?: to {EN_SCOPE})?(?: please)?",
)))

REPORT_PATTERNS = tuple(map(re.compile, (
    rf"(?:today )?i (?:have )?(?:studied|completed studying) (?:for )?{EN}(?: today)?",
    rf"(?:today )?i (?:have )?(?:logged|completed) {EN} of (?:study|studying)(?: today)?",
    rf"(?:hôm nay )?(?:tôi |mình )?đã (?:học xong|hoàn thành) {VI}(?: học)?(?: hôm nay)?",
    rf"(?:오늘\s*)?{KO}(?:을|은|\s*동안)?\s*(?:공부를\s*)?(?:완료했어요|공부를?\s*끝냈어요)",
)))

FRAGMENT_PATTERNS = tuple(map(re.compile, (
    rf"(?:just |only |for )?{EN_SCOPE}(?: only)?(?:(?P<absolute> would be| is| at)?(?: (?P<operator>to|by))? {EN})?",
    rf"{EN} {EN_SCOPE}",
    rf"(?P<operator>to|by) {EN}(?: (?:for )?{EN_SCOPE})?",
    rf"(?:chỉ )?{VI_SCOPE}(?: (?P<absolute>là|sẽ là) {VI})?",
    rf"{KO_SCOPE}(?:은|는|만|로)?(?:\s*{KO}(?P<absolute>으로|로|이에요|입니다|이요)?)?",
)))

DOWN = {"reduce", "lower", "cut", "giảm", "줄여", "낮춰"}
UP = {"increase", "raise", "tăng", "늘려", "높여"}
BACK = {"restore", "set back", "khôi phục", "đặt lại", "되돌려", "복원해", "원래대로 설정해"}
RELATIVE_OPERATORS = {"by", "đi", "thêm", "bớt", "만큼"}


def _slots(match):
    fields = match.groupdict()
    slots = {}
    if fields.get("minutes") is not None:
        slots["minutes"] = int(fields["minutes"])
    scopes = set()
    for field in ("scope", "early", "poss"):
        word = fields.get(field)
        if word and word not in {"the", "my"}:
            scopes.add(SCOPES.get(word.removesuffix("'s"), "recurring"))
    if scopes:
        slots["scope"] = scopes.pop() if len(scopes) == 1 else "conflicting"
    return slots


def duration_candidate(text, known=None):
    if not isinstance(text, str) or not 1 <= len(text) <= 2000:
        return None
    words = normalized(text).strip(" .!?。？！")
    correction = bool(PREFIX.match(words))
    words = PREFIX.sub("", words, count=1)
    # Existing literal controls and fully matched multi-intent requests keep their contract.
    if known and (len(known) > 1 or known[0]["intent"] not in {REPORT, CLARIFY}
                  and not (known[0]["intent"] == RECOVER and correction)):
        return None
    duration = bool(DURATION.search(words))
    target = bool(TARGET_WORD.search(words) and CHANGE_WORD.search(words))
    study = bool(STUDY_WORD.search(words))
    transfer = bool(TRANSFER_WORD.search(words))
    if TIMER.search(words) and (duration or CHANGE_WORD.search(words)):
        return Candidate(UNSUPPORTED, {"reason": "out_of_scope"}, correction)
    if CANCEL_TODAY.fullmatch(words) and not any(mark in text for mark in "?？"):
        return Candidate(UNSUPPORTED, {"reason": "negated", "cancel_today": True}, correction)
    if NEGATION.search(words) and (target or duration and (study or transfer or CHANGE_WORD.search(words))):
        return Candidate(UNSUPPORTED, {"reason": "negated"}, correction)
    if not known and duration and study and not transfer and (PLANNED.search(words) or IMPERATIVE.search(words)):
        return Candidate(UNSUPPORTED, {"reason": "planned"}, correction)
    for pattern in TARGET_PATTERNS:
        match = pattern.fullmatch(words)
        if not match or not (target or match["minutes"] or match["verb"] in BACK):
            continue
        verb, operator = match["verb"], match["operator"]
        direction = "down" if verb in DOWN else "up" if verb in UP else "set"
        kind = RESTORE if verb in BACK or " back" in words else ABSOLUTE
        if operator in RELATIVE_OPERATORS:
            if kind == RESTORE or direction == "set" or (operator == "thêm" and direction == "down"
                                                         or operator == "bớt" and direction == "up"):
                return Candidate(UNSUPPORTED, {}, correction)
            kind = RELATIVE
        elif not operator and direction != "set" and not match["minutes"]:
            # A later “by” or “to” can establish the adjustment operator.
            kind = ABSOLUTE
        elif not operator and match["minutes"] and verb in DOWN | UP:
            return Candidate(UNSUPPORTED, {}, correction)
        return Candidate(kind, {**_slots(match), "direction": direction,
                                **({"needs_operator": True} if not operator and direction != "set" else {})}, correction)
    for pattern in TRANSFER_PATTERNS:
        if match := pattern.fullmatch(words):
            return Candidate(TRANSFER, _slots(match), correction)
    if (not known or correction) and not any(mark in text for mark in "?？"):
        for pattern in REPORT_PATTERNS:
            if match := pattern.fullmatch(words):
                return Candidate(REPORT, _slots(match), correction)
    if not any(mark in text for mark in "?？"):
        for pattern in FRAGMENT_PATTERNS:
            if match := pattern.fullmatch(words):
                slots = _slots(match)
                fields = match.groupdict()
                if fields.get("operator") or fields.get("absolute"):
                    slots["operator"] = fields.get("operator") or "to"
                return Candidate(FRAGMENT, slots, correction)
        if correction and (match := re.fullmatch(rf"{N}\s*(?:minutes?|mins?|phút|분)", words)):
            return Candidate(FRAGMENT, _slots(match), True)
    # Legacy inference can safely draft a compound report with a separately matched
    # transfer clause. Its evidence validator already checks each numeric slot.
    if study and transfer and any("remaining_minutes" in (clause_action(piece) or {}) for piece in clauses(words)):
        return None
    if not known and (target or duration and CHANGE_WORD.search(words)
                      or duration and (study or transfer) and len(re.findall(r"[0-9]+", words)) > 1
                      or duration and transfer and not study):
        return Candidate(UNSUPPORTED, {}, correction)
    return None
