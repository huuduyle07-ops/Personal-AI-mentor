"""Whole-message duration candidates. Only the dispatcher can turn them into proposals."""
import re
from dataclasses import dataclass

from dm_intents import (
    BARE_DURATION, CHAT, CLARIFY, CONTROL_PREFIX, RECOVER, REPORT, clause_action, clauses, normalized, request_body,
)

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
EN_REQUEST_PREFIX = (r"(?:can|could|would) (?:we|i|you) (?:please,? )?|please,? |"
                     r"(?:i want|i'd like|i would like) to ")
EN_TENTATIVE = r"(?:maybe|perhaps|how about|what about)"
EN_REQUEST = rf"(?:{EN_TENTATIVE} )?(?:{EN_REQUEST_PREFIX})?"
EN_DATE = r"(?:on )?[0-9]{4}-[0-9]{2}-[0-9]{2}"
EN_PAST = r"(?:yesterday|last night)"
EN_DAY = rf"(?:today|tomorrow|{EN_PAST}|{EN_DATE})"
EN_SCOPE = rf"(?P<scope>{EN_DAY}|(?:every|each) day|from now on)"
EN_POSSESSIVE = r"(?:today's|tomorrow's|yesterday's|last night's|daily|recurring|weekly)"
VI_SCOPE = r"(?P<scope>hôm nay|hôm qua|(?:ngày )?mai|mỗi ngày|từ nay)"
KO_SCOPE = r"(?P<scope>오늘|어제|내일|매일|앞으로)"
SCOPES = {"today": "today", "hôm nay": "today", "오늘": "today",
          "tomorrow": "tomorrow", "mai": "tomorrow", "ngày mai": "tomorrow", "내일": "tomorrow",
          "yesterday": "yesterday", "last night": "yesterday", "hôm qua": "yesterday", "어제": "yesterday"}
PREFIX = re.compile(r"^(?:(?:actually|correction|ý tôi là|thật ra|아니요|정정)[:,]?|no,)\s+")
NEGATION = re.compile(r"\b(?:no need to|never|not|cannot|(?:do|does|did|ca|could|would|should|has|have|had|"
                      r"is|was|are|were|wo)n'?t|đừng|chưa)\b|"
                      r"(?<!được )\bkhông\b|"
                      r"(?:말아|마세요|말고|지\s*않|지\s*마|안\s*(?:했|공부|줄|바꾸))")
TIMER = re.compile(r"\b(?:timers?|alarm|stopwatch|hẹn giờ|bấm giờ|báo thức)\b|타이머|알람|스톱워치")
TARGET_WORD = re.compile(r"\b(?:targets?|goals?|restore|set back|mục tiêu|khôi phục|đặt lại)\b|목표|복원|되돌")
CHANGE_WORD = re.compile(r"\b(?:set|restore[ds]?|reduce[ds]?|lower(?:ed|s)?|decrease[ds]?|increase[ds]?|"
                         r"raise[ds]?|change[ds]?|update[ds]?|cut|adjust(?:ed|s)?|halve|double|trim|reset|giảm|tăng|đặt|đổi|"
                         r"khôi phục)\b|설정|바꿔|바꾸|줄|늘|낮|높|복원|되돌")
STUDY_WORD = re.compile(r"\b(?:stud(?:y|ied|ying)|completed|logged|học|ôn)\b|공부|학습")
TRANSFER_WORD = re.compile(r"\b(?:move|shift|transfer|carry over|roll over|chuyển|dời)\b|미루|넘기|옮기")
DURATION_UNIT = r"(?:minutes?\b|mins?\b|hours?\b|phút\b|giờ\b|분|시간)"
DURATION = re.compile(rf"\d\s*{DURATION_UNIT}")
MENTIONS_UNIT = re.compile(DURATION_UNIT)
EN_PLAN = (r"(?:plan(?:ned|ning)? to|will|going to|want to|should|intend to|need to|hope to|supposed to|"
           r"would like to|i'll)")
PLANNED = re.compile(rf"\b(?:{EN_PLAN}|dự định|sẽ)\b|예정|계획|할\s*거")
PLANNED_STUDY = re.compile(rf"\b{EN_PLAN} (?:study|complete|finish|log)\b")
IMPERATIVE = re.compile(r"^(?:please )?study \d|^học \d|^\d+\s*분\s*(?:동안\s*)?공부해\s*(?:줘|주세요)")
UNCERTAIN_STUDY = re.compile(r"\b(?:maybe|perhaps|probably|possibly|i (?:think|guess|might have)|or)\b|"
                            r"\b(?:about|around|roughly|approximately) (?=[0-9])")
WEEKDAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
         r"sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
OTHER_CALENDAR_DAY = (rf"(?:last|next) (?:week|month|{WEEKDAY})|(?:on |this ){WEEKDAY}|{WEEKDAY}$|"
                      rf"(?:[0-9]+|a|one|two|three|four|five|six|seven|eight|nine|ten|several) "
                      rf"(?:days?|weeks?|months?) ago|{EN_DATE}|{MONTH} [0-9]{{1,2}}|[0-9]{{1,2}}/[0-9]{{1,2}}")
NON_TODAY = re.compile(rf"\b(?:{EN_PAST}|tomorrow|{OTHER_CALENDAR_DAY}|hôm qua|ngày mai)\b|어제|내일")
OTHER_TRANSFER_DAY = re.compile(rf"\b(?:{EN_PAST}|{OTHER_CALENDAR_DAY}|hôm qua)\b|어제")
CANCEL_TODAY = re.compile(r"(?:please )?(?:don't|do not) (?:adjust|change|modify|reduce|set|update) today's (?:target|goal)|"
                          r"đừng (?:đổi|giảm) mục tiêu hôm nay|오늘\s*목표(?:를|는)?\s*(?:바꾸|줄이)지\s*마세요")

INFLECTED_EN_VERBS = {
    "reduced": "reduce", "reduces": "reduce", "lowered": "lower", "lowers": "lower",
    "decreased": "decrease", "decreases": "decrease", "increased": "increase", "increases": "increase",
    "raised": "raise", "raises": "raise", "changed": "change", "changes": "change",
    "updated": "update", "updates": "update",
    "adjusted": "adjust", "adjusts": "adjust", "restored": "restore", "restores": "restore",
}
INFLECTED_REQUEST = re.compile(rf"^((?:{EN_TENTATIVE} )?(?:{EN_REQUEST_PREFIX})(?:today )?)"
                               rf"({'|'.join(INFLECTED_EN_VERBS)})\b")

BUSY_DAY = r"(?:(?:really|very|pretty|rather|especially) )?(?:busy|hectic|packed|rough|overwhelming)"
TARGET_CONTEXT = re.compile(
    rf"(?:(?:[.!?]?\s*,\s*|[.!?] )(?:(?:because|since) )?| (?:because|since) )"
    rf"(?:today (?:is|has been) (?:(?:such )?an? )?{BUSY_DAY}(?: day)?(?: (?:for me|of mine))?"
    rf"|i(?:'m| am) {BUSY_DAY} today)$"
)

# Operators and scope are identified by grammatical position, including the ending after Korean 분.
# The entire message must match before any slots can be proposed.
TARGET_PATTERNS = tuple(map(re.compile, (
    rf"{EN_REQUEST}(?:(?P<early>{EN_DAY})[,]? )?"
    rf"(?P<verb>restore|set back|set|change|update|adjust|reduce|lower|decrease|cut|increase|raise)"
    rf"(?: (?:(?P<article>my|the)(?: (?P=article))? )?(?:(?P<poss>{EN_POSSESSIVE}) )?(?:study )?(?:target|goal)| it)?"
    rf"(?: (?:for |of )?(?P<mid>{EN_DAY})(?= (?:to|by|[0-9])))?"
    rf"(?: back)?(?: (?:(?P<operator>to|by) )?{EN})?(?: (?:for )?{EN_SCOPE})?(?:,? please)?",
    rf"(?:làm ơn |có thể |(?:tôi |mình )?muốn )?"
    rf"(?:(?P<early>hôm nay) )?(?P<verb>khôi phục|đặt lại|đặt|đổi|điều chỉnh|giảm|tăng)"
    rf"(?: mục tiêu(?: học)?(?: (?P<poss>hôm nay|hôm qua|ngày mai|hằng ngày|hàng ngày))?)?"
    rf"(?: (?P<operator>về|lại|xuống|lên|còn|thành|đi|thêm|bớt) {VI})?(?: (?:cho )?{VI_SCOPE})?"
    rf"(?: được không)?",
    rf"(?:{KO_SCOPE}(?:의)?\s*)?(?:공부\s*)?목표(?:를|는)?\s*"
    rf"(?:{KO}\s*(?P<operator>으로|로|만큼)?\s*)?"
    rf"(?P<verb>되돌려|복원해|원래대로\s*설정해|설정해|바꿔|조정해|줄여|낮춰|늘려|높여)"
    rf"(?:\s*(?:줘(?:요)?|주세요|주시겠어요|도 될까요|요))?",
    rf"(?:{KO_SCOPE}\s*)?(?:{KO}\s*(?P<operator>으로|로)\s*)"
    rf"(?P<verb>되돌려|복원해)(?:\s*(?:줘(?:요)?|주세요|요))?",
)))

IMPLICIT_TARGET_PATTERNS = tuple(map(re.compile, (
    rf"(?:(?:{EN_TENTATIVE}|(?:what if|how about) we (?:do|try)) )?{EN} "
    rf"for (?:(?:my|the) )?(?:(?P<poss>{EN_POSSESSIVE}) )?(?:study )?(?:target|goal)(?: {EN_SCOPE})?",
    rf"(?:(?:{EN_TENTATIVE}|(?:can|could|would)) )?(?:(?:my|the) )?(?:(?P<poss>{EN_POSSESSIVE}) )?"
    rf"(?:study )?(?:target|goal)(?: {EN_SCOPE})?(?: (?:be|is|will be|could be|would be|should be) |\s*[:=]\s*){EN}",
)))

TRANSFER_PATTERNS = tuple(map(re.compile, (
    rf"{EN_REQUEST}(?:move|shift|transfer|carry over|roll over) (?:the )?(?:remaining )?{EN}"
    rf"(?: over)?(?: from (?P<source>{EN_DAY}))?(?: to {EN_SCOPE})?(?:,? please)?",
    rf"(?:làm ơn |(?:tôi |mình )?muốn )?(?:chuyển|dời) {VI}(?: còn lại)?(?: từ hôm nay)?"
    rf"(?: sang {VI_SCOPE})?(?: được không)?",
    rf"(?:남은\s*)?{KO}(?:을|은)?\s*(?:{KO_SCOPE}(?:로)?\s*)?"
    rf"(?:미뤄|넘겨|옮겨)(?:\s*(?:줘(?:요)?|주세요|요))?",
    rf"{EN_REQUEST}(?:move|shift|transfer|carry over) (?:the )?(?:remaining )?(?:study )?minutes"
    rf"(?: from (?P<source>{EN_DAY}))?(?: to {EN_SCOPE})?(?:,? please)?",
)))

REPORT_PATTERNS = tuple(map(re.compile, (
    rf"(?:(?P<early>{EN_DAY}),? )?i (?:have )?(?:studied(?: korean)?|completed studying|finished studying)"
    rf" (?:for )?{EN}(?: (?P<scope>{EN_DAY}))?",
    rf"(?:(?P<early>{EN_DAY}),? )?i (?:have )?(?:logged|completed) {EN} of (?:study|studying)"
    rf"(?: (?P<scope>{EN_DAY}))?",
    rf"(?:hôm nay )?(?:tôi |mình )?đã (?:học xong|hoàn thành) {VI}(?: học)?(?: hôm nay)?",
    rf"(?:오늘\s*)?{KO}(?:을|은|\s*동안)?\s*(?:공부를\s*)?(?:완료했어요|공부를?\s*끝냈어요)",
)))

REPORT_WITHOUT_AMOUNT = re.compile(rf"(?:(?P<early>{EN_DAY}),? )?i (?:have )?"
                                   rf"(?:studied(?: korean)?|completed (?:my )?studying|finished studying)"
                                   rf"(?: (?P<scope>{EN_DAY}))?")

FRAGMENT_PATTERNS = tuple(map(re.compile, (
    rf"(?:just |only |for )?{EN_SCOPE}(?: only)?(?:(?P<absolute> would be| will be| could be| should be| is| at)?"
    rf"(?: (?P<operator>to|by))? {EN})?",
    rf"{EN} {EN_SCOPE}",
    rf"(?P<operator>to|by) {EN}(?: (?:for )?{EN_SCOPE})?",
    r"(?P<operator>to|by)(?: (?:that amount|that many minutes))?",
    rf"(?:chỉ )?{VI_SCOPE}(?: (?P<absolute>là|sẽ là) {VI})?",
    rf"{KO_SCOPE}(?:은|는|만|로)?(?:\s*{KO}(?P<absolute>으로|로|이에요|입니다|이요)?)?",
)))

DOWN = {"reduce", "lower", "decrease", "cut", "giảm", "줄여", "낮춰"}
UP = {"increase", "raise", "tăng", "늘려", "높여"}
BACK = {"restore", "set back", "khôi phục", "đặt lại", "되돌려", "복원해", "원래대로 설정해"}
RELATIVE_OPERATORS = {"by", "đi", "thêm", "bớt", "만큼"}
TARGET_PREDICATES = {" will be", " could be", " should be"}
RESUME_TRANSFER = re.compile(r"(?:please )?continue (?:the )?transfer(?: please)?|tiếp tục chuyển|옮기기 계속")
FRAGMENT_CORRECTION = re.compile(rf"^(?:to\b|by\b|{EN_DAY} (?:(?:will|would|could|should) be|is|at)\b|"
                                 rf"[0-9]+(?:\s*{DURATION_UNIT})? (?:or|and) [0-9]+)")

PM_TOPIC = re.compile(r"\b(?:study|studied|studying|progress|summary|report|status|goals?|targets?|quizz?\w*|"
                      r"vocab(?:ulary)?|flashcards?|tiến độ|tổng kết|báo cáo|mục tiêu|từ vựng)\b|"
                      r"(?:공부|학습|진도|요약|보고|목표|퀴즈|단어)")
PM_WHEN = re.compile(r"\b(?:today|yesterday|tomorrow|hôm nay|hôm qua|ngày mai)\b|오늘|어제|내일")
QUERY_CUE = re.compile(r"^(?:how|what|where|which|did|have|has|am|are|is|can|could|would|show|tell|give|any)\b|"
                       r"\b(?:cho (?:tôi|mình) xem|bao nhiêu|đạt chưa)\b|얼마|어때|했나|됐나|달성")
FACT_QUERY = re.compile(r"^(?:(?:can|could|would) you )?(?:please )?"
                       r"(?:how|what|did|have|has|am|are|is|was|show|tell|give|summarize)\b")
MUTATION_CUE = re.compile(r"\b(?:record|log|enter|report|count|add|set|change|update[ds]?|adjust|lower|raise|reduce|increase|"
                          r"decrease|cut|trim|cap|bring|bump|shave|dial|tweak|move|shift|transfer|carry over|roll over|"
                          r"ghi nhận|điều chỉnh|dời|chuyển|giảm|tăng)\b|기록|설정|바꿔|조정|줄여|미뤄|옮겨")
STUDY_ACTIVITY = re.compile(r"\b(?:study|review|practice|revise|read|listen|learn|học|ôn|luyện)\b|공부|학습|복습|연습")
COMPLETED_ACTIVITY = re.compile(r"\b(?:studied|practiced|practised|reviewed|revised|learned|learnt|listened|"
                                r"completed|finished|spent|logged|đã)\b|(?:했[어요다]|했습|마쳤|완료)")
FUTURE_ACTIVITY = re.compile(rf"\b(?:{EN_PLAN}|hoping to|have to|aim to) "
                             r"(?:study|review|practice|practise|revise|read|listen|learn)\b")
SEMANTIC_TRANSFER = re.compile(r"\b(?:roll|carry|push) (?:the )?(?:remaining\b|rest\b|[0-9])[^.!?;]*?\bover\b|"
                               r"\b(?:defer|postpone) (?:the )?(?:rest|remaining)\b")
ALTERNATIVES = re.compile(r"\b(?:or|versus|hoặc|hay là)\b|아니면|또는")
NUMBER = re.compile(r"[0-9]+(?:[.,][0-9]+)?")
SEMANTIC_OTHER_DAY = re.compile(rf"\b(?:tomorrow|{OTHER_CALENDAR_DAY}|{WEEKDAY}|this (?:week|month|year)|"
                                r"(?:last|next) year|the day (?:before yesterday|after tomorrow))\b|ngày mai|내일")
INFERRED_CONTROL = re.compile(r"^(?:(?:please|just|could you|can you|would you|i want to) ){0,2}"
                              r"(?:approve|reject|confirm|discard|cancel)\b|"
                              r"\b(?:approve|reject|confirm|discard|cancel) (?:the |my |that |this )?"
                              r"(?:proposal|draft|adjustment)\b")
SEMANTIC_NEGATION = re.compile(r"\b(?:avoid|without) (?:logging|recording|quizzing|reporting|changing|adjusting|"
                               r"moving)\b|\b(?:chẳng|chớ)\b|하지\s*말")
OUTSIDE_PM = re.compile(r"\b(?:delete|erase|wipe|export|reset) (?:all |my |the )?"
                        r"(?:data|history|logs?|reports?|database|account)\b|"
                        r"\b(?:recurring|weekly|monthly) (?:goal|target)\b|"
                        r"\b(?:create|set|schedule) (?:a |the |my )?(?:alarm|reminder)\b")
SPECIAL_REQUESTS = (
    ("focus", re.compile(r"what should i (?:focus on|do|study|work on)(?: today)?|where should i start(?: today)?|"
                         r"오늘\s*뭐(?:부터)?\s*(?:할까|하지|해야)(?:요)?|"
                         r"(?:hôm nay )?(?:tôi |mình )?nên (?:tập trung vào|làm|học) gì(?: hôm nay)?")),
    ("active_quiz", re.compile(r"(?:please,? )?(?:(?:quiz|test) me in (?:korean|hangul)|"
                               r"(?:give me (?:an? )?)?(?:active|spelling|writing|production|hangul) quiz)(?: please)?|"
                               r"한글로\s*(?:퀴즈|테스트)(?:\s*(?:내줘|주세요))?|받아쓰기\s*퀴즈|"
                               r"kiểm tra (?:chính tả|từ vựng bằng tiếng hàn)")),
    ("sentence_quiz", re.compile(r"(?:please,? )?(?:quiz me (?:with (?:a )?(?:sentence|example)s?|in context)|"
                                 r"(?:give me (?:an? )?)?(?:sentence|contextual) (?:vocabulary )?quiz)(?: please)?|"
                                 r"문장(?:으로)?\s*퀴즈(?:\s*(?:내줘|주세요))?|kiểm tra từ vựng (?:bằng câu|theo ngữ cảnh)")),
)


def semantic_special_intent(text):
    """Recognize explicit local quiz modes and focus without semantic transport."""
    words = request_body(normalized(text).strip(" .!?。？！"))
    return next((kind for kind, pattern in SPECIAL_REQUESTS if pattern.fullmatch(words)), None)


def _transfer_cue(words, semantic):
    return TRANSFER_WORD.search(words) or (semantic and SEMANTIC_TRANSFER.search(words))


def semantic_request_like(text):
    """Keep a plausible PM request from being consumed as a short quiz answer."""
    words = request_body(normalized(text).strip())
    return bool((PM_TOPIC.search(words) and (PM_WHEN.search(words) or QUERY_CUE.search(words) or "?" in words
                                            or "？" in words or MUTATION_CUE.search(words)))
                or DURATION.search(words))


def _semantic_clause_operation(piece):
    piece = re.sub(r"^(?:then|also|and then|and also) ", "", piece)
    if known := clause_action(piece):
        return known["intent"] != CHAT
    return bool(MUTATION_CUE.search(piece) or (PM_TOPIC.search(piece) and FACT_QUERY.search(piece))
                or (MENTIONS_UNIT.search(piece) and COMPLETED_ACTIVITY.search(piece))
                or semantic_special_intent(piece) in {"active_quiz", "sentence_quiz"})


def _semantic_rejection(words, pieces, *, target, study, transfer):
    """Find explicit evidence against fallback, independently of full-message grammar coverage."""
    if CONTROL_PREFIX.search(words) or INFERRED_CONTROL.search(words) or words.startswith("/"):
        return {"reason": "out_of_scope"}
    if TIMER.search(words) or OUTSIDE_PM.search(words):
        return {"reason": "out_of_scope"}
    mentions_duration = MENTIONS_UNIT.search(words)
    mutation = MUTATION_CUE.search(words)
    topic = PM_TOPIC.search(words)
    if (NEGATION.search(words) or SEMANTIC_NEGATION.search(words)) and (topic or transfer or mentions_duration):
        return {"reason": "negated"}
    for piece in pieces:
        activity = STUDY_ACTIVITY.search(piece)
        if FUTURE_ACTIVITY.search(piece) or (activity and PLANNED.search(piece) and not QUERY_CUE.search(piece)
                                              and not _transfer_cue(piece, True) and not TARGET_WORD.search(piece)
                                              and not COMPLETED_ACTIVITY.search(piece)):
            return {"reason": "planned"}
        other_day = SEMANTIC_OTHER_DAY.search(piece)
        if not (other_day or NON_TODAY.search(piece)):
            continue
        if TARGET_WORD.search(piece) and (MUTATION_CUE.search(piece) or MENTIONS_UNIT.search(piece)
                                         and not FACT_QUERY.search(piece)):
            return {"reason": "target_scope"}
        if _transfer_cue(piece, True):
            if OTHER_TRANSFER_DAY.search(piece) or (other_day and other_day[0] not in {"tomorrow", "ngày mai", "내일"}):
                return {"reason": "transfer_scope"}
            continue
        if (activity or COMPLETED_ACTIVITY.search(piece)) and MENTIONS_UNIT.search(piece) and not QUERY_CUE.search(piece):
            return {"reason": "report_scope"}
        if other_day and PM_TOPIC.search(piece) and QUERY_CUE.search(piece):
            return {"reason": "out_of_scope"}
    completed = COMPLETED_ACTIVITY.search(words)
    multiple_numbers = len(NUMBER.findall(words)) > 1
    alternatives = ALTERNATIVES.search(words)
    duration_request = mentions_duration and (target or study or transfer or mutation or completed
                                              or not QUERY_CUE.search(words))
    if (duration_request and (alternatives or multiple_numbers)) or (topic and alternatives and multiple_numbers):
        report = not (target or transfer or TARGET_WORD.search(words)) and completed
        return {"report": True} if report else {}
    if len(pieces) > 1 and (mentions_duration or target or transfer or topic and mutation):
        # Grounded legacy compounds are handled before this check. A partly
        # matched compound must not be reduced to a different single operation.
        if sum(_semantic_clause_operation(piece) for piece in pieces) > 1:
            return {}
    return None


def _slots(match):
    fields = match.groupdict()
    slots = {}
    if fields.get("minutes") is not None:
        slots["minutes"] = int(fields["minutes"])
    scopes = set()
    for field in ("scope", "early", "mid", "poss"):
        word = fields.get(field)
        if word:
            if re.fullmatch(EN_DATE, word):
                scopes.add(word.removeprefix("on "))
            else:
                scopes.add(SCOPES.get(word.removesuffix("'s"), "recurring"))
    if scopes:
        slots["scope"] = scopes.pop() if len(scopes) == 1 else "conflicting"
    return slots


def duration_candidate(text, known=None, *, allow_bare_fragment=False, semantic=False):
    if not isinstance(text, str) or not 1 <= len(text) <= 2000:
        return None
    input_words = normalized(text).strip(" .!?。？！")
    words = request_body(input_words)
    framed = words != input_words
    correction = bool(PREFIX.match(words))
    words = PREFIX.sub("", words, count=1)
    words = INFLECTED_REQUEST.sub(lambda match: match[1] + INFLECTED_EN_VERBS[match[2]], words, count=1)
    # Existing literal controls and fully matched multi-intent requests keep their contract.
    kinds = {item["intent"] for item in known or []}
    if kinds == {RECOVER} and "remaining_minutes" in known[0]:
        # The exact standalone transfer rule already grounds both slots. Persist it
        # so the dispatcher can collect the completed total and require a number.
        return Candidate(TRANSFER, {"minutes": known[0]["remaining_minutes"], "scope": known[0]["when"]}, correction)
    framed_report = framed and kinds == {CHAT, REPORT}
    if kinds and not (kinds <= {REPORT, CLARIFY} or kinds == {RECOVER} and correction or framed_report):
        return None
    duration = bool(DURATION.search(words))
    target = bool(TARGET_WORD.search(words) and CHANGE_WORD.search(words))
    study = bool(STUDY_WORD.search(words))
    transfer = bool(_transfer_cue(words, semantic))
    if TIMER.search(words) and (duration or CHANGE_WORD.search(words)):
        return Candidate(UNSUPPORTED, {"reason": "out_of_scope"}, correction)
    if CANCEL_TODAY.fullmatch(words) and not any(mark in text for mark in "?？"):
        return Candidate(UNSUPPORTED, {"reason": "negated", "cancel_today": True}, correction)
    if NEGATION.search(words) and (target or duration and (study or transfer or CHANGE_WORD.search(words))):
        slots = {"reason": "negated"}
        if correction and study and not target and not transfer:
            slots["report"] = True
        return Candidate(UNSUPPORTED, slots, correction)
    # A bounded explanation can supply today's scope after a fully matched target request.
    # Keep the complete utterance for every other parser and rejection check.
    context = TARGET_CONTEXT.search(words) if target else None
    target_words = words[:context.start()] if context else words
    for pattern in TARGET_PATTERNS:
        match = pattern.fullmatch(target_words)
        if not match or not (target or match["minutes"] or match["verb"] in BACK):
            continue
        verb, operator = match["verb"], match["operator"]
        direction = "down" if verb in DOWN else "up" if verb in UP else "set"
        kind = RESTORE if verb in BACK or " back" in target_words else ABSOLUTE
        if operator in RELATIVE_OPERATORS:
            if kind == RESTORE or direction == "set" or (operator == "thêm" and direction == "down"
                                                         or operator == "bớt" and direction == "up"):
                return Candidate(UNSUPPORTED, {}, correction)
            kind = RELATIVE
        elif not operator and match["minutes"] and not target:
            # An unqualified number supplies no target or operator.
            return Candidate(UNSUPPORTED, {}, correction)
        slots = _slots(match)
        if context:
            slots.setdefault("scope", "today")
        return Candidate(kind, {**slots, "direction": direction,
                                **({"needs_operator": True} if not operator and direction != "set" else {})}, correction)
    for pattern in IMPLICIT_TARGET_PATTERNS:
        if match := pattern.fullmatch(words):
            return Candidate(ABSOLUTE, {**_slots(match), "direction": "set"}, correction)
    for pattern in TRANSFER_PATTERNS:
        if match := pattern.fullmatch(words):
            if match.groupdict().get("source") not in {None, "today"}:
                return Candidate(UNSUPPORTED, {"reason": "transfer_scope"}, correction)
            return Candidate(TRANSFER, _slots(match), correction)
    question = any(mark in text for mark in "?？")
    if not question:
        for pattern in REPORT_PATTERNS:
            if match := pattern.fullmatch(words):
                slots = _slots(match)
                scope = slots.pop("scope", "today")
                if scope != "today":
                    return Candidate(UNSUPPORTED, {"reason": "report_scope"}, correction)
                if not known or correction or framed:
                    return Candidate(REPORT, slots, correction)
        if match := REPORT_WITHOUT_AMOUNT.fullmatch(words):
            slots = _slots(match)
            if slots.get("scope", "today") != "today":
                return Candidate(UNSUPPORTED, {"reason": "report_scope"}, correction)
            return Candidate(REPORT, slots, correction)
        for pattern in FRAGMENT_PATTERNS:
            if match := pattern.fullmatch(words):
                slots = _slots(match)
                fields = match.groupdict()
                if fields.get("operator") or fields.get("absolute"):
                    slots["operator"] = fields.get("operator") or "to"
                if fields.get("absolute") in TARGET_PREDICATES:
                    slots["target_predicate"] = True
                return Candidate(FRAGMENT, slots, correction)
        if RESUME_TRANSFER.fullmatch(words):
            return Candidate(FRAGMENT, {"resume_transfer": True}, correction)
        if (correction or allow_bare_fragment) and (match := re.fullmatch(BARE_DURATION, words)):
            slots = _slots(match)
            if not correction:
                slots["bare"] = True
            return Candidate(FRAGMENT, slots, correction)
    if correction and duration and FRAGMENT_CORRECTION.match(words):
        return Candidate(UNSUPPORTED, {}, correction)
    # Reject unsafe study readings with the original evidence still available to the dispatch path.
    # In a compound request, a plan to move minutes is distinct from a plan to study.
    pieces = clauses(words)
    for piece in pieces:
        if TARGET_WORD.search(piece) and CHANGE_WORD.search(piece) and NON_TODAY.search(piece):
            return Candidate(UNSUPPORTED, {"reason": "target_scope"}, correction)
        piece_study = MENTIONS_UNIT.search(piece) and (STUDY_WORD.search(piece) or IMPERATIVE.search(piece))
        if piece_study and PLANNED_STUDY.search(piece):
            return Candidate(UNSUPPORTED, {"reason": "planned"}, correction)
        if _transfer_cue(piece, semantic):
            if OTHER_TRANSFER_DAY.search(piece):
                return Candidate(UNSUPPORTED, {"reason": "transfer_scope"}, correction)
            continue
        if not piece_study:
            continue
        if PLANNED.search(piece) or IMPERATIVE.search(piece):
            return Candidate(UNSUPPORTED, {"reason": "planned"}, correction)
        if NON_TODAY.search(piece):
            return Candidate(UNSUPPORTED, {"reason": "report_scope"}, correction)
        if UNCERTAIN_STUDY.search(piece):
            return Candidate(UNSUPPORTED, {"report": True}, correction)
    # Legacy inference can safely draft a compound report with a separately matched
    # transfer clause. Its evidence validator already checks each numeric slot.
    if study and transfer and any("remaining_minutes" in (clause_action(piece) or {}) for piece in pieces):
        return None
    if semantic:
        blocked = _semantic_rejection(words, pieces, target=target, study=study, transfer=transfer)
        return Candidate(UNSUPPORTED, blocked, correction) if blocked is not None else None
    if (not known or kinds == {CLARIFY}) and (target or duration and CHANGE_WORD.search(words)
                      or duration and (study or transfer) and len(re.findall(r"[0-9]+", words)) > 1
                      or duration and (transfer and not study or TARGET_WORD.search(words))):
        return Candidate(UNSUPPORTED, {"report": True} if study and not target and not transfer else {}, correction)
    return None
