"""Local DM wording. Goal values and proposal amounts come from domain services."""
import re
from dataclasses import dataclass

from dm_intents import GREETINGS, OBSTACLE, QUERY, QUIZ, RECOVER, REPORT, THANKS, clause_action, clauses, normalized
from time_utils import following_day


@dataclass(frozen=True)
class AdjustmentPrompt:
    text: str
    proposal_id: int


def language(text):
    words = normalized(text[:2000]) if isinstance(text, str) else ""
    if re.search(r"[가-힣]", words):
        return "ko"
    if re.search(r"[ăâđêôơư\u1ea0-\u1ef9]|\b(?:tôi|mai|hôm|phút|hàn|chào|hơi|bận|giờ)\b", words):
        return "vi"
    return "en"


def say(lang, en, vi, ko):
    return {"en": en, "vi": vi, "ko": ko}[lang]


def social_reply(lang, text):
    words = normalized(text).strip(" .!?。？！")
    if re.fullmatch(GREETINGS, words):
        return say(lang, "Hi! How can I help with your studying today?",
                   "Chào bạn! Hôm nay mình có thể giúp gì cho việc học của bạn?",
                   "안녕하세요! 오늘 공부에 무엇을 도와드릴까요?")
    if re.fullmatch(THANKS, words):
        return say(lang, "You're welcome!", "Không có gì!", "별말씀을요!")


def with_slash_fallback_notice(lang, reply):
    notice = say(lang, "Please use slash commands as LLM fallback is failed",
                 "Vui lòng dùng lệnh gạch chéo vì LLM không xử lý được yêu cầu.",
                 "LLM이 요청을 처리하지 못했어요. 슬래시 명령어를 사용해 주세요.")
    return f"{reply}\n{notice}"


def clarification(lang, text):
    words = normalized(text) if isinstance(text, str) and len(text) <= 2000 else ""
    for piece in clauses(words):
        known = clause_action(piece)
        if known and 0 < known.get("remaining_minutes", 0) <= 1440:
            n = known["remaining_minutes"]
            return say(lang, f"Are you asking to move {n} minutes to tomorrow? How many minutes did you actually study today?",
                       f"Bạn muốn chuyển {n} phút sang ngày mai phải không? Hôm nay bạn đã học tổng cộng bao nhiêu phút?",
                       f"{n}분을 내일로 미루고 싶으신가요? 오늘 실제로 공부한 시간은 총 몇 분인가요?")
    if re.search(r"[0-9]|phút|minutes?|분|mai|tomorrow|내일", words):
        return say(lang, "Would you like to record a daily total or move time to tomorrow? "
                   "Please give today's studied minutes and the minutes to move separately.",
                   "Hôm nay bạn đã học tổng cộng bao nhiêu phút? Nếu muốn dời phần còn lại, hãy cho biết riêng số phút muốn chuyển sang ngày mai.",
                   "오늘 공부한 시간은 총 몇 분인가요? 내일로 미루고 싶은 시간이 있다면 몇 분인지 따로 알려 주세요.")
    return say(lang, "Would you like to log study time, check your progress, or change today's plan? "
               "For example, say “today's total is 20 minutes”, “how am I doing?” or “finish tomorrow”.",
               "Bạn muốn ghi thời gian đã học, xem tiến độ hay điều chỉnh kế hoạch? Ví dụ: “Hôm nay tôi học 20 phút”.",
               "공부 시간을 기록할까요, 진도를 확인할까요, 아니면 계획을 조정할까요? 예를 들어 “오늘 20분 공부했어요”라고 보내 주세요.")


def semantic_clarification(lang, text, reason):
    words = normalized(text[:2000])
    if reason == "state_changed":
        return say(lang, "Your plan or pending request changed. Check /summary and send the update again.",
                   "Kế hoạch hoặc yêu cầu đang chờ đã thay đổi. Xem /summary rồi gửi lại yêu cầu.",
                   "계획 또는 대기 중인 요청이 바뀌었어요. /summary를 확인하고 요청을 다시 보내 주세요.")
    if reason == "unclear_operator":
        return dialogue_reply(lang, "operator")
    if reason == "ungrounded_day":
        return say(lang, "Which KST day did you mean? Use /summary to view today's plan.",
                   "Bạn muốn nói đến ngày nào theo giờ Hàn Quốc? Dùng /summary để xem kế hoạch hôm nay.",
                   "한국 시간 기준으로 어느 날짜인가요? 오늘 계획은 /summary에서 볼 수 있어요.")
    if reason in {"ungrounded_duration", "ambiguous_duration"}:
        return say(lang, "Please give one explicit duration and say whether it is completed time, a target, or a transfer.",
                   "Hãy nêu một thời lượng và cho biết đó là thời gian đã học, mục tiêu hay thời gian muốn chuyển.",
                   "시간을 하나만 알려 주시고, 실제 공부 시간인지, 목표인지, 옮길 시간인지 밝혀 주세요.")
    if re.search(r"\b(?:quizz?\w*|vocab\w*|flashcards?)\b|퀴즈|단어|từ vựng", words):
        return say(lang, "Use /quiz to start a vocabulary quiz.", "Dùng /quiz để bắt đầu kiểm tra từ vựng.",
                   "/quiz로 단어 퀴즈를 시작할 수 있어요.")
    if re.search(r"\b(?:summary|progress|status|tally|rundown|overview|how (?:much|many|long)|reach|on track|"
                 r"(?:show|pull up|view|display|see|read|check)\b[^.!?]{0,72}\b(?:study|report|goal|target|total))\b|"
                 r"진도|현황|얼마나|몇\s*분.{0,30}(?:알려|했[는나]|공부)|달성|tiến độ|tổng kết|bao lâu|đạt mục tiêu", words):
        return say(lang, "Use /summary to see today's reported study time and target.",
                   "Dùng /summary để xem thời gian đã báo cáo và mục tiêu hôm nay.",
                   "/summary에서 오늘 공부 기록과 목표를 볼 수 있어요.")
    if re.search(r"\b(?:target|goal|study plan|move|shift|transfer|carry over|tomorrow)\b|목표|내일|mục tiêu|ngày mai", words):
        return say(lang, "For a daily adjustment, say “set today's target to 30 minutes” or use /recover to request a smaller target.",
                   "Để đổi mục tiêu hôm nay, hãy nêu mức mới hoặc dùng /recover để xin mục tiêu thấp hơn.",
                   "오늘의 새 목표를 분으로 말해 주세요. 목표를 낮추려면 /recover를 사용할 수도 있어요.")
    if re.search(r"\b(?:stud\w*|practi[cs]\w*|report\w*|minutes?)\b|공부|분|học|phút", words):
        return say(lang, "How many minutes did you complete today? Use /report to record that total.",
                   "Hôm nay bạn đã học bao nhiêu phút? Dùng /report để ghi tổng số phút đó.",
                   "오늘 몇 분을 공부했나요? /report로 총 시간을 기록할 수 있어요.")
    return say(lang, "What would you like to do? Use /summary for progress, /report for completed study, or /quiz for vocabulary.",
               "Bạn muốn làm gì? Dùng /summary để xem tiến độ, /report để ghi giờ học, hoặc /quiz để ôn từ.",
               "무엇을 할까요? 진도는 /summary, 공부 기록은 /report, 단어 퀴즈는 /quiz를 사용해 주세요.")


def unchanged_total(lang, minutes):
    return say(lang, f"{minutes} minutes is already recorded as today's total, so nothing changed.",
               f"Tổng hôm nay đã là {minutes} phút rồi, không có gì thay đổi.",
               f"오늘 총 {minutes}분이 이미 기록되어 있어요. 바뀐 것은 없어요.")


def obstacle(lang, reason):
    return {"tired": say(lang, "tired", "mệt", "피곤함"), "busy": say(lang, "busy", "bận", "바쁨"),
            "other": say(lang, "other", "trở ngại khác", "기타 어려움")}[reason]


def domain_message(lang, error):
    message = str(error)
    if "approved carryover" in message:
        return say(lang, message, "Hôm nay có thời gian đã được chuyển theo đề xuất được duyệt. Không thể đổi mục tiêu hôm nay.",
                   "오늘 계획에 이미 승인된 이월 시간이 있어 오늘 목표를 변경할 수 없어요.")
    if "/setgoal" in message:
        return say(lang, message, "Hãy tạo mục tiêu trước bằng /setgoal.", "/setgoal로 목표를 먼저 만들어 주세요.")
    if "No pending proposal" in message:
        return say(lang, message, "Không tìm thấy đề xuất đó đang chờ duyệt trong hôm nay.", "오늘 승인 대기 중인 해당 제안이 없어요.")
    if "already meets" in message or "no remaining target" in message:
        return say(lang, message, "Bạn đã đạt mục tiêu hôm nay. Không còn phút nào để chuyển.", "오늘 목표를 달성해 미룰 시간이 없어요.")
    if message.startswith("Report progress first"):
        # A flashcard quiz checks a logged study session, so it needs today's total; active practice doesn't.
        return say(lang, "Flashcards check a study session you've logged, so tell me today's total first "
                         "(for example “today's total is 20 minutes”), then say “quiz me” again. "
                         "Want to practice right now? Say “quiz me in Korean”: that quiz doesn't need a log.",
                   "Thẻ từ dùng để kiểm tra buổi học bạn đã ghi, nên hãy gửi tổng số phút hôm nay trước "
                   "(ví dụ “hôm nay tôi học 20 phút”). Muốn luyện ngay? Hãy nói “kiểm tra chính tả”.",
                   "단어 퀴즈는 기록한 공부를 확인하는 거라서, 오늘 공부한 총시간을 먼저 알려 주세요 "
                   "(예: “오늘 20분 공부했어요”). 바로 연습하고 싶다면 “한글로 퀴즈”라고 해 주세요.")
    if "first" in message and ("total" in message or "progress" in message.lower()):
        return say(lang, message, "Bạn đã học bao nhiêu phút hôm nay? Hãy gửi tổng số phút trước.", "오늘 공부한 총시간을 먼저 알려 주세요.")
    if "fit tomorrow" in message:
        return say(lang, message, "Số phút còn lại không phù hợp với mục tiêu ngày mai. Bạn muốn điều chỉnh thế nào?",
                   "남은 시간이 내일 목표에 맞지 않아요. 어떻게 조정할까요?")
    return say(lang, message, "Không thể áp dụng yêu cầu này cho kế hoạch hiện tại. Bạn hãy kiểm tra tiến độ và gửi lại yêu cầu.",
               "현재 계획에 이 요청을 적용할 수 없어요. 진도를 확인하고 다시 요청해 주세요.")


def draft_reply(lang, actions, plan, prior, remaining, day, number):
    parts = []
    for item in actions:
        kind = item["intent"]
        if kind == REPORT:
            minutes, target, title = item["minutes"], plan["target"], plan["title"]
            part = say(lang, f"record {minutes} minutes as today's total for {title} (target {target})",
                       f"hôm nay bạn đã học {minutes}/{target} phút cho mục tiêu {title}",
                       f"오늘 {title} 목표 {target}분 중 {minutes}분을 공부하셨고")
            if prior:
                previous = prior["minutes"]
                part += say(lang, f" (currently {previous})", f" (hiện đã ghi {previous} phút)", f" (현재 기록 {previous}분)")
        elif kind == OBSTACLE:
            reason = obstacle(lang, item["reason"])
            vi = f"bạn thấy {reason}" if item["reason"] == "tired" else f"bạn gặp trở ngại ({reason})"
            part = say(lang, f"note the obstacle ({reason})", vi, f"어려움은 {reason}")
        elif kind == RECOVER and item["when"] == "tomorrow":
            date = following_day(day)
            if remaining is None:
                part = say(lang, f"propose moving the remaining minutes to tomorrow ({date})",
                           f"bạn muốn chuyển phần còn lại sang ngày mai ({date})", f"남은 시간을 내일({date})로 미루기")
            else:
                part = say(lang, f"propose moving the remaining {remaining} minutes to tomorrow ({date})",
                           f"bạn muốn chuyển {remaining} phút còn lại sang ngày mai ({date})",
                           f"남은 {remaining}분을 내일({date})로 미루기")
        elif kind == RECOVER:
            part = say(lang, "propose a smaller target for today", "bạn muốn giảm mục tiêu hôm nay", "오늘 목표 줄이기")
        elif kind == QUIZ:
            part = say(lang, "start a vocabulary quiz", "bạn muốn kiểm tra từ vựng", "단어 퀴즈 시작")
        elif kind == QUERY:
            period = item["day"]
            part = say(lang, f"show progress for {period}", "xem tiến độ " + ("hôm nay" if period == "today" else "hôm qua"),
                       ("오늘" if period == "today" else "어제") + " 진도 확인")
        parts.append(part)
    return say(lang, "Did I understand you correctly? You'd like me to " + ", and ".join(parts)
               + f". Reply yes to go ahead or no to cancel (or “confirm #{number}” / “discard #{number}”). "
               "Any plan change needs a separate approval.",
               "Tôi hiểu là " + ", ".join(parts) + f". Đúng vậy không? Trả lời “đúng” để ghi nhận hoặc “không” để hủy "
               f"(hoặc “xác nhận #{number}” / “hủy #{number}”). Bạn sẽ duyệt riêng trước khi kế hoạch thay đổi.",
               "이렇게 이해했어요. " + ", ".join(parts) + f". 맞으면 “네”, 아니면 “아니요”라고 답해 주세요 "
               f"(또는 “확인 #{number}” / “취소 #{number}”). 계획 변경은 별도로 승인해 주세요.")


def proposal_reply(lang, proposal, *, numbered=False):
    number, target = proposal["id"], proposal["proposed_target"]
    if "remaining" in proposal:
        remaining, date, future = proposal["remaining"], proposal["next_day"], proposal["next_target"]
        vi = f"Chuyển {remaining} phút còn lại sang ngày mai ({date})? Mục tiêu hôm nay sẽ là {target} phút, ngày mai là {future} phút."
        ko = f"남은 {remaining}분을 내일({date})로 미룰까요? 오늘 목표는 {target}분, 내일 목표는 {future}분이 됩니다."
    elif proposal.get("explicit_target"):
        old = proposal["original_target"]
        vi = f"Đổi mục tiêu hôm nay từ {old} thành {target} phút? Mục tiêu hằng ngày vẫn giữ nguyên."
        ko = f"오늘 목표를 {old}분에서 {target}분으로 변경할까요? 매일의 목표는 그대로예요."
    else:
        vi = f"Giảm mục tiêu hôm nay xuống {target} phút?"
        ko = f"오늘 목표를 {target}분으로 줄일까요?"
    if numbered:
        return say(lang, f"Proposal #{number}. {proposal['explanation']} Reply “approve #{number}” to apply or “cancel” to discard.",
                   f"Đề xuất #{number}. {vi} Gửi “đồng ý #{number}” để duyệt hoặc “hủy” để hủy.",
                   f"제안 #{number}. {ko} 적용하려면 “승인 #{number}”, 취소하려면 “취소”라고 답해 주세요.")
    return say(lang, f"Proposal #{number}: {proposal['explanation']} Reply approve or reject "
               f"(or “approve #{number}” / “reject #{number}”).",
               f"Đề xuất #{number}. {vi} Gửi “đồng ý” để duyệt hoặc “không” để từ chối "
               f"(hoặc “đồng ý #{number}” / “từ chối #{number}”). "
               "Bạn cũng có thể dùng Reply trên chính tin nhắn này và trả lời “được chứ” để duyệt.",
               f"제안 #{number}. {ko} “승인” 또는 “거절”이라고 답해 주세요 (또는 “승인 #{number}” / “거절 #{number}”).")


def dialogue_reply(lang, key, *, number=None, minutes=None):
    responses = {
        "target_day": ("Which day is this for? Reply “today” to specify today's target (KST).",
                       "Bạn muốn đổi mục tiêu ngày nào? Hãy trả lời “hôm nay” theo giờ Hàn Quốc.",
                       "어느 날의 목표를 바꿀까요? 한국 시간 기준으로 오늘이면 “오늘”이라고 답해 주세요."),
        "transfer_day": ("Do you want to move those minutes from today to tomorrow (KST)? Reply “tomorrow” to specify.",
                         "Bạn muốn chuyển số phút đó từ hôm nay sang ngày mai theo giờ Hàn Quốc? Hãy trả lời “ngày mai”.",
                         "한국 시간 기준으로 오늘 시간을 내일로 옮길까요? “내일”이라고 답해 주세요."),
        "target_scope": ("I can only propose changes to today's KST target.",
                         "Tôi chỉ có thể đề xuất thay đổi mục tiêu hôm nay theo giờ Hàn Quốc.",
                         "한국 시간 기준으로 오늘 목표만 변경을 제안할 수 있어요."),
        "recurring_scope": ("I can propose a target for today here. Use /setgoal to change the recurring goal.",
                            "Ở đây tôi có thể đề xuất mục tiêu hôm nay. Dùng /setgoal để đổi mục tiêu hằng ngày.",
                            "여기서는 오늘 목표를 제안할 수 있어요. 매일의 목표는 /setgoal로 변경해 주세요."),
        "report_scope": ("I can only record completed study for today's KST plan.",
                         "Tôi chỉ có thể ghi thời gian đã học hôm nay theo giờ Hàn Quốc.",
                         "한국 시간 기준으로 오늘 공부한 시간만 기록할 수 있어요."),
        "transfer_scope": ("I can propose moving today's remaining minutes to tomorrow.",
                           "Tôi có thể đề xuất chuyển số phút còn lại hôm nay sang ngày mai.",
                           "오늘 남은 시간을 내일로 옮기는 제안을 할 수 있어요."),
        "minutes": ("How many minutes should I use for this request?",
                    "Bạn muốn dùng bao nhiêu phút cho yêu cầu này?", "이 요청에 몇 분을 적용할까요?"),
        "report_minutes": ("How many minutes did you complete today?",
                           "Hôm nay bạn đã học được bao nhiêu phút?", "오늘 몇 분 동안 공부했나요?"),
        "report_minutes_explicit": ("How many minutes did you complete today? Reply with “I studied” and the number of minutes.",
                                    "Hôm nay bạn đã học được bao nhiêu phút? Hãy ghi rõ số phút đã học.",
                                    "오늘 몇 분 동안 공부했나요? 공부한 시간을 문장으로 알려 주세요."),
        "operator": ("What should the new target be, or by how many minutes should it change? For example, “to 20 minutes” or “by 5 minutes”.",
                     "Mục tiêu mới là bao nhiêu phút, hoặc cần thay đổi bao nhiêu phút? Hãy nêu rõ cả yêu cầu.",
                     "목표를 몇 분으로 또는 몇 분만큼 변경할까요? 요청을 구체적으로 다시 알려 주세요."),
        "operator_with_minutes": (f"Should I change the target to {minutes} minutes or by {minutes} minutes? Reply “to” or “by”.",
                                  f"Bạn muốn đổi mục tiêu thành {minutes} phút hay thay đổi thêm/bớt {minutes} phút? Hãy nêu rõ cách đổi.",
                                  f"목표를 {minutes}분으로 바꿀까요, 아니면 {minutes}분만큼 조정할까요? 변경 방식을 알려 주세요."),
        "report_first": ("Please record today's completed study total first. Then reply “continue transfer”.",
                         "Hãy ghi tổng số phút đã học hôm nay, sau đó trả lời “tiếp tục chuyển”.",
                         "오늘 공부한 총시간을 먼저 기록한 다음 “옮기기 계속”이라고 답해 주세요."),
        "transfer_continue": ("Your transfer request is ready to review. Reply “continue transfer”.",
                              "Yêu cầu chuyển thời gian đã đủ thông tin. Hãy trả lời “tiếp tục chuyển”.",
                              "옮기기 요청에 필요한 내용을 모두 받았어요. “옮기기 계속”이라고 답해 주세요."),
        "confirm": (f"Proposal #{number} is waiting. Reply “approve #{number}” to apply or “cancel” to discard.",
                    f"Đề xuất #{number} đang chờ. Gửi “đồng ý #{number}” để duyệt hoặc “hủy” để hủy.",
                    f"제안 #{number}이 대기 중이에요. 적용하려면 “승인 #{number}”, 취소하려면 “취소”라고 답해 주세요."),
        "stale": ("The pending request expired or the plan changed. Please send the full request again.",
                  "Yêu cầu đã hết hạn hoặc kế hoạch đã thay đổi. Hãy gửi lại đầy đủ yêu cầu.",
                  "요청이 만료되었거나 계획이 변경되었어요. 요청 전체를 다시 보내 주세요."),
        "cancelled": ("Request cancelled.", "Đã hủy yêu cầu.", "요청을 취소했어요."),
        "conflict": ("Those details conflict with the pending request. Please restate the intended change.",
                     "Thông tin này khác với yêu cầu đang chờ. Hãy nêu lại thay đổi bạn muốn.",
                     "대기 중인 요청과 내용이 달라요. 원하는 변경 사항을 다시 알려 주세요."),
        "unbound": ("Is that today's target or your completed study total? Please state which one you mean.",
                    "Đó là mục tiêu hôm nay hay tổng thời gian đã học? Hãy nói rõ ý bạn.",
                    "오늘 목표인가요, 실제 공부한 시간인가요? 어느 쪽인지 알려 주세요."),
        "out_of_scope": ("I can help with study records and daily targets here.",
                         "Ở đây tôi có thể giúp ghi thời gian học và đặt mục tiêu hôm nay.",
                         "여기서는 공부 기록과 오늘 목표를 도와드릴 수 있어요."),
        "negated": ("Okay. I left your study records and plan as they were.",
                    "Được. Kế hoạch và thời gian học đã ghi vẫn giữ nguyên.",
                    "네. 공부 기록과 계획은 그대로예요."),
        "planned": ("To propose a plan change, tell me the new target and which day it applies to.",
                    "Để đề xuất đổi kế hoạch, hãy cho biết mục tiêu mới và ngày áp dụng.",
                    "계획 변경을 제안하려면 새 목표와 적용할 날짜를 알려 주세요."),
        "unsupported": ("I couldn't identify a single study-time request. Please state the action, day, and amount you want.",
                        "Hãy nêu rõ một yêu cầu về thời gian học, ngày áp dụng và số phút.",
                        "원하는 공부 시간 변경이나 기록 한 가지와 날짜, 분을 알려 주세요."),
    }
    return say(lang, *responses[key])
