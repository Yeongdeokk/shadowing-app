"""PDF 스크립트(정식 자막) 기준 정렬 로직.

PDF 엔트리 전체가 문장의 원천이다. SRT(내장 팬 자막)는 정밀 타임스탬프를
얻는 용도로만 사용한다:
- 매칭된 엔트리: SRT 블록 구간을 사용. 여러 엔트리가 한 블록에 매칭되면
  텍스트 길이 비율로 구간을 나눈다 (N:1).
- 매칭 실패 엔트리(SRT에 없는 대사): PDF의 초 단위 타임스탬프 + 텍스트
  길이 기반 추정으로 구간을 부여한다.
"""
import re
from rapidfuzz import fuzz

TIME_TOLERANCE = 3.0   # 초. PDF 시간은 초 단위 내림이므로 여유를 둔다.
CHARS_PER_SEC = 15.0   # 미매칭 엔트리 길이 추정용 (영어 대사 평균 발화 속도)


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\[.*?\]", " ", text)          # [Chinese accent] 등 지문 제거
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _match_score(entry, block):
    """엔트리-블록 텍스트 유사도. 어느 한쪽이 다른 쪽의 조각인 경우가 많아
    partial_ratio를 함께 쓴다."""
    a, b = normalize(entry["en"]), normalize(block["text"])
    if not a or not b:
        return 0
    score = fuzz.ratio(a, b)
    if min(len(a), len(b)) >= 8:
        score = max(score, fuzz.partial_ratio(a, b) * 0.95)
    return score


def align_entries(pdf_entries: list, srt_blocks: list) -> list:
    """각 PDF 엔트리에 SRT 블록을 할당하고 start/end를 계산한다.

    반환: [{start, end, en, ko, matched}] (PDF 순서 그대로)
    """
    n = len(pdf_entries)
    assign = [None] * n  # SRT 블록 인덱스
    score = [0.0] * n
    prev_k = 0  # 단조성: 이전 매칭 블록보다 앞으로 갈 수 없다
    for i, e in enumerate(pdf_entries):
        best, best_val = None, -1e9
        for k in range(prev_k, len(srt_blocks)):
            b = srt_blocks[k]
            if b["start"] > e["t"] + TIME_TOLERANCE:
                break
            # 엔트리 시각이 블록 구간(앞뒤 여유 포함) 안에 있어야 후보
            if not (b["start"] - TIME_TOLERANCE <= e["t"] <= b["end"] + 1.0):
                continue
            s = _match_score(e, b)
            dt = max(0.0, b["start"] - e["t"], e["t"] - b["end"])
            val = s - dt * 2
            if val > best_val:
                best, best_val = k, val
        if best is not None:
            s = _match_score(e, srt_blocks[best])
            b = srt_blocks[best]
            inside = b["start"] - 1.5 <= e["t"] <= b["end"]
            # 점수가 낮으면 SRT에 없는 대사일 가능성이 높다 — 억지로 붙이면
            # 엉뚱한 구간이 되므로 PDF 시각 기반 추정에 맡기는 편이 낫다
            if s >= 55 or (inside and s >= 48):
                assign[i], score[i] = best, s
                prev_k = best

    _resolve_times(pdf_entries, srt_blocks, assign)
    return [
        {"start": e["start"], "end": e["end"], "en": e["en"], "ko": e["ko"],
         "matched": assign[i] is not None, "score": score[i]}
        for i, e in enumerate(pdf_entries)
    ]


def _resolve_times(entries, blocks, assign):
    n = len(entries)
    # 1) 같은 블록을 공유하는 연속 엔트리 그룹: 텍스트 길이 비율로 구간 분할
    i = 0
    while i < n:
        if assign[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < n and assign[j + 1] == assign[i]:
            j += 1
        b = blocks[assign[i]]
        group = entries[i:j + 1]
        total = sum(max(1, len(e["en"])) for e in group)
        t0, dur = b["start"], b["end"] - b["start"]
        cum = 0
        for e in group:
            e["start"] = t0 + dur * cum / total
            cum += max(1, len(e["en"]))
            e["end"] = t0 + dur * cum / total
        i = j + 1

    # 2) 한 엔트리가 SRT 여러 블록에 걸친 경우: 사이의 미할당 블록 텍스트가
    #    엔트리에 포함되면 끝을 그 블록 끝까지 연장
    for i in range(n):
        if assign[i] is None:
            continue
        nxt_k = next((assign[j] for j in range(i + 1, n) if assign[j] is not None), None)
        k = assign[i] + 1
        while k < len(blocks) and (nxt_k is None or k < nxt_k):
            b = blocks[k]
            if fuzz.partial_ratio(normalize(b["text"]), normalize(entries[i]["en"])) >= 60:
                entries[i]["end"] = b["end"]
                k += 1
            else:
                break

    # 3) 미매칭 엔트리: PDF 시각 + 길이 추정
    for i, e in enumerate(entries):
        if assign[i] is not None:
            continue
        e["start"] = float(e["t"])
        e["end"] = e["start"] + max(1.0, len(e["en"]) / CHARS_PER_SEC)

    # 4) 겹침 정리: 다음 엔트리 시작을 넘지 않게, 순서 역전 방지
    for i in range(n - 1):
        # 추정 타이밍 엔트리가 앞의 SRT 기반 구간 안에서 시작하지 않게
        if assign[i + 1] is None and entries[i + 1]["start"] < entries[i]["end"]:
            entries[i + 1]["start"] = entries[i]["end"]
            entries[i + 1]["end"] = max(entries[i + 1]["end"],
                                        entries[i + 1]["start"] + 1.0)
        if entries[i + 1]["start"] < entries[i]["start"]:
            entries[i + 1]["start"] = entries[i]["start"]
        if entries[i]["end"] > entries[i + 1]["start"] + 0.05:
            # 미매칭 추정 구간만 깎는다 (SRT 기반 구간은 신뢰)
            if assign[i] is None:
                entries[i]["end"] = max(entries[i]["start"] + 0.5, entries[i + 1]["start"])
        if entries[i]["end"] < entries[i]["start"] + 0.3:
            entries[i]["end"] = entries[i]["start"] + 0.3


SENTENCE_END = re.compile(r"[.?!…]['\"”’)]*\s*$")


def merge_into_sentences(aligned: list) -> list:
    """엔트리들을 문장 단위로 병합한다. 종결부호로 끝나는 엔트리에서 닫는다."""
    sentences = []
    buf = None
    for e in aligned:
        en = e["en"].strip()
        ko = e["ko"]
        if buf is None:
            buf = {"start": e["start"], "end": e["end"], "en": en,
                   "ko": [ko] if ko else [], "matched": e["matched"]}
        else:
            buf["end"] = e["end"]
            buf["en"] += " " + en
            buf["matched"] = buf["matched"] and e["matched"]
            if ko:
                acc = "".join(buf["ko"]).replace(" ", "")
                if ko.replace(" ", "") not in acc:
                    # 앞 엔트리 끝과 겹치는 머리도 잘라낸다
                    tokens = ko.split()
                    for k in range(len(tokens), 0, -1):
                        pre = "".join(tokens[:k])
                        if len(pre) >= 3 and acc.endswith(pre):
                            tokens = tokens[k:]
                            break
                    if tokens:
                        buf["ko"].append(" ".join(tokens))
        if SENTENCE_END.search(en):
            sentences.append(buf)
            buf = None
    if buf is not None:
        sentences.append(buf)
    out = []
    for i, s in enumerate(sentences, 1):
        out.append({
            "id": i,
            "start": round(s["start"], 2),
            "end": round(s["end"], 2),
            "en": re.sub(r"\s+", " ", s["en"]).strip(),
            "ko": " ".join(s["ko"]) if s["ko"] else None,
        })
    # 너무 짧은 구간은 다음 문장을 침범하지 않는 선에서 최소 0.8초로 패딩
    for i, s in enumerate(out):
        if s["end"] - s["start"] < 0.8:
            limit = out[i + 1]["start"] if i + 1 < len(out) else s["start"] + 0.8
            s["end"] = round(max(s["end"], min(s["start"] + 0.8, limit)), 2)
    return out
