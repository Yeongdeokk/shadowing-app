"""쉐도잉 앱 전처리 파이프라인.

사용법:
    python3 preprocess.py --srt ../output/subs.srt --pdf ../input/s01e01.pdf \
        --title "The Office S01E01" --out ../output/sentences.json

SRT 파싱 → PDF(시간|영어|한글 2단 표) 파싱 → 시간+유사도 정렬 → 문장 병합 →
sentences.json 생성 + 매칭률 리포트 출력.
"""
import argparse
import json
import re
import sys

import pdfplumber

from align import align_entries, merge_into_sentences

# ---------- SRT ----------

def parse_srt(path: str) -> list:
    text = open(path, encoding="utf-8-sig").read()
    blocks = []
    for m in re.finditer(
        r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*\n(.*?)(?=\n\s*\n|\Z)",
        text, re.S,
    ):
        h1, m1, s1, ms1, h2, m2, s2, ms2, body = m.groups()
        start = int(h1) * 3600 + int(m1) * 60 + int(s1) + int(ms1) / 1000
        end = int(h2) * 3600 + int(m2) * 60 + int(s2) + int(ms2) / 1000
        body = re.sub(r"<[^>]+>", "", body)  # 태그 제거
        body = re.sub(r"\s+", " ", body).strip()
        if body:
            blocks.append({"start": start, "end": end, "text": body})
    return blocks

# ---------- PDF ----------

TIME_PAT = re.compile(r"^(?:(\d+):(\d{2})|(\d+)s)$")  # "1:51" 또는 "32s"


def _parse_time(tok: str):
    m = TIME_PAT.match(tok)
    if not m:
        return None
    if m.group(3):
        return int(m.group(3))
    return int(m.group(1)) * 60 + int(m.group(2))


def parse_pdf(path: str) -> list:
    """가로형 2단 레이아웃: 단 내부는 [시간 | 영어 | 한글] 열 구조.

    단 경계는 페이지 중앙, 열 경계는 시간 열 오른쪽(영어 시작)과
    한글 시작 x좌표로 나눈다. 열 경계는 페이지마다 재추정한다.
    """
    entries = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            mid = page.width / 2
            for col_words in _split_columns(page.extract_words(), mid):
                entries.extend(_parse_column(col_words))
    entries.sort(key=lambda e: e["order"])
    _dedup_ko(entries)
    return entries


def _dedup_ko(entries):
    """긴 번역이 여러 행에 슬라이딩 윈도우로 중복 표기되는 것을 제거한다.

    중복 사본은 엔트리 안팎을 가리지 않고, 줄바꿈 위치도 원본과 다를 수 있다.
    그래서 한글 줄 스트림 전체에 대해 러닝 테일(최근 확정 텍스트)을 유지하며
    (1) 테일에 통째로 포함된 줄은 버리고 (2) 테일 끝과 겹치는 줄 앞부분을
    잘라낸다. 공백 위치가 다를 수 있으므로("설득해 야" vs "설득해야") 공백을
    제거한 문자열로 비교하고, 우연한 겹침·실제 반복 대사를 지키기 위해
    포함 삭제는 8자, 부분 겹침은 5자 이상일 때만 적용한다.
    """
    tail = ""  # 공백 제거, 최근 300자
    for i, e in enumerate(entries):
        acc_tokens = []
        for line in e["ko"]:
            tokens = line.split()
            if not tokens:
                continue
            combined = tail + _ns(" ".join(acc_tokens))
            cur = _ns(line)
            if len(cur) >= 8 and cur in combined:
                continue  # 이미 나온 내용의 반복 줄
            for k in range(len(tokens), 0, -1):
                pre = _ns(" ".join(tokens[:k]))
                if len(pre) >= 5 and combined.endswith(pre):
                    tokens = tokens[k:]
                    break
            acc_tokens += tokens
        # 다음 엔트리 첫 줄을 미리 보여주는 꼬리 제거
        nxt = _ns(" ".join(entries[i + 1]["ko"])) if i + 1 < len(entries) else ""
        for k in range(len(acc_tokens), 0, -1):
            suf = _ns(" ".join(acc_tokens[-k:]))
            if len(suf) >= 5 and nxt.startswith(suf):
                acc_tokens = acc_tokens[:-k]
                break
        e["ko"] = " ".join(acc_tokens) or None
        if e["ko"]:
            tail = (tail + _ns(e["ko"]))[-300:]


def _ns(s):
    return s.replace(" ", "")


def _cluster_lines(words, tol=3.0):
    """top 좌표가 tol 이내인 단어들을 한 시각적 줄로 묶어 (top, [단어들]) 목록 반환."""
    lines = []
    for w in sorted(words, key=lambda w: w["top"]):
        if lines and w["top"] - lines[-1][0] <= tol:
            lines[-1][1].append(w)
        else:
            lines.append([w["top"], [w]])
    return [(top, sorted(ws, key=lambda w: w["x0"])) for top, ws in lines]


def _split_columns(words, mid):
    left = [w for w in words if w["x0"] < mid]
    right = [w for w in words if w["x0"] >= mid]
    return [c for c in (left, right) if c]


def _parse_column(words) -> list:
    # 시간 토큰들의 x0로 시간 열 위치를 잡고, 한글 첫 등장 x0로 한글 열 시작을 잡는다
    time_words = [w for w in words if TIME_PAT.match(w["text"])]
    if not time_words:
        return []
    time_x = min(w["x0"] for w in time_words)
    # 한글 열 시작: 제목 등 이탈값이 섞일 수 있으므로 최빈 x0 클러스터를 사용
    ko_words = [w for w in words if re.search(r"[가-힣]", w["text"])]
    if ko_words:
        from collections import Counter
        bins = Counter(round(w["x0"] / 5) * 5 for w in ko_words)
        ko_x = bins.most_common(1)[0][0] - 4
    else:
        ko_x = 1e9

    # 영어 영역(시간+영어, x < ko_x)만으로 행 구조를 먼저 세운다.
    # 한글 줄은 대응 영어 행보다 ~2pt 위에 그려지므로 나중에 별도 귀속한다.
    en_lines = _cluster_lines([w for w in words if w["x0"] < ko_x])
    ko_lines = _cluster_lines([w for w in words if w["x0"] >= ko_x])

    entries = []  # 각 항목: {t, en, ko, order, top(첫 행), rows(행 top 목록)}
    cur = None
    for top, line in en_lines:
        t = None
        if abs(line[0]["x0"] - time_x) < 8:
            t = _parse_time(line[0]["text"])
        if t is not None:
            if cur:
                entries.append(cur)
            cur = {"t": t, "en": [], "ko": [], "order": t, "rows": []}
            line = line[1:]
        if cur is None:  # 헤더/제목 등 첫 시간 이전 텍스트는 무시
            continue
        cur["rows"].append(top)
        text = " ".join(w["text"] for w in line)
        if text:
            cur["en"].append(text)
    if cur:
        entries.append(cur)

    # 한글 줄 귀속: 해당 줄 top보다 3pt 이내 아래(또는 같은 높이)에서 시작하는
    # 첫 영어 행을 찾아 그 행이 속한 엔트리에 붙인다.
    all_rows = sorted((top, ei) for ei, e in enumerate(entries) for top in e["rows"])
    for top, line in ko_lines:
        if not all_rows or top < all_rows[0][0] - 4:
            continue  # 첫 시간 행보다 위 = 표 헤더("Human Translation") 등
        target = None
        for row_top, ei in all_rows:
            if row_top >= top - 3:
                target = ei
                break
        if target is None and entries:
            target = len(entries) - 1
        if target is not None:
            entries[target]["ko"].append(" ".join(w["text"] for w in line))

    out = []
    for e in entries:
        en = re.sub(r"\s+", " ", " ".join(e["en"])).strip()
        if en:
            out.append({"t": e["t"], "en": en, "ko": e["ko"], "order": e["order"]})
    return out

# ---------- 메인 ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srt", required=True)
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    srt_blocks = parse_srt(args.srt)
    pdf_entries = parse_pdf(args.pdf)
    print(f"SRT 블록: {len(srt_blocks)}개, PDF 엔트리: {len(pdf_entries)}개")

    aligned = align_entries(pdf_entries, srt_blocks)
    matched = [a for a in aligned if a["matched"]]
    rate = len(matched) / len(aligned) * 100
    print(f"\n== PDF 엔트리 매칭률: {len(matched)}/{len(aligned)} ({rate:.1f}%) ==")
    print("   (미매칭 엔트리도 PDF 타임스탬프 기반 추정 구간으로 모두 포함됨)")
    unmatched = [a for a in aligned if not a["matched"]]
    if unmatched:
        print("\n-- SRT에 없어 추정 타이밍을 쓴 엔트리 --")
        for a in unmatched:
            print(f"  [{a['start']:7.1f}s] {a['en'][:70]}")

    sentences = merge_into_sentences(aligned)
    with_ko = sum(1 for s in sentences if s["ko"])
    print(f"\n문장 수: {len(sentences)}개 (한글 번역 있음: {with_ko}개)")

    data = {"title": args.title, "sentences": sentences}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"저장: {args.out}")

    return 0 if rate >= 95 else 1


if __name__ == "__main__":
    sys.exit(main())
