"""Tải PDF các bài báo vào thư mục papers (cạnh file này).
Chạy:
  python download_papers.py your_email@example.com              # tải tất cả
  python download_papers.py your_email@example.com --priority 1 # chỉ nhóm P1
  python download_papers.py your_email@example.com --priority 2 # P1 + P2
  python download_papers.py your_email@example.com --priority 3 # P1 + P2 + P3
Nhóm ưu tiên theo Mục 14.1 của ideas/research_plan_reward_vs_shield.md.
- Bài có arXiv ID: tải từ arxiv.org.
- Bài chỉ có DOI: hỏi Unpaywall (cần email) để lấy bản open access; không có thì ghi vào MISSING.txt.
"""
import json, os, sys, time, urllib.request, urllib.parse

EMAIL = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "you@example.com"
MAX_P = int(sys.argv[sys.argv.index("--priority") + 1]) if "--priority" in sys.argv else 99
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "papers")
os.makedirs(OUT, exist_ok=True)

DATA = """01|Mnih2015||10.1038/nature14236
02|Schulman2017|1707.06347|
03|Schulman2016|1506.02438|
04|Hoel2018|1803.10056|10.1109/ITSC.2018.8569568
05|Leurent2019|1911.12250|
06|Mirchevska2018||10.1109/ITSC.2018.8569448
07|Ye2020|2002.02667|10.1109/IV47402.2020.9304668
08|Zhou2022|2111.06318|10.1007/s43684-022-00023-5
09|Alizadeh2019|1909.11538|10.1109/ITSC.2019.8917192
10|Wang2021a|2109.10490|10.1145/3505688.3505693
11|Lamei2025||10.1109/ICEE67339.2025.11213683
12|Park2025||10.1109/ICTC66702.2025.11388183
13|Ma2024||10.1063/5.0215570
14|Unknown2024|2408.03084|
15|Dong2023||10.1109/ITSC57777.2023.10422159
16|Hoel2020a||10.1109/TIV.2019.2955905
17|Kiran2022||10.1109/TITS.2021.3054625
18|Yuan2023|2306.11465|
19|Xu2025|2505.06875|
20|Li2024a||10.1177/03611981241260695
21|Li2022||10.1016/j.trc.2021.103452
22|Lv2022||10.3390/math10091551
23|Yavas2023||10.1109/TITS.2023.3292981
24|Alshiekh2018|1708.08611|10.1609/aaai.v32i1.11797
25|Achiam2017|1705.10528|
26|Krasowski2020||10.1109/ITSC45102.2020.9294259
27|Kamran2022||10.1109/ITSC55140.2022.9921907
28|Baheri2020|1910.12905|10.1109/IV47402.2020.9304744
29|Chen2023||10.1109/TITS.2023.3285442
30|Isele2018|1910.00399|
31|Krasowski2023|2205.06750|
32|Wang2024||10.1109/TIV.2023.3344226
33|Jansen2020|1807.06096|
34|Gu2024|2205.10330|10.1109/TPAMI.2024.3457538
35|Unknown2024b||
36|Wang2025||10.1109/TIV.2024.3412916
37|Krasowski2022||10.1109/ITSC55140.2022.9922166
38|Knox2023|2104.13906|10.1016/j.artint.2022.103829
39|Zhu2020|1902.00089|10.1016/j.trc.2020.102662
40|Abouelazm2024|2405.01440|10.1109/IV55156.2024.10588385
41|Zhou2024|2405.04135|
42|Han2024|2406.10540|
43|Ran2025||10.48130/dts-0025-0013
44|Li2025||10.1145/3778450.3778525
45|Li2024b||10.1145/3662739.3662760
46|Zhang2025||10.54254/2755-2721/2025.TJ21921
47|Li2020|2012.13681|
48|Li2023||10.1109/TPAMI.2022.3190471
49|Lin2024||10.3390/machines12040264
50|Hugle2019|1907.10994|10.1109/IROS40897.2019.8968560
51|Hoel2020b||10.1109/IV47402.2020.9304614
52|He2023||10.1109/TIV.2022.3165178
53|He2022||10.1109/TITS.2022.3229518
54|Wu2023|2306.06236|
55|Henderson2018|1709.06560|10.1609/aaai.v32i1.11694
56|Agarwal2021|2108.13264|
57|Colas2018|1806.08295|
58|Mahmud2017||10.1016/j.iatssr.2017.02.001
59|Vogel2003||10.1016/S0001-4575(02)00022-2
60|Minderhoud2001||10.1016/S0001-4575(00)00019-1
61|Wang2021b||10.1016/j.aap.2021.106157
62|Lu2021||10.1016/j.aap.2021.106403
63|Morando2018||10.1155/2018/6135183
64|Tak2018||10.1155/2018/8040815
65|Westhofen2022||10.1007/s11831-022-09788-7
66|Eimer2023|2306.01324|
67|vanHasselt2016_DoubleDQN|1509.06461|10.1609/aaai.v30i1.10295
68|Stooke2020_PIDLagrangian|2007.03964|
69|Kamran2021_SafetyInterference||
70|Booth2023_PerilsRewardDesign||
"""

# Nhóm ưu tiên cho kế hoạch reward vs shield (số thứ tự -> 1, 2, 3)
PRIORITY = {
    # P1: đọc kỹ, nền tảng trực tiếp
    38: 1, 27: 1, 24: 1, 6: 1, 56: 1, 55: 1, 12: 1, 67: 1,
    # P2: định nghĩa, phương pháp, trích dẫn
    1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 59: 2, 60: 2, 57: 2, 66: 2, 40: 2,
    # P3: mở rộng, tham khảo thêm
    25: 3, 26: 3, 28: 3, 31: 3, 42: 3, 47: 3, 48: 3, 49: 3, 58: 3, 65: 3,
    68: 3, 69: 3, 70: 3,
}

# Bài chưa có arXiv ID / DOI đã xác minh: tìm theo tên
SEARCH_HINT = {
    69: "Minimizing Safety Interference for Safe and Comfortable Automated Driving with Distributional Reinforcement Learning (Kamran et al., 2021)",
    70: "The Perils of Trial-and-Error Reward Design: Misdesign through Overfitting and Invalid Task Specifications (Booth et al., AAAI 2023)",
}

UA = {"User-Agent": "m2-rl-project-paper-fetcher/1.0 (mailto:%s)" % EMAIL}

def get(url, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()

def save(path, blob):
    if blob[:4] != b"%PDF":
        return False
    open(path, "wb").write(blob)
    return True

missing = []
for line in DATA.strip().splitlines():
    stt, name, arx, doi = line.split("|")
    if PRIORITY.get(int(stt), 99) > MAX_P:
        continue
    path = os.path.join(OUT, f"{stt}_{name}.pdf")
    if os.path.exists(path):
        print("skip", path); continue
    ok = False
    try:
        if arx:
            ok = save(path, get(f"https://arxiv.org/pdf/{arx}"))
            time.sleep(3)  # lịch sự với arXiv
        if not ok and doi:
            meta = json.loads(get(f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}?email={EMAIL}"))
            loc = meta.get("best_oa_location") or {}
            url = loc.get("url_for_pdf")
            if url:
                ok = save(path, get(url))
    except Exception as e:
        print("  lỗi", stt, name, e)
    print(("OK   " if ok else "FAIL ") + stt, name)
    if not ok:
        hint = SEARCH_HINT.get(int(stt))
        missing.append(f"{stt} {name} arXiv={arx or '-'} DOI={doi or '-'}" + (f"  | tìm theo tên: {hint}" if hint else ""))

open(os.path.join(os.path.dirname(OUT), "MISSING.txt"), "w", encoding="utf-8").write("\n".join(missing))
print(f"\nXong. Không tải được {len(missing)} bài (xem MISSING.txt) — mở bằng link DOI/trường đại học.")
