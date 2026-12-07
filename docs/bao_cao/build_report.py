#!/usr/bin/env python3
"""
build_report.py — Chuyển Markdown (kèm YAML front matter) thành file .docx
theo quy chuẩn trình bày đồ án tốt nghiệp / tiểu luận / báo cáo PTIT.

Cách dùng:
    pip install python-docx pyyaml pillow
    python build_report.py input.md output.docx [--logo ptit-logo.png] [--ref-style ieee|apa]

Logo: --logo > ptit-logo.png cạnh script > logo PTIT nhúng sẵn trong script
(--no-logo để bìa có ô "[Chèn logo PTIT]").

Quy ước Markdown (xem SKILL.md):
    # Tên chương          -> CHƯƠNG n: TÊN CHƯƠNG (Heading 1, sang trang mới)
    # Lời mở đầu {-}      -> Heading 1 không đánh số
    # Lời cam đoan {front} -> trang trước Mục lục (không vào Mục lục)
    ## / ### / ####       -> 1.1. / 1.1.1. / 1.1.1.1.
    - mục / "  - mục"     -> bullet cấp 1 "-" / cấp 2 "+"
    1. mục / "   1. mục"  -> danh sách 1. / a)
    ![Chú thích](anh.png) -> ảnh + "Hình n: Chú thích" (dưới ảnh)
    Bảng: Chú thích       -> dòng ngay trên bảng Markdown -> "Bảng n: ..." (trên bảng)
    >> dòng chữ ký       -> căn giữa ở nửa phải trang
    # Tài liệu tham khảo  -> mỗi bullet bên dưới là 1 tài liệu
    **đậm**, *nghiêng*

Chế độ ĐATN: loai_tai_lieu chứa "Đồ án" -> bìa ĐATN, trang nhận xét (trang_nhan_xet: true).

Trích dẫn IEEE (mặc định):
    Trong bài:  ... theo [@he2016] / [@he2016; @vaswani2017]
    Danh mục:   - [@he2016] K. He, X. Zhang, ... "Deep residual ...," in *Proc. IEEE CVPR*, ...
    -> đánh số [1], [2] ... theo thứ tự xuất hiện ĐẦU TIÊN trong bài; trích nhiều
       nguồn liền nhau gộp thành [1]–[3]; danh mục in theo đúng thứ tự số.
    Khoá trích dẫn không có trong danh mục / tài liệu không được trích -> cảnh báo
    (stderr) để sửa trước khi gửi file.
"""
import argparse
import base64
import os
import re
import sys
import unicodedata

import yaml
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT

# ----------------------------------------------------------------- cấu hình
FONT = "Times New Roman"
SIZE = 14
CAPTION_SIZE = 13
TABLE_SIZE = 13    # chữ trong bảng (cả hàng tiêu đề)
MARGINS = dict(top=2, bottom=2, left=3, right=1.5)  # cm
TEXT_WIDTH_CM = 21 - MARGINS["left"] - MARGINS["right"]  # 16.5 cm
FIRST_LINE = 1.27  # cm
MAX_IMG_CM = 15
MINISTRY = "BỘ KHOA HỌC VÀ CÔNG NGHỆ"            # dòng 1 trang bìa
SCHOOL = "HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG"  # dòng 2 trang bìa
MINISTRY_BOLD = True   # dòng Bộ in đậm (Học viện luôn in đậm)
BODY_BOLD = False      # nội dung không in đậm (kể cả **...**); chỉ tiêu đề + hàng tiêu đề bảng in đậm
FRONT_NUM_FMT = "lowerRoman"  # số trang Section 1 (sau bìa → Danh mục chữ viết tắt)
FRONT_NUM_START = 0    # bìa = trang 0 (ẩn) → trang đầu sau bìa = i
FRAME_OFFSET_PT = 24   # khung bìa: cách mép giấy (pt)
FRAME_GAP_PT = 4       # khoảng cách tâm nét ngoài – nét trong (pt)
FRAME_OUTER_PT = 2.25  # nét ngoài (dày)
FRAME_INNER_PT = 0.75  # nét trong (mảnh)
CHAPTER_FMT = "CHƯƠNG {n}: {title}"
SUB_SEP = ". "  # "1.1. Tên mục"
REF_TITLES = {"tai lieu tham khao", "references"}
REF_STYLE = "ieee"     # "ieee" (mặc định, đánh số [n]) hoặc "apa" (tác giả–năm, xếp A–Z)
IEEE_INDENT = 1.0      # cm — thụt treo cho nhãn [n] trong danh mục IEEE
DATN_INFO_LEFT = 3.0   # cm — lề trái khối thông tin trên bìa ĐATN
DATN_INFO_TAB = 8.0    # cm — vị trí cột giá trị (tính từ lề trang) trên bìa ĐATN
NHAN_XET_LINES = 18    # số dòng chấm trên trang nhận xét GVHD / GVPB

# Logo PTIT nhúng sẵn (PNG, base64) — dùng khi không có --logo và không có
# ptit-logo.png cạnh script.
LOGO_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAMwAAAEKCAMAAABpOkrdAAADAFBMVEX+/v68Ihu2AwK6GBH/8gHFSEP36+rntrbbh4bw19fsycjE"
    "ODbdmJbUd3XKV1PCKCjQaGbjqafhmZj/+829JyPEQjzMYV3+9nD++I/++rDWgH3/8zH/9ErAHR2+My3fpKPhoJ7pwL7z4N/AJxvA"
    "HyDz3+DdoJ3RX2Dgjo4" + "A" * (81 + 700 + 78) + "DkYvt8AAABAHRSTlP/////"
    + "/" * 49 + "w" + "A" * (50 + 200 + 36) +
    "TSpR3wAADa1JREFUeNrtnWubq6oOgJFUELxUe5uZznXN3vuc8/9/4QGvYNXa1qDd"
    "j/mwPsya0b4lJCGEQMgqq6yyyiqrrLLKKqv8e4XJLDrHuQSZZM8MsosT/wC0lIOfBpw9KUkaKgIArxJN9ZVm4tlQRBYrkobDAIIk"
    "e6rREbukk6QQCvHzDI6I1KB4AwI05E8yV7Kwf1DqwTlkz4DCk+souapFy9ew2EKBSjpUzYuWrmHGXIG2XGjaoueNSKhJQrdJkP2R"
    "QvIsOCmL3Mah4YJtWlZrmALx4parZ5lPWzg0WayKpbRxi91+hAW2bVjstJEHWvuQAat7tnAWqmi78kMC9YentTRVDSBeoIqVBnmM"
    "Z2chLHpoKitG4XvMrxs0yxsaGeaqAzQeFwyzLRhDs6wAmh8KlIMcTd/QwGFRBm1327DkEnkNjb8gliBnod5toYnfwGyXYwJizQI0"
    "ufET/dnS5elZzkIhYLf/4eL0rGDZZvdYwHpotsthAfDviuTTOij9Sy6ERaXETvdNYF65zmVEm8qOHVR8fK/Tq9c+kCyFJbjbgde+"
    "ZgGTJlLzhT5iVoVfrRm2c0c0mWbZPpQuqhZzAPO5TVGtSuiWPzy2BcxsiQ2p3ywOj7MQWcY085kzGZfrK/h81D2w0p6BN9OaRvql"
    "VQV43NXF1aQ5zcNyFMWHmGTS7qpJE84y9/0oT4+pMFlM8tWUMH/PwPKb6K9QapZJwql/qkmznSPLB/pfnXedKDQsPQ18zhC/UG2L"
    "E2WU5WRPnAtmR+Pi/ZOxqEfOBMNpmP/r0em2vLIi1oRP5jqVvFUDIijQCd31n3AWGBXiBtrzUxpPnwl1DKNyyWGRwp90ISVOdIY5"
    "E1CtZHxilmpLxy2MWrwoJRPTJ4Zj9zAqLaTiS6Z0YupVVAnjMAJQobpeukR0+kVU4TVdxmZqI+mszCilEUGCCR1mYWjCCMtt8/RR"
    "hdtck5owuswloClBggEvdTZhQPtJDig7XCVM4CwFS49SBQAgCR5M5GxbTFcfBbAjeDCOUk0iVIlxppLcMcGEcbMNoCaM+tpYkhBM"
    "mL+Zo9y4NshBIlBhnAQAKgcLKrfE/Yw8P4zKBOllZRoQXJijmzBGz/4I0XD+jzrKzuaJfq7KeiXmOknDfOPDqPW5rrrAZMmXAC4s"
    "c6yrLCWRgmDD4G+cSVVApmN+wfBh0AdGqTIcBGH4ZZ34qxldDULRC9x1dgY/Zhb5N8ZcVBDCXxzfknmUO0gtAn6JVqQHxscP/3TJ"
    "CfaU+aVuBoZkatMaOwGQgJuBIT+AXjvHdfTnYmB0NANbVP/P8kJF301GDrsUOE/MUSflLMpn0iN2HOPR2FHeF9ll5vs/lDmquodQ"
    "oh7o8VwNjC5qQJ0yIi9sBzfbcsrNoHqZwOHA5AVnAe5SWS39mLO9EsQpw/KdLGdHWlJKEd0ZL85bMGc7cpBiPt3l1o/0B4/aTWGW"
    "XaWx1eu+KF40WxQau9tgVPuLKeqSzGVdrrI2EaI/drsn/1/qC1R/mZdiEFe1RSnmetxpXT4PaYSZXHR6/COiaO6ff4HjU0Ypnpal"
    "jkpyXo2FU4Q7MPg78ptmIxvtjHY1MNjT/3XTxIEpWmQBbqb/5r1Jze8I4sJfDQy293/ZfNSvxPKYWVGSS7HDsv1m81K3OIhxZ4x3"
    "Rob52Gwqa4ZWXFCe/8RN+xQDs3mrpkwqMGeMR7FTshsDxkeKAasidmwn86Zh9lW2AcnWlEem0RuNaJbKzfBvhlVT5qTX0KsJc0Yb"
    "GCdats9ZKp+JVPdR9bRBXPaV/lJL6TMFkt2MPSdaVgxM5TOxeoOGbs7kfhQwr8b5aIT1nudEy942FgySVA1gKG7V93sJ84b5kqrR"
    "ELKWvZYslc9EdZjIWrZ/dwHDPp1oWT0wG8y3BF7VLCFyMPuRYarWXOBLdH9p+EykzSUXWmYMzAdyxU8Bg5hh3n80MC/IVTK5ln1x"
    "F7Mf1WdGtZYlU8dK+1re3k2Y5udTwxxqLYvL7sSmSCm664DtX7sQYXr8PvnY66YvQ3JjLCqrZqMAP2WhWYcc4/+0/GnnrzUSkes0"
    "r8V28JDcmF2pm79Vhpl3tfJWR2gonGS7uK6/qXRErtK8mW1neh5zo7Oou8DSlF35lGC2/xkHs38fUrERMOK26sW2YR76lEb90TgY"
    "071cqNjkI5M0zZWzEZ8S6kz0SBjLJrdUbGoY1gxMdaRs+FPWefWxMEYYU8v7nmDAZPWj6t6k/LI/uU1TaBqnHV3L6x8ZMG8X0+al"
    "Vdxy+ZbqJ7fBND1G6Y70wlDr3oVi/8aAgcvm7EMjYwUAzO/4UprHHOUtWtb8Pb+AobKUPzzwqfGrIr/wo5Ks7rgY1j9rnN2lltlu"
    "X9R/UrXTUqao/pm4S8ugNoIGjHXDR9O/s7V1J6r/6drZ6bDNfTHMTw3DH0pkNF6mD2agG+kgTMf0H6zauR+m0TLD/PTBGA087cK6"
    "IZguN4MEY8z15gBTL0zTI87u0zQE8+EOJjFaWcvrMLsaho+Eedk4g2FGk/Gmd2w/zA/cCLM3HeXVRfNjMKaWndktIzNSzRole3/d"
    "v1xbND8GExswO3IVhvU0I+2FacKyl32jczgw7GCoGb8Okx3qZdw401wr1qs5UK8oMMKIW4wG+H0wvPEz4SiYl0rD7MT5GwpMZMAY"
    "XRi6YZgZAQRjYN4MDTNpUGBYYmiZ0TzagBEsFyFklhixWevAUw9MPgwf1UfnQWXe9hgwhpaZyw8DBpJC/CM17/hq1zx3w7w084Op"
    "/M6u8Mp7JBhzdWUeYO5YAth337TL0Tph9sbWpa8C+V15b9Z+QzBgAhNGjk27KFuRkREw71XGQupTGELDFDRvGDDMNxZDZv+1YRg4"
    "fJMRMG/lPBcKJU9i7XR712CcQbodxpwypjEbzs50nQ7tgnmpTuLQMiOno4crNA/AWFMmZaNgulvm9zrNc2k24CjLdiyDNA/ARCZM"
    "cD1VqRIBh+6O+X0wxzrxW8F4MHSQ7X4YdjLvTNqRXmtWJn0hCWRvDVEnTFAbQVBXOFUNZgdOst0PI0x7a7WWMPxMcWVs8J/hZHw3"
    "jPECvVdSwVCMkZGmMll/3b8EuAnms1n46bu16pHBgMksGDk5TAr2jMSEYbEJY61PJoFpLggsN+RQYRIzRRlODcPAVjJcGGv+280l"
    "poAxrjArCyUwYSxnAsnEMCm98MeYMD/W/E+nhYnMq+UkwYZhZwsmnhSGm9sCGcGHOVkwAZkQRmzNDBbBhxFHwIJhIe3aX0WEsfz/"
    "pDDmtp556SEijB0Z22fYHoOJezILiDAZ0shYd+VaFV+IMAHKyEAYA/TcxYoHY0dmk42MZ2+ySuIGJsWB6R9uRBiRQD9MVu9lj4e5"
    "rBagp4tLkIt16xBM9V5+z2GZzghAXf5RSji2QeE2DMPt1qpK2F60yrn6zGyrn6MfdVPBjPyyYdIJSgCtoMLldXKylXCdoJ7RmoaA"
    "36+yN5sERzHZbWVlJoTMB/O4UpzhorjGlWQtW/rw/UuBxeKRWWH4NGeJOveisOWnDbObkoW7vt+rBXNmD3VbswxZROaFgUe65H9b"
    "4wIxmRvmAQvADxaL+zt+2wbggabM3I5ijmQBMPfeVdxiCdkCYO6NAWwWup3jgt/LzbE7i+9aLLPc79sKNC9WAWMHuMWSkVlgDnCx"
    "I367Pfu2nkIP2Uw3SPtwZZV7q99/7I7w6RZSrQz3nSwwF0srb37XUcAYFsJyGQLks4bfdKuuzRLMx9JZuHDDYUBVEbOYcVGf5gs6"
    "ajDGxojSPvMC87K0U5q3fcHcXxRLR0Az3u1Zy5clsNi7zQbNz9UxDVppKsjI7HKm3TVYV8Ln1tR32dd19N6ZubqSwy08W78uF8DS"
    "bQLKwekL5FkErekSCrIIERT6DpbSc2dJlmoT3VKxhCxFeB+NGh16OHNVod06at9SMZqS5Ug0eO5XySFJVfFcGouie2/ruCaNCFkU"
    "DQyXMOe7Q0HXsDyU0EFuBdI/QPnWDd9eDIvPFkXC4uKGgSFVy5OD8tj+JaDBwoZFhTSiKAmHbhIoJkty8f8L8S6tAvr8C2bfvi71"
    "Basrg7p4gFfmGDpVb2miXM1feWQleJB4dd8KOMZZ4Wi+t/Qyj7OIAIZ0bW2o4v4o/9z5kR/dTkSU/oXx9BMuUNSwCLJQifU3/+m3"
    "uyayP4G/9bpQQk4WK3qPWH9mtUGfxFH0/R1FQXrcbgsfc4ECESNk2TTlCSbvYB5n6jBvcJZk2cLipokO9HDkKF78hyxfdt6VqCYP"
    "PGPOyDMIP9HB7iwU/ICTZxG2S7rDgNx/HtOdIM8kYpeEdhhQxAEHPw0kI88mTAUBfghNGOCFSaIiAfKsIngUp/mZ2TQNIi4YWWWV"
    "VVZZZZVbPCOCuH5DJemXP7Uc/TSOioCHSeVy1Q+mlq/uLLDR5G1C0a07eb7bQXGe7/fcY4Ij6oWnEwVAerzDvQYmeOyp9ZBaiv5L"
    "ormzh36f0EViKZx8dvqnOM/YBHluNIpP07+h51onn3ooBiD51U//TVAMQN9VRT71EEThpIrmN6XXNkjuE6cwOuWxy48u4TzdMUze"
    "gztGe7hrmBPrqMd7VpiEDXf3fS6Yf/5xD4MUzqi9T71biPT4bpgswJA4PVL/99dXqc8Y5QVOy6aYVFf8iTSW/5I8m2RMklVWWWWV"
    "VVZZZZVVVnlW+T/TS66YB8+nHQAAAABJRU5ErkJggg=="
)


def embedded_logo():
    import tempfile
    path = os.path.join(tempfile.gettempdir(), "ptit-logo-embedded.png")
    try:
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(base64.b64decode(LOGO_B64))
        return path
    except Exception:
        return None


def add_logo(par, logo, width_cm):
    """Chèn logo; logo thiếu hoặc lỗi thì để ô [Chèn logo PTIT]."""
    if logo and os.path.exists(logo):
        try:
            par.add_run().add_picture(logo, width=Cm(width_cm))
            return
        except Exception:
            print("CẢNH BÁO: không đọc được logo, bìa để ô [Chèn logo PTIT].",
                  file=sys.stderr)
    add_runs(par, "[Chèn logo PTIT]", italic=True)

J = WD_ALIGN_PARAGRAPH
CB = None if BODY_BOLD else False  # tham số bold cho nội dung (False = bỏ in đậm)


# ----------------------------------------------------------------- tiện ích
def strip_accents(s):
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn").lower()


def el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn(k), str(v))
    return e


def set_rfonts(rpr):
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = el("w:rFonts")
        rpr.insert(0, rf)
    for a in list(rf.attrib):
        del rf.attrib[a]
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), FONT)


def style_fmt(st, size=SIZE, bold=False, italic=False, align=J.JUSTIFY,
              first_line=None, before=6, after=6, line=1.5,
              page_break=False, keep_next=False, left=None):
    st.font.name = FONT
    st.font.size = Pt(size)
    st.font.bold = bold
    st.font.italic = italic
    st.font.color.rgb = RGBColor(0, 0, 0)
    rpr = st.element.get_or_add_rPr()
    set_rfonts(rpr)
    pf = st.paragraph_format
    pf.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    pf.first_line_indent = Cm(first_line) if first_line else Cm(0)
    pf.left_indent = Cm(left) if left is not None else Cm(0)
    pf.page_break_before = page_break
    pf.keep_with_next = keep_next


def get_style(doc, name, base="Normal"):
    try:
        return doc.styles[name]
    except KeyError:
        st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = doc.styles[base]
        return st


def add_field(par, instr, cached="", bold=None, italic=None):
    def run():
        r = par.add_run()
        if bold is not None:
            r.bold = bold
        if italic is not None:
            r.italic = italic
        return r
    r = run()
    r._r.append(el("w:fldChar", **{"w:fldCharType": "begin", "w:dirty": "true"}))
    r = run()
    it = el("w:instrText", **{"xml:space": "preserve"})
    it.text = f" {instr} "
    r._r.append(it)
    r = run()
    r._r.append(el("w:fldChar", **{"w:fldCharType": "separate"}))
    r = run()
    r.text = cached
    r = run()
    r._r.append(el("w:fldChar", **{"w:fldCharType": "end"}))


PPR_ORDER = ["pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr",
             "widowControl", "numPr", "suppressLineNumbers", "pBdr", "shd",
             "tabs", "suppressAutoHyphens", "kinsoku", "wordWrap",
             "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN",
             "bidi", "adjustRightInd", "snapToGrid", "spacing", "ind",
             "contextualSpacing", "mirrorIndents", "suppressOverlap", "jc",
             "textDirection", "textAlignment", "textboxTightWrap",
             "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange"]


def ppr_insert(ppr, child):
    """Chèn phần tử vào w:pPr đúng thứ tự schema (Word kiểm tra chặt)."""
    name = child.tag.split("}")[1]
    old = ppr.find(qn(f"w:{name}"))
    if old is not None:
        ppr.remove(old)
    idx = PPR_ORDER.index(name)
    for i, c in enumerate(ppr):
        cname = c.tag.split("}")[1]
        if cname in PPR_ORDER and PPR_ORDER.index(cname) > idx:
            ppr.insert(i, child)
            return
    ppr.append(child)


INLINE = re.compile(r"(==[^=]+==|\*\*[^*]+\*\*|\*[^*\s][^*]*\*)")


def add_runs(par, text, bold=None, italic=None, size=None):
    for tok in INLINE.split(text):
        if not tok:
            continue
        b, i = bold, italic
        if tok.startswith("==") and tok.endswith("==") and len(tok) > 4:
            for sub in INLINE.split(tok[2:-2]):
                if not sub:
                    continue
                bb, ii = b, i
                if sub.startswith("*") and sub.endswith("*") and len(sub) > 1 and not sub.startswith("**"):
                    sub, ii = sub[1:-1], True
                r = par.add_run(sub)
                if bb is not None:
                    r.bold = bb
                if ii is not None:
                    r.italic = ii
                if size:
                    r.font.size = Pt(size)
                from docx.enum.text import WD_COLOR_INDEX
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            continue
        if tok.startswith("**") and tok.endswith("**"):
            tok, b = tok[2:-2], (True if bold is None else bold)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 1:
            tok, i = tok[1:-1], True
        r = par.add_run(tok)
        if b is not None:
            r.bold = b
        if i is not None:
            r.italic = i
        if size:
            r.font.size = Pt(size)


URL_RE = re.compile(r"https?://[^\s<>]+")
OTHER_REPORT_RE = re.compile(
    r"(?i)\b(báo cáo|bc)\s*(số\s*)?(cv\s*)?\d+(\.\d+)*"
    r"|\b(nội dung|công việc)\s+(số\s+)?\d+(\.\d+)*"
    r"|\bthuyết minh (đề tài|nhiệm vụ)")


def add_hyperlink(par, url):
    """Chèn link bấm được (chữ đen, không gạch chân) vào đoạn."""
    rid = par.part.relate_to(url, RT.HYPERLINK, is_external=True)
    h = el("w:hyperlink", **{"r:id": rid})
    r = el("w:r")
    rpr = el("w:rPr")
    rpr.append(el("w:color", **{"w:val": "000000"}))
    r.append(rpr)
    t = el("w:t", **{"xml:space": "preserve"})
    t.text = url
    r.append(t)
    h.append(r)
    par._p.append(h)


def add_ref_runs(par, text):
    """Như add_runs, nhưng URL trong mục tài liệu tham khảo thành hyperlink."""
    pos = 0
    for m in URL_RE.finditer(text):
        url = m.group(0).rstrip(".,;)")
        add_runs(par, text[pos:m.start()], bold=CB)
        add_hyperlink(par, url)
        pos = m.start() + len(url)
    add_runs(par, text[pos:], bold=CB)


def check_rules(md_text, blocks):
    """Cảnh báo: tài liệu thiếu link; câu có dấu hiệu nhắc tới báo cáo khác."""
    w = []
    for b in blocks:
        if b[0] == "ref" and not URL_RE.search(b[2]):
            w.append(f"tài liệu thiếu link: {b[2][:70]}...")
    body = re.sub(r"\A---\n.*?\n---\n", "", md_text, flags=re.S)
    for line in body.splitlines():
        if line.lstrip().startswith("- [@"):
            continue
        m = OTHER_REPORT_RE.search(line)
        if m:
            w.append(f"có thể đang nhắc báo cáo khác ('{m.group(0)}'): {line.strip()[:80]}")
    return w


def para(doc, text="", style=None, **kw):
    p = doc.add_paragraph(style=style)
    if text:
        add_runs(p, text, kw.get("bold"), kw.get("italic"), kw.get("size"))
    pf = p.paragraph_format
    if "align" in kw:
        pf.alignment = kw["align"]
    if "before" in kw:
        pf.space_before = Pt(kw["before"])
    if "after" in kw:
        pf.space_after = Pt(kw["after"])
    if "left" in kw:
        pf.left_indent = Cm(kw["left"])
    if kw.get("no_indent"):
        pf.first_line_indent = Cm(0)
    if kw.get("keep_next"):
        pf.keep_with_next = True
    return p


# ----------------------------------------------------------------- thiết lập
def setup_document(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(MARGINS["top"]), Cm(MARGINS["bottom"])
    sec.left_margin, sec.right_margin = Cm(MARGINS["left"]), Cm(MARGINS["right"])
    sec.header_distance = Cm(1)
    sec.footer_distance = Cm(0.8)

    normal = doc.styles["Normal"]
    style_fmt(normal, first_line=FIRST_LINE)
    rpr = normal.element.get_or_add_rPr()
    rpr.append(el("w:lang", **{"w:val": "vi-VN"}))

    style_fmt(doc.styles["Heading 1"], bold=True, align=J.CENTER,
              page_break=True, keep_next=True)
    style_fmt(doc.styles["Heading 2"], bold=True, keep_next=True)
    style_fmt(doc.styles["Heading 3"], bold=True, italic=True, keep_next=True)
    style_fmt(doc.styles["Heading 4"], bold=True, italic=True, keep_next=True)
    for i in range(1, 5):
        h = doc.styles[f"Heading {i}"]
        h.paragraph_format.first_line_indent = Cm(0)
        pPr = h.element.get_or_add_pPr()
        ol = pPr.find(qn("w:outlineLvl"))
        if ol is None:
            ppr_insert(pPr, el("w:outlineLvl", **{"w:val": i - 1}))

    style_fmt(get_style(doc, "Caption"), size=CAPTION_SIZE, italic=True,
              align=J.CENTER)
    style_fmt(get_style(doc, "Tieu de trang"), bold=True, align=J.CENTER,
              page_break=True, keep_next=True)
    style_fmt(get_style(doc, "Bang"), size=TABLE_SIZE, align=J.JUSTIFY)
    style_fmt(get_style(doc, "Danh sach"), align=J.JUSTIFY)
    style_fmt(get_style(doc, "Tai lieu tham khao"), align=J.LEFT)  # APA 7: căn trái, thụt treo 1,27 cm
    style_fmt(get_style(doc, "Anh"), align=J.CENTER, keep_next=True)
    ref = doc.styles["Tai lieu tham khao"].paragraph_format
    ref.left_indent, ref.first_line_indent = Cm(1.27), Cm(-1.27)
    st = get_style(doc, "Tai lieu tham khao IEEE")
    style_fmt(st, align=J.LEFT, left=IEEE_INDENT)  # IEEE: nhãn [n] + thụt treo, căn trái (URL/DOI dài không bị giãn chữ)
    st.paragraph_format.first_line_indent = Cm(-IEEE_INDENT)
    st.paragraph_format.tab_stops.add_tab_stop(Cm(IEEE_INDENT))

    # mục lục / danh mục hình, bảng
    for name, left in [("toc 1", 0), ("toc 2", 0.6), ("toc 3", 1.2),
                       ("toc 4", 1.8), ("table of figures", 0)]:
        st = get_style(doc, name)
        style_fmt(st, align=J.LEFT, left=left)
        st.paragraph_format.tab_stops.add_tab_stop(
            Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)

    ft = get_style(doc, "Footer")
    style_fmt(ft, align=J.CENTER, before=0, after=0, line=1.0)

    # cập nhật trường (mục lục, số hình/bảng) khi mở file trong Word
    st_el = doc.settings.element
    upd = el("w:updateFields", **{"w:val": "true"})
    after_tags = ["w:hdrShapeDefaults", "w:footnotePr", "w:endnotePr",
                  "w:compat", "w:docVars", "w:rsids", "m:mathPr",
                  "w:themeFontLang", "w:clrSchemeMapping", "w:decimalSymbol",
                  "w:listSeparator"]
    anchor = None
    for child in st_el:
        if any(child.tag == qn(t) for t in after_tags):
            anchor = child
            break
    if anchor is not None:
        anchor.addprevious(upd)
    else:
        st_el.append(upd)


SECT_AFTER_PGNUM = ["cols", "formProt", "vAlign", "noEndnote", "titlePg",
                    "textDirection", "bidi", "rtlGutter", "docGrid",
                    "printerSettings", "sectPrChange"]


def set_page_numbering(sec, fmt, start):
    """Đặt w:pgNumType (kiểu số + số bắt đầu) đúng vị trí trong w:sectPr."""
    sp = sec._sectPr
    old = sp.find(qn("w:pgNumType"))
    if old is not None:
        sp.remove(old)
    pn = el("w:pgNumType", **{"w:fmt": fmt, "w:start": start})
    for tag in SECT_AFTER_PGNUM:
        anchor = sp.find(qn(f"w:{tag}"))
        if anchor is not None:
            anchor.addprevious(pn)
            return
    sp.append(pn)


def footer_page_field(doc, footer):
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.style = doc.styles["Footer"]
    add_field(p, "PAGE", "1")


def setup_sections(doc):
    """Gọi SAU khi dựng bìa + các trang đầu, TRƯỚC thân bài.
    Section 1 = Bìa → hết Danh mục chữ viết tắt: bìa không hiện số (khung bìa
                do cover_frame vẽ); các trang sau đánh số La Mã (trang đầu sau bìa = i).
    Section 2 = Mở đầu → hết: số Ả Rập, bắt đầu lại từ 1."""
    from docx.enum.section import WD_SECTION
    doc.add_section(WD_SECTION.NEW_PAGE)
    front, main = doc.sections[0], doc.sections[1]
    # Section 1
    front.different_first_page_header_footer = True
    front.first_page_footer.is_linked_to_previous = False  # bìa: chân trang trống
    footer_page_field(doc, front.footer)
    set_page_numbering(front, FRONT_NUM_FMT, FRONT_NUM_START)
    # Section 2
    main.different_first_page_header_footer = False
    footer_page_field(doc, main.footer)
    set_page_numbering(main, "decimal", 1)


# ----------------------------------------------------------------- numbering
class Lists:
    def __init__(self, doc):
        self.np = doc.part.numbering_part.element
        self.bullet_abs, self.order_abs = 9001, 9002
        self._abs(self.bullet_abs, [("bullet", "-"), ("bullet", "+")])
        self._abs(self.order_abs, [("decimal", "%1."), ("lowerLetter", "%2)")])
        self.next_id = 9100
        self.bullet_num = self._num(self.bullet_abs)

    def _abs(self, aid, levels):
        a = el("w:abstractNum", **{"w:abstractNumId": aid})
        a.append(el("w:multiLevelType", **{"w:val": "hybridMultilevel"}))
        for ilvl, (fmt, text) in enumerate(levels):
            lvl = el("w:lvl", **{"w:ilvl": ilvl})
            lvl.append(el("w:start", **{"w:val": 1}))
            lvl.append(el("w:numFmt", **{"w:val": fmt}))
            lvl.append(el("w:lvlText", **{"w:val": text}))
            lvl.append(el("w:lvlJc", **{"w:val": "left"}))
            ppr = el("w:pPr")
            ppr.append(el("w:ind", **{"w:left": 720 + 360 * ilvl, "w:hanging": 360}))
            lvl.append(ppr)
            rpr = el("w:rPr")
            rpr.append(el("w:rFonts", **{"w:ascii": FONT, "w:hAnsi": FONT,
                                         "w:hint": "default"}))
            lvl.append(rpr)
            a.append(lvl)
        first_num = self.np.find(qn("w:num"))
        if first_num is not None:
            first_num.addprevious(a)
        else:
            self.np.append(a)

    def _num(self, aid, restart=False):
        nid = self.next_id
        self.next_id += 1
        n = el("w:num", **{"w:numId": nid})
        n.append(el("w:abstractNumId", **{"w:val": aid}))
        if restart:
            for ilvl in (0, 1):
                o = el("w:lvlOverride", **{"w:ilvl": ilvl})
                o.append(el("w:startOverride", **{"w:val": 1}))
                n.append(o)
        self.np.append(n)
        return nid

    def new_ordered(self):
        return self._num(self.order_abs, restart=True)

    @staticmethod
    def apply(p, num_id, ilvl):
        ppr = p._p.get_or_add_pPr()
        numpr = el("w:numPr")
        numpr.append(el("w:ilvl", **{"w:val": ilvl}))
        numpr.append(el("w:numId", **{"w:val": num_id}))
        ppr_insert(ppr, numpr)
        ppr_insert(ppr, el("w:ind", **{"w:left": 720 + 360 * ilvl, "w:hanging": 360}))


# ----------------------------------------------------------------- parser
def parse_markdown(text):
    meta = {}
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.S)
    if m:
        meta = yaml.safe_load(m.group(1)) or {}
        text = text[m.end():]
    lines = text.splitlines()
    blocks, buf, i = [], [], 0

    def flush():
        if buf:
            blocks.append(("p", " ".join(s.strip() for s in buf)))
            buf.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            flush(); i += 1; continue
        mh = re.match(r"^(#{1,4})\s+(.*?)\s*$", ln)
        if mh:
            flush()
            title = mh.group(2)
            unnum = title.endswith("{-}")
            if title.endswith("{front}"):
                unnum = "front"  # trang đầu (Lời cam đoan, Lời cảm ơn…) trước Mục lục
            title = title.replace("{-}", "").replace("{front}", "").strip()
            blocks.append(("h", len(mh.group(1)), title, unnum)); i += 1; continue
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            flush(); blocks.append(("eq", s[2:-2].strip())); i += 1; continue
        if s.startswith(">>"):
            flush(); blocks.append(("sig", s[2:].strip())); i += 1; continue
        mi = re.match(r"^!\[(.*?)\]\((.*?)\)\s*$", s)
        if mi:
            flush(); blocks.append(("img", mi.group(1), mi.group(2))); i += 1; continue
        mc = re.match(r"^(Bảng|Table)\s*:\s*(.+)$", s)
        if mc and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            flush(); blocks.append(("tcap", mc.group(2))); i += 1; continue
        if s.startswith("|"):
            flush()
            rows, centers = [], set()
            while i < len(lines) and lines[i].strip().startswith("|"):
                r = lines[i].strip().strip("|")
                cells = [c.strip() for c in r.split("|")]
                if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    # |:---:| -> cột căn giữa (ngang + dọc)
                    centers = {j for j, c in enumerate(cells)
                               if c.startswith(":") and c.endswith(":")}
                else:
                    rows.append(cells)
                i += 1
            blocks.append(("table", rows, centers)); continue
        mb = re.match(r"^(\s*)([-*+])\s+(.*)$", ln)
        mo = re.match(r"^(\s*)(\d+|[a-z])[.)]\s+(.*)$", ln)
        if mb or mo:
            flush()
            mm = mb or mo
            lvl = 1 if len(mm.group(1).expandtabs(4)) >= 2 else 0
            blocks.append(("li", "ul" if mb else "ol", lvl, mm.group(3)))
            i += 1; continue
        buf.append(ln); i += 1
    flush()
    return meta, blocks



# ----------------------------------------------------------------- trích dẫn
CITE = re.compile(r"\[(@[^\]\s][^\]]*)\]")
REF_KEY = re.compile(r"^\[@([^\]\s;,]+)\]\s*(.*)$")


def _fmt_nums(nums):
    """[1], [2], [3], [5] -> "[1]–[3], [5]" (chuẩn IEEE)."""
    nums = sorted(set(nums))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            out.append(f"[{nums[i]}]–[{nums[j]}]")
        else:
            out.extend(f"[{n}]" for n in nums[i:j + 1])
        i = j + 1
    return ", ".join(out)


def _keys(group):
    return [k.strip().lstrip("@").strip() for k in re.split(r"[;,]", group)
            if k.strip()]


def resolve_citations(blocks, style=REF_STYLE):
    """Đánh số trích dẫn [@key] theo thứ tự xuất hiện, thay bằng [n];
    chuyển các mục trong phần Tài liệu tham khảo thành block ("ref", n, text)."""
    warns = []
    in_refs, refs, body_idx = False, [], []
    for i, b in enumerate(blocks):
        if b[0] == "h":
            in_refs = b[1] == 1 and strip_accents(b[2]) in REF_TITLES
            body_idx.append(i)
            if in_refs:
                ref_head = i
            continue
        if in_refs and b[0] in ("p", "li"):
            txt = b[1] if b[0] == "p" else b[3]
            m = REF_KEY.match(txt.strip())
            refs.append((m.group(1), m.group(2)) if m else (None, txt.strip()))
            blocks[i] = None
        else:
            body_idx.append(i)

    def texts(b):
        if b[0] in ("p", "tcap", "sig"):
            return [b[1]]
        if b[0] == "li":
            return [b[3]]
        if b[0] == "img":
            return [b[1]]
        if b[0] == "h":
            return [b[2]]
        if b[0] == "table":
            return [c for row in b[1] for c in row]
        return []

    order = []
    for i in body_idx:
        for t in texts(blocks[i]):
            for g in CITE.findall(t):
                for k in _keys(g):
                    if k not in order:
                        order.append(k)

    defined = {k: t for k, t in refs if k}
    if style == "apa":
        new_refs = [t for _, t in refs]
        num = {}
    else:
        num = {}
        for k in order:
            if k in defined:
                num[k] = len(num) + 1
            else:
                warns.append(f"Trích dẫn [@{k}] không có trong danh mục tài liệu tham khảo.")
        new_refs = [defined[k] for k in num]
        for k, t in refs:
            if k is None:
                if defined:
                    warns.append(f"Tài liệu không có khoá [@...]: {t[:60]}…")
                new_refs.append(t)
            elif k not in num:
                warns.append(f"Tài liệu [@{k}] có trong danh mục nhưng không được trích dẫn trong bài.")
                new_refs.append(t)

    def repl(m):
        ks = _keys(m.group(1))
        if style == "apa":
            return m.group(0)
        nums = [num[k] for k in ks if k in num]
        bad = [k for k in ks if k not in num]
        s = _fmt_nums(nums)
        if bad:
            s = ", ".join(filter(None, [s] + [f"[?{k}]" for k in bad]))
        return s

    def sub(t):
        return CITE.sub(repl, t) if t else t

    out = []
    for i, b in enumerate(blocks):
        if b is None:
            continue
        k = b[0]
        if k in ("p", "tcap", "sig"):
            b = (k, sub(b[1]))
        elif k == "li":
            b = (k, b[1], b[2], sub(b[3]))
        elif k == "img":
            b = (k, sub(b[1]), b[2])
        elif k == "h":
            b = (k, b[1], sub(b[2]), b[3])
        elif k == "table":
            b = (k, [[sub(c) for c in row] for row in b[1]], b[2])
        out.append(b)
        if refs and k == "h" and i == ref_head:
            if style == "apa":
                out.extend(("ref", None, t) for t in sorted(new_refs, key=strip_accents))
            else:
                out.extend(("ref", n, t) for n, t in enumerate(new_refs, 1))
    return out, warns


# ----------------------------------------------------------------- trang bìa
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
WPS_NS = "http://schemas.microsoft.com/office/word/2010/wordprocessingShape"


def _frame_rect(shape_id, off, w, h, line):
    """Hình chữ nhật không nền, viền đen, neo theo trang, nằm sau chữ (đơn vị EMU)."""
    return parse_xml(
        f'<mc:AlternateContent xmlns:mc="{MC_NS}" {nsdecls("w", "wp", "a")}>'
        '<mc:Choice Requires="wps"><w:drawing>'
        '<wp:anchor distT="0" distB="0" distL="0" distR="0" simplePos="0" '
        f'relativeHeight="{251650000 + shape_id}" behindDoc="1" locked="0" '
        'layoutInCell="1" allowOverlap="1">'
        '<wp:simplePos x="0" y="0"/>'
        f'<wp:positionH relativeFrom="page"><wp:posOffset>{off}</wp:posOffset></wp:positionH>'
        f'<wp:positionV relativeFrom="page"><wp:posOffset>{off}</wp:posOffset></wp:positionV>'
        f'<wp:extent cx="{w}" cy="{h}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:wrapNone/><wp:docPr id="{shape_id}" name="Khung bia {shape_id}"/>'
        '<wp:cNvGraphicFramePr/>'
        f'<a:graphic><a:graphicData uri="{WPS_NS}"><wps:wsp xmlns:wps="{WPS_NS}">'
        '<wps:cNvSpPr/><wps:spPr>'
        f'<a:xfrm><a:off x="0" y="0"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/>'
        f'<a:ln w="{line}"><a:solidFill><a:srgbClr val="000000"/></a:solidFill></a:ln>'
        '</wps:spPr><wps:bodyPr/></wps:wsp></a:graphicData></a:graphic>'
        '</wp:anchor></w:drawing></mc:Choice></mc:AlternateContent>')


def cover_frame(doc, par):
    """Khung nét đôi CHỈ trên trang bìa: 2 hình chữ nhật (ngoài dày, trong mảnh)
    neo vào đoạn đầu của bìa, định vị theo trang. Không dùng viền trang
    (pgBorders) vì viền trang áp cho cả section — nhiều phần mềm vẽ cả sang
    Mục lục → Danh mục."""
    pw, ph, pt = Cm(21), Cm(29.7), 12700  # EMU; 1 pt = 12700 EMU
    r = par.add_run()
    for inset, line in ((FRAME_OFFSET_PT, FRAME_OUTER_PT),
                        (FRAME_OFFSET_PT + FRAME_GAP_PT, FRAME_INNER_PT)):
        off = int(inset * pt)
        r._r.append(_frame_rect(doc.part.next_id, off, pw - 2 * off,
                                ph - 2 * off, int(line * pt)))


def cover(doc, meta, logo):
    # Đầu bìa CHỈ 2 dòng: Bộ chủ quản → Học viện. Không in khoa/đơn vị khác
    # (khoá "khoa" trong YAML, nếu có, bị bỏ qua ở chế độ môn học).
    big = dict(no_indent=True, align=J.CENTER, before=0, after=0)
    p = para(doc, MINISTRY, bold=MINISTRY_BOLD, size=14, before=24, after=0,
             no_indent=True, align=J.CENTER)
    cover_frame(doc, p)  # khung nét đôi chỉ trên trang bìa
    para(doc, SCHOOL, bold=True, size=14, before=0, after=0,
         no_indent=True, align=J.CENTER)
    # đường kẻ ngắn
    p = para(doc, "", no_indent=True, before=0, after=18)
    p.paragraph_format.left_indent = Cm(5.25)
    p.paragraph_format.right_indent = Cm(5.25)
    pbdr = el("w:pBdr")
    pbdr.append(el("w:bottom", **{"w:val": "single", "w:sz": 8, "w:space": 1,
                                   "w:color": "000000"}))
    ppr_insert(p._p.get_or_add_pPr(), pbdr)
    # logo
    p = para(doc, "", **big)
    add_logo(p, logo, 4.5)
    loai = str(meta.get("loai_tai_lieu", "TIỂU LUẬN")).upper()
    mon = str(meta.get("mon", "")).upper()
    para(doc, loai, bold=True, size=24, no_indent=True, align=J.CENTER,
         before=72, after=0)
    para(doc, f"MÔN {mon}".strip(), bold=True, size=24, no_indent=True,
         align=J.CENTER, before=0, after=12)
    if meta.get("de_tai"):
        para(doc, f"Đề tài: {meta['de_tai']}", bold=True, size=16,
             no_indent=True, align=J.CENTER, after=36)
    # dòng địa điểm - thời gian: khung neo đáy trang; đặt TRƯỚC khối Lớp/Nhóm
    # để LibreOffice cũng neo vào trang bìa (không bị đẩy sang trang 2)
    noi = meta.get("dia_diem", "Hà Nội")
    tg = meta.get("thoi_gian", "")
    p = para(doc, f"{noi}, {tg}".strip(", "), bold=True, italic=True, size=14,
             no_indent=True, align=J.CENTER, before=0, after=0)
    ppr = p._p.get_or_add_pPr()
    fr = el("w:framePr", **{"w:w": int(TEXT_WIDTH_CM * 567), "w:wrap": "around",
                            "w:vAnchor": "margin", "w:hAnchor": "margin",
                            "w:xAlign": "center", "w:yAlign": "bottom"})
    ppr_insert(ppr, fr)
    for label, key in [("Lớp", "lop"), ("Nhóm", "nhom"),
                       ("Giảng viên", "giang_vien")]:
        if meta.get(key) is not None:
            para(doc, f"{label}: {meta[key]}", bold=True, size=14,
                 no_indent=True, align=J.LEFT, left=4.0, before=0, after=6)


def is_datn(meta):
    """Chế độ Đồ án tốt nghiệp: loai_tai_lieu có chữ "đồ án"."""
    return "do an" in strip_accents(str(meta.get("loai_tai_lieu", "")))


def cover_datn(doc, meta, logo):
    """Bìa ĐATN: Bộ → Học viện → (Khoa, nếu có khoá `khoa`) → logo →
    ĐỒ ÁN TỐT NGHIỆP ĐẠI HỌC → (Ngành) → ĐỀ TÀI → khối thông tin → địa điểm, thời gian."""
    p = para(doc, MINISTRY, bold=MINISTRY_BOLD, size=14, before=24, after=0,
             no_indent=True, align=J.CENTER)
    cover_frame(doc, p)
    para(doc, SCHOOL, bold=True, size=14, before=0, after=0,
         no_indent=True, align=J.CENTER)
    if meta.get("khoa"):
        para(doc, str(meta["khoa"]).upper(), bold=True, size=14, before=0,
             after=0, no_indent=True, align=J.CENTER)
    p = para(doc, "", no_indent=True, before=0, after=12)
    p.paragraph_format.left_indent = Cm(5.25)
    p.paragraph_format.right_indent = Cm(5.25)
    pbdr = el("w:pBdr")
    pbdr.append(el("w:bottom", **{"w:val": "single", "w:sz": 8, "w:space": 1,
                                   "w:color": "000000"}))
    ppr_insert(p._p.get_or_add_pPr(), pbdr)
    p = para(doc, "", no_indent=True, align=J.CENTER, before=0, after=0)
    add_logo(p, logo, 4)
    loai = str(meta.get("loai_tai_lieu") or "Đồ án tốt nghiệp").upper()
    if loai.strip() == "ĐỒ ÁN TỐT NGHIỆP":
        loai = "ĐỒ ÁN TỐT NGHIỆP ĐẠI HỌC"
    para(doc, loai, bold=True, size=22, no_indent=True, align=J.CENTER,
         before=36, after=0)
    if meta.get("nganh"):
        para(doc, f"NGÀNH: {str(meta['nganh']).upper()}", bold=True, size=14,
             no_indent=True, align=J.CENTER, before=6, after=0)
    if meta.get("de_tai"):
        para(doc, "ĐỀ TÀI:", bold=True, size=14, no_indent=True,
             align=J.CENTER, before=24, after=0)
        para(doc, str(meta["de_tai"]).upper(), bold=True, size=16,
             no_indent=True, align=J.CENTER, before=0, after=30)
    noi = meta.get("dia_diem", "Hà Nội")
    tg = meta.get("thoi_gian", "")
    p = para(doc, f"{noi}, {tg}".strip(", "), bold=True, italic=True, size=14,
             no_indent=True, align=J.CENTER, before=0, after=0)
    ppr = p._p.get_or_add_pPr()
    ppr_insert(ppr, el("w:framePr", **{"w:w": int(TEXT_WIDTH_CM * 567),
                                       "w:wrap": "around", "w:vAnchor": "margin",
                                       "w:hAnchor": "margin", "w:xAlign": "center",
                                       "w:yAlign": "bottom"}))
    gv = meta.get("giang_vien_huong_dan") or meta.get("giang_vien")
    rows = [("Người hướng dẫn", gv), ("Sinh viên thực hiện", meta.get("sinh_vien")),
            ("Mã sinh viên", meta.get("ma_sinh_vien")), ("Lớp", meta.get("lop")),
            ("Khóa", meta.get("khoa_hoc")), ("Hệ", meta.get("he_dao_tao"))]
    for label, val in rows:
        if val:
            p = para(doc, "", no_indent=True, align=J.LEFT, left=DATN_INFO_LEFT,
                     before=0, after=4)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(DATN_INFO_TAB))
            add_runs(p, f"{label}:", bold=True)
            add_runs(p, f"\t{val}", bold=True)


def nhan_xet_page(doc, title, signer):
    """Trang nhận xét để giảng viên viết tay: dòng chấm, điểm, chữ ký."""
    page_title(doc, title, in_toc=False)
    for _ in range(NHAN_XET_LINES):
        p = para(doc, "", no_indent=True, before=0, after=0)
        p.paragraph_format.tab_stops.add_tab_stop(
            Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        p.add_run("\t")
    para(doc, "Điểm: ……………… (Bằng chữ: …………………………………)", bold=CB,
         no_indent=True, before=12)
    para(doc, "Hà Nội, ngày …… tháng …… năm 20……", italic=True,
         no_indent=True, align=J.CENTER, left=8, before=12, after=0)
    para(doc, signer, bold=True, no_indent=True, align=J.CENTER, left=8,
         before=0, after=0)
    para(doc, "(Ký và ghi rõ họ tên)", italic=True, no_indent=True,
         align=J.CENTER, left=8, before=0)


# ----------------------------------------------------------------- các trang đầu
def page_title(doc, text, in_toc=True):
    if in_toc:
        return doc.add_paragraph(text.upper(), style="Heading 1")
    return doc.add_paragraph(text.upper(), style="Tieu de trang")


def make_table(doc, rows, widths=None, center_cols=()):
    """Bảng 13 pt: mọi ô căn giữa theo chiều dọc; hàng tiêu đề đậm, căn giữa;
    ô dữ liệu căn đều 2 bên, riêng các cột trong center_cols căn giữa."""
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate(rows):
        for ci in range(ncol):
            cell = t.cell(ri, ci)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.style = doc.styles["Bang"]
            txt = row[ci] if ci < len(row) else ""
            if ri == 0:
                p.alignment = J.CENTER
                add_runs(p, txt, bold=True)
            else:
                if ci in center_cols:
                    p.alignment = J.CENTER
                add_runs(p, txt, bold=CB)
            if widths:
                cell.width = Cm(widths[ci])
    trpr = t.rows[0]._tr.get_or_add_trPr()
    trpr.append(el("w:tblHeader"))
    return t


def front_matter(doc, meta, n_fig, n_tab, front_blocks=(), lists=None, base_dir="."):
    if is_datn(meta) and meta.get("trang_nhan_xet"):
        nhan_xet_page(doc, "Nhận xét của giảng viên hướng dẫn", "Giảng viên hướng dẫn")
        nhan_xet_page(doc, "Nhận xét của giảng viên phản biện", "Giảng viên phản biện")
    if front_blocks:
        body(doc, front_blocks, base_dir, lists, front=True)
    page_title(doc, "Mục lục", in_toc=False)  # cùng section với bìa → tự sang trang
    p = doc.add_paragraph(style="toc 1")
    add_field(p, 'TOC \\o "1-4" \\h \\z \\u',
              "Nhấn chuột phải vào đây → Update Field (F9) để cập nhật mục lục.")

    members = meta.get("thanh_vien") or []
    if members:
        page_title(doc, "Danh sách thành viên")
        rows = [["STT", "Họ và tên", "Mã sinh viên", "Ghi chú"]]
        for k, m in enumerate(members, 1):
            if isinstance(m, dict):
                m = [m.get("ho_ten", ""), m.get("msv", ""), m.get("ghi_chu", "")]
            m = list(m) + ["", "", ""]
            rows.append([str(k), str(m[0]), str(m[1]), str(m[2] or "")])
        make_table(doc, rows, widths=[1.5, 6, 4.5, 4.5], center_cols=(0,))

    if n_fig:
        page_title(doc, "Danh mục hình ảnh")
        p = doc.add_paragraph(style="table of figures")
        add_field(p, 'TOC \\h \\z \\c "Hình"', "Cập nhật trường (F9) để hiện danh mục hình.")
    if n_tab:
        page_title(doc, "Danh mục bảng biểu")
        p = doc.add_paragraph(style="table of figures")
        add_field(p, 'TOC \\h \\z \\c "Bảng"', "Cập nhật trường (F9) để hiện danh mục bảng.")

    abbr = meta.get("viet_tat") or []
    if abbr:
        if isinstance(abbr, dict):
            abbr = list(abbr.items())
        abbr = sorted(([str(a[0]), str(a[1])] for a in abbr),
                      key=lambda x: strip_accents(x[0]))
        page_title(doc, "Danh mục chữ viết tắt")
        make_table(doc, [["Chữ viết tắt", "Ý nghĩa"]] + abbr, widths=[4.5, 12])


# ----------------------------------------------------------------- nội dung
def caption(doc, kind, n, text, keep_next=False):
    p = doc.add_paragraph(style="Caption")
    r = p.add_run(f"{kind} ")
    add_field(p, f"SEQ {kind} \\* ARABIC", str(n))
    p.add_run(": ")
    add_runs(p, text, bold=CB)
    if keep_next:
        p.paragraph_format.keep_with_next = True
    return p


def body(doc, blocks, base_dir, lists, front=False):
    ch = [0, 0, 0, 0]
    n_fig = n_tab = 0
    pending_tcap = None
    cur_ol = None
    prev_kind = None
    cur_unnum = False

    for b in blocks:
        kind = b[0]
        if kind == "h":
            _, lvl, title, unnum = b
            in_refs = lvl == 1 and strip_accents(title) in REF_TITLES
            if front and lvl == 1:  # Lời cam đoan / Lời cảm ơn: tiêu đề trang, không vào mục lục
                page_title(doc, title, in_toc=False)
                cur_ol = None; prev_kind = kind
                continue
            if lvl == 1:
                cur_unnum = bool(unnum or in_refs)
                if unnum or in_refs:
                    text = title.upper()
                else:
                    ch[0] += 1; ch[1:] = [0, 0, 0]
                    text = CHAPTER_FMT.format(n=ch[0], title=title.upper())
            elif cur_unnum:
                text = title
            else:
                ch[lvl - 1] += 1
                for k in range(lvl, 4):
                    ch[k] = 0
                num = ".".join(str(x) for x in ch[:lvl])
                text = f"{num}{SUB_SEP}{title}"
            hp = doc.add_paragraph(text, style=f"Heading {lvl}")
            if prev_kind is None:  # đầu Section 2: đã sang trang nhờ section break
                hp.paragraph_format.page_break_before = False
            cur_ol = None
        elif kind == "ref":
            _, n, txt = b
            if n is None:  # APA
                p = doc.add_paragraph(style="Tai lieu tham khao")
            else:          # IEEE: "[n]<tab>nội dung", thụt treo
                p = doc.add_paragraph(style="Tai lieu tham khao IEEE")
                p.add_run(f"[{n}]\t")
            add_ref_runs(p, txt)
        elif kind == "p":
            p = doc.add_paragraph(style="Normal")
            add_runs(p, b[1], bold=CB)
            cur_ol = None
        elif kind == "sig":  # dòng ">>": khối chữ ký nửa phải trang
            p = doc.add_paragraph(style="Normal")
            add_runs(p, b[1])
            pf = p.paragraph_format
            pf.alignment, pf.first_line_indent = J.CENTER, Cm(0)
            pf.left_indent, pf.space_before, pf.space_after = Cm(8), Pt(0), Pt(0)
            cur_ol = None
        elif kind == "li":
            _, typ, lvl, txt = b
            p = doc.add_paragraph(style="Danh sach")
            add_runs(p, txt, bold=CB)
            if typ == "ul":
                Lists.apply(p, lists.bullet_num, lvl)
            else:
                if cur_ol is None or (lvl == 0 and prev_kind != "li"):
                    cur_ol = lists.new_ordered()
                Lists.apply(p, cur_ol, lvl)
        elif kind == "img":
            _, cap, path = b
            full = path if os.path.isabs(path) else os.path.join(base_dir, path)
            p = doc.add_paragraph(style="Anh")
            if os.path.exists(full):
                w = MAX_IMG_CM
                try:
                    from PIL import Image
                    with Image.open(full) as im:
                        dpi = (im.info.get("dpi") or (96, 96))[0] or 96
                        w = min(MAX_IMG_CM, im.width / dpi * 2.54)
                except Exception:
                    pass
                p.add_run().add_picture(full, width=Cm(w))
            else:
                add_runs(p, f"==[CHÈN HÌNH: {path}]==", italic=True)
            if cap:
                n_fig += 1
                caption(doc, "Hình", n_fig, cap)
            cur_ol = None
        elif kind == "eq":
            p = doc.add_paragraph(style="Anh")
            p.paragraph_format.keep_with_next = False
            png = render_eq(b[1])
            from PIL import Image
            with Image.open(png) as im:
                wcm = im.width / 300 * 2.54
            p.add_run().add_picture(png, width=Cm(min(wcm, MAX_IMG_CM)))
            cur_ol = None
        elif kind == "tcap":
            pending_tcap = b[1]
        elif kind == "table":
            if pending_tcap:
                n_tab += 1
                caption(doc, "Bảng", n_tab, pending_tcap, keep_next=True)
                pending_tcap = None
            make_table(doc, b[1], center_cols=b[2])
            doc.add_paragraph(style="Bang").paragraph_format.space_after = Pt(0)
            cur_ol = None
        prev_kind = kind
    return n_fig, n_tab


_EQ_N = [0]
def render_eq(tex):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "stix"
    _EQ_N[0] += 1
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eq_png", f"eq{_EQ_N[0]}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=16)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03, transparent=False, facecolor="white")
    plt.close(fig)
    return out


def count_captions(blocks):
    nf = sum(1 for b in blocks if b[0] == "img" and b[1])
    nt = sum(1 for k, b in enumerate(blocks) if b[0] == "tcap")
    return nf, nt


def build(md_path, out_path, logo=None, ref_style=REF_STYLE):
    with open(md_path, encoding="utf-8") as f:
        md_text = f.read()
    meta, blocks = parse_markdown(md_text)
    blocks, warns = resolve_citations(blocks, ref_style)
    warns += check_rules(md_text, blocks)
    for w in warns:
        print("CẢNH BÁO:", w, file=sys.stderr)
    doc = Document()
    setup_document(doc)
    lists = Lists(doc)
    # xoá đoạn trống mặc định
    for p in list(doc.paragraphs):
        p._p.getparent().remove(p._p)
    base_dir = os.path.dirname(os.path.abspath(md_path))
    # tách các mục "# ... {front}" (Lời cam đoan, Lời cảm ơn…) ra trước Mục lục
    front_blocks, main_blocks, in_front = [], [], False
    for b in blocks:
        if b[0] == "h" and b[1] == 1:
            in_front = b[3] == "front"
        (front_blocks if in_front else main_blocks).append(b)
    (cover_datn if is_datn(meta) else cover)(doc, meta, logo)
    nf, nt = count_captions(main_blocks)
    front_matter(doc, meta, nf, nt, front_blocks, lists, base_dir)
    setup_sections(doc)
    body(doc, main_blocks, base_dir, lists)
    doc.core_properties.title = str(meta.get("de_tai", ""))
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--logo", default=None,
                    help="Đường dẫn logo (mặc định: ptit-logo.png cạnh script, "
                         "không có thì dùng logo nhúng sẵn)")
    ap.add_argument("--no-logo", action="store_true",
                    help="Không chèn logo (bìa hiện ô [Chèn logo PTIT])")
    ap.add_argument("--ref-style", choices=["ieee", "apa"], default=REF_STYLE)
    a = ap.parse_args()
    logo = a.logo
    if not logo and not a.no_logo:
        here = os.path.dirname(os.path.abspath(__file__))
        cand = os.path.join(here, "ptit-logo.png")
        logo = cand if os.path.exists(cand) else embedded_logo()
    print(build(a.input, a.output, logo, a.ref_style))