"""Các hàm tải 14 chuỗi thô của ``final/data/feature_shortlist.md`` (mục 1).

Mọi hàm ``fetch_*`` trả về ``pd.Series`` có index là ngày lịch, sắp xếp từ cũ đến
mới, giá trị **đúng như nguồn công bố**: chưa lùi ngày, chưa điền chỗ trống, chưa
biến đổi. Việc lùi theo độ trễ công bố và căn theo lịch phiên vàng là việc của
``build_processed``.

Nguồn (tất cả miễn phí, không cần API key):

* Yahoo Finance chart API: vàng, bạc, DXY, dầu WTI, S&P 500. Gọi thẳng API thay vì
  qua thư viện ``yfinance`` để bớt một phụ thuộc; giá đóng cửa giống hệt
  ``yfinance.download(auto_adjust=False)``.
* FRED ``fredgraph.csv``: DFII10, DGS2, T10YIE. Khi FRED từ chối kết nối (xảy ra ở
  một số mạng), dùng file đường cong lợi suất hằng ngày của Bộ Tài chính Mỹ
  (U.S. Treasury). Chuỗi H.15 của FRED được lấy từ chính các đường cong này, và
  FRED định nghĩa T10YIE = DGS10 − DFII10, nên nguồn dự phòng cho ra cùng con số
  (đã đối chiếu: trùng 100% với dataset cũ).
* API thị trường của NY Fed: EFFR, lấy từ chính nơi công bố.
* File GPR theo ngày của Caldara & Iacoviello: GPRD, GPRD_THREAT, GPRD_ACT.
* API lịch sử của SPDR Gold Shares: lượng vàng quỹ GLD nắm giữ (tấn), từ 18/11/2004.
* Báo cáo Commitments of Traders của CFTC (bản legacy, chỉ hợp đồng tương lai):
  vị thế của nhóm đầu cơ (non-commercial) trên vàng COMEX, theo tuần.
"""

from __future__ import annotations

import io
import json
import subprocess
import time
import urllib.request
import zipfile
from datetime import date

import pandas as pd

# Một số nguồn (Yahoo, Treasury) chặn client không giống trình duyệt.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

YAHOO_URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
             "?period1={p1}&period2={p2}&interval=1d&events=history")
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
# Treasury chia file theo từng năm; {kind} chọn đường cong danh nghĩa hay thực.
TREASURY_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
                "daily-treasury-rates.csv/{year}/all?type={kind}&field_tdr_date_value={year}"
                "&page&_format=csv")
TREASURY_KIND = {"nominal": "daily_treasury_yield_curve",
                 "real": "daily_treasury_real_yield_curve"}
NYFED_EFFR_URL = ("https://markets.newyorkfed.org/api/rates/unsecured/effr/search.csv"
                  "?startDate={start}&endDate={end}")
GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
GLD_URL = "https://api.spdrgoldshares.com/api/v1/historical-archive?product=GLD&exchange=NYSE"
CFTC_URL = "https://www.cftc.gov/files/dea/history/deacot{year}.zip"
# CFTC trả 403 cho User-Agent giả trình duyệt nhưng cho phép client tự khai tên thật.
CFTC_USER_AGENT = "DATN-module3-data/1.0"
GOLD_COT_CODE = "088691"  # mã hợp đồng vàng COMEX trong báo cáo CFTC


# --------------------------------------------------------------------------- HTTP
def get(url: str, timeout: int = 60, attempts: int = 3, user_agent: str = USER_AGENT) -> bytes:
    """Tải nội dung một URL, trả về bytes.

    Thử ``urllib`` tối đa ``attempts`` lần, nghỉ 1s, 2s, 4s... giữa các lần (nguồn
    công khai hay lỗi tạm thời). Nếu vẫn hỏng thì thử ``curl``, vì trên một số máy
    Windows ``urllib`` bị treo trong khi ``curl`` trả lời ngay. Cả hai đều hỏng thì
    báo ``RuntimeError`` để nơi gọi quyết định dùng nguồn dự phòng hay bỏ qua.
    ``user_agent`` đổi được cho nguồn nào chặn kiểu mặc định (CFTC).
    """
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": user_agent})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as error:  # noqa: BLE001 - lỗi mạng tạm thời, thử lại
            last = error
            if attempt < attempts - 1:
                time.sleep(2 ** attempt)
    # --fail: lỗi HTTP (403, 404...) trả mã khác 0 thay vì trả trang lỗi như dữ liệu.
    result = subprocess.run(
        ["curl", "-sSL", "--fail", "--max-time", str(timeout), "-A", user_agent, url],
        capture_output=True, check=False,
    )
    if result.returncode == 0 and result.stdout:
        return result.stdout
    raise RuntimeError(f"GET failed: {url} ({last}; curl {result.returncode})")


def _clean(series: pd.Series, name: str) -> pd.Series:
    """Chuẩn hoá một chuỗi vừa tải về cùng một dạng cho mọi nguồn.

    - Ép kiểu số, bỏ ô trống / ô không phải số.
    - Làm tròn 6 chữ số thập phân: Yahoo trả giá dạng float32 (334.79998779296875);
      không làm tròn thì mỗi lần ghi lại file, chữ số cuối đổi lặt vặt và git báo
      thay đổi vô nghĩa.
    - Index về ngày (bỏ múi giờ, bỏ giờ phút), bỏ ngày trùng (giữ bản sau cùng),
      sắp xếp tăng dần, đặt tên index ``date`` và tên chuỗi ``name``.
    """
    series = pd.to_numeric(series, errors="coerce").dropna().round(6)
    series.index = pd.DatetimeIndex(series.index).tz_localize(None).normalize()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    series.index.name = "date"
    series.name = name
    return series


# ------------------------------------------------------------------------- Yahoo
def fetch_yahoo(ticker: str, name: str, start: str) -> pd.Series:
    """Giá đóng cửa ngày (chưa điều chỉnh) của một mã Yahoo, từ ``start`` đến nay.

    - Mốc thời gian của Yahoo là giây UTC; đổi sang múi giờ của sàn trước khi lấy
      ngày, để phiên không bị lệch sang ngày khác.
    - Bỏ thanh của ngày hiện tại trên sàn: đó là giá đang giao dịch, chưa phải giá
      chốt. Hợp đồng tương lai mở lại tối Chủ nhật nên Yahoo có thể đã ghi sẵn thanh
      của thứ Hai; cũng bị bỏ theo quy tắc này. Dataset cũ từng dính lỗi này ở phiên
      cuối (15/10/2026, lệch 20 USD).
    """
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int(time.time()) + 86_400  # đến hết ngày mai, để chắc lấy đủ phiên mới nhất
    payload = json.loads(get(YAHOO_URL.format(ticker=urllib.request.quote(ticker), p1=p1, p2=p2)))
    result = payload["chart"]["result"][0]
    zone = result["meta"]["exchangeTimezoneName"]
    stamps = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(zone)
    close = result["indicators"]["quote"][0]["close"]
    series = _clean(pd.Series(close, index=stamps.tz_localize(None)), name)
    today = pd.Timestamp.now(tz=zone).normalize().tz_localize(None)
    return series[series.index < today]


# ---------------------------------------------------------------- FRED / Treasury
def fetch_fred(series_id: str, name: str) -> pd.Series:
    """Toàn bộ lịch sử một chuỗi FRED qua ``fredgraph.csv`` (không cần API key).

    Chỉ thử một lần, chờ tối đa 30s: nếu mạng chặn FRED thì báo lỗi nhanh để
    chuyển sang Treasury, không mất vài phút thử đi thử lại.
    """
    raw = get(FRED_URL.format(series_id=series_id), timeout=30, attempts=1)
    frame = pd.read_csv(io.BytesIO(raw), parse_dates=[0], index_col=0)
    return _clean(frame.iloc[:, 0], name)


def _treasury_curve(curve: str, start: str) -> pd.DataFrame:
    """Ghép các file theo năm của một đường cong Treasury, từ năm của ``start`` đến
    năm nay. ``curve`` là ``"nominal"`` (danh nghĩa) hoặc ``"real"`` (thực, TIPS).
    Mỗi cột là một kỳ hạn ("2 Yr", "10 Yr" với danh nghĩa; "10 YR" với thực)."""
    frames = []
    for year in range(pd.Timestamp(start).year, date.today().year + 1):
        raw = get(TREASURY_URL.format(year=year, kind=TREASURY_KIND[curve]))
        if not raw.strip():  # năm chưa có đường cong (đường cong thực bắt đầu 2003)
            continue
        frame = pd.read_csv(io.BytesIO(raw))
        frame.index = pd.to_datetime(frame.pop("Date"), format="%m/%d/%Y")
        frames.append(frame)
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="last")]


def fetch_treasury(curve: str, column: str | None, name: str, start: str) -> pd.Series:
    """Nguồn dự phòng cho FRED: một kỳ hạn của đường cong Treasury.

    - ``curve="real", column="10 YR"``  → thay DFII10 (lợi suất thực 10 năm).
    - ``curve="nominal", column="2 Yr"`` → thay DGS2 (lợi suất 2 năm).
    - ``curve="breakeven"``             → thay T10YIE: lợi suất danh nghĩa 10 năm trừ
      lợi suất thực 10 năm, làm tròn 2 chữ số như FRED công bố.
    """
    if curve == "breakeven":
        nominal = _treasury_curve("nominal", start)["10 Yr"]
        real = _treasury_curve("real", start)["10 YR"]
        return _clean((nominal - real).dropna().round(2), name)
    return _clean(_treasury_curve(curve, start)[column], name)


# -------------------------------------------------------------------------- EFFR
def fetch_nyfed_effr(name: str, start: str) -> pd.Series:
    """Lãi suất Fed hiệu dụng (EFFR, %) theo ngày từ API của NY Fed, ``start`` → nay.

    File trả về gồm nhiều loại lãi suất và xếp mới nhất trước; chỉ giữ dòng
    ``Rate Type == EFFR``, ``_clean`` sắp xếp lại từ cũ đến mới.
    """
    raw = get(NYFED_EFFR_URL.format(start=start, end=date.today().isoformat()))
    table = pd.read_csv(io.BytesIO(raw))
    table = table[table["Rate Type"].astype(str).str.strip() == "EFFR"]
    dates = pd.to_datetime(table["Effective Date"], format="%m/%d/%Y")
    return _clean(pd.Series(table["Rate (%)"].to_numpy(), index=dates), name)


# --------------------------------------------------------------------------- GPR
def fetch_gpr_workbook() -> pd.DataFrame:
    """Tải cả file GPR theo ngày (từ 1985, có cả thứ Bảy, Chủ nhật), index là ngày.

    Cần thư viện ``xlrd`` để đọc file ``.xls``. Tên cột được viết hoa để tra cứu
    không phân biệt hoa thường. Lưu ý: tác giả **sửa lại số liệu cũ** mỗi lần cập
    nhật (mức sửa đã đo, ghi ở ``feature_shortlist.md`` mục 2).
    """
    frame = pd.read_excel(io.BytesIO(get(GPR_URL)))
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    # Cột DAY là số nguyên dạng yyyymmdd.
    frame.index = pd.to_datetime(frame["DAY"].astype("Int64").astype(str), format="%Y%m%d")
    return frame


def fetch_gpr(workbook: pd.DataFrame, column: str, name: str) -> pd.Series:
    """Lấy một cột (``GPRD``, ``GPRD_THREAT`` hoặc ``GPRD_ACT``) từ file GPR đã tải.
    Tách khỏi ``fetch_gpr_workbook`` để ba cột chỉ tốn một lần tải."""
    return _clean(workbook[column.strip().upper()], name)


# --------------------------------------------------------------------- GLD (ETF)
def fetch_gld_tonnes(name: str) -> pd.Series:
    """Lượng vàng quỹ GLD nắm giữ (tấn) theo ngày, toàn bộ lịch sử từ 18/11/2004.

    Lấy sheet "US GLD Historical Archive" trong file Excel của SPDR (cần
    ``openpyxl``). Lượng vàng tăng/giảm khi nhà đầu tư tạo/hoàn chứng chỉ quỹ, nên
    thay đổi của nó là **dòng tiền đầu tư thật** vào vàng vật chất. Các dòng không
    phải số (ví dụ "HOLIDAY") và giá trị ≤ 0 bị bỏ.

    Lưu ý cho bước tính feature: khoảng 60 phiên đầu sau khi quỹ ra mắt, lượng vàng
    tăng từ 8 lên hơn 100 tấn do quỹ được "bơm vốn ban đầu", không phải dòng tiền.
    """
    sheet = pd.read_excel(io.BytesIO(get(GLD_URL)), sheet_name="US GLD Historical Archive")
    dates = pd.to_datetime(sheet["Date"], format="%d-%b-%Y", errors="coerce")
    tonnes = pd.to_numeric(sheet["Tonnes of Gold"], errors="coerce")
    series = pd.Series(tonnes.to_numpy(), index=dates)
    series = series[series.index.notna() & (series > 0)]
    return _clean(series, name)


# ------------------------------------------------------------------- CFTC (COT)
def fetch_cftc_net(name: str, start: str) -> pd.Series:
    """Vị thế ròng của nhóm đầu cơ trên vàng COMEX, tính theo tỉ lệ open interest.

    ``(non-commercial long − non-commercial short) / open interest``, nằm trong
    [−1, 1]. Dương lớn nghĩa là giới đầu cơ đang đặt cược mạnh vào vàng tăng (vị thế
    đông, dễ đảo chiều khi chốt lời). Đây là phép biến đổi duy nhất được làm ngay
    ở bước tải, vì ba con số gốc chỉ có ý nghĩa khi đi cùng nhau.

    Dữ liệu theo tuần: vị thế chốt **thứ Ba**, CFTC công bố **thứ Sáu 15:30 ET** (sau
    giờ chốt giá vàng); index là ngày thứ Ba đó, độ trễ 7 ngày đặt ở config. Tải
    file zip theo từng năm, từ năm của ``start`` đến năm nay.
    """
    frames = []
    for year in range(pd.Timestamp(start).year, date.today().year + 1):
        raw = get(CFTC_URL.format(year=year), user_agent=CFTC_USER_AGENT)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            table = pd.read_csv(archive.open(archive.namelist()[0]), low_memory=False)
        code = table["CFTC Contract Market Code"].astype(str).str.strip()
        frames.append(table[code == GOLD_COT_CODE])
    cot = pd.concat(frames)
    dates = pd.to_datetime(cot["As of Date in Form YYYY-MM-DD"])
    net = (cot["Noncommercial Positions-Long (All)"] - cot["Noncommercial Positions-Short (All)"]) \
        / cot["Open Interest (All)"]
    return _clean(pd.Series(net.to_numpy(dtype=float), index=dates), name)
