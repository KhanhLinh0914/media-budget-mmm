"""Builds notebooks/MMM_step_by_step.ipynb in a beginner-friendly style:
short markdown -> short code cell -> comment, like the teaching sample.
Run from the project root:  python src/build_learning_notebook.py
"""
import json
import os
import nbformat as nbf

COMMENTS = (
    json.load(open("src/learning_comments.json", encoding="utf-8"))
    if os.path.exists("src/learning_comments.json")
    else {}
)

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


def comment(key, fallback="(nhận xét sẽ thêm sau khi chạy)"):
    md(COMMENTS.get(key, fallback))


# ---------------------------------------------------------------------------
md(r'''
# MMM từ đầu bằng Regression: chạy trên dữ liệu thật (mô phỏng) của project

**Tình huống kinh doanh:** bạn là analyst của một thương hiệu. Sếp hỏi: *"Năm nay chi TV, out-of-home, print, Facebook, search hết bao nhiêu tiền, kênh nào thực sự đáng đầu tư? Quý sau nên chia lại ngân sách thế nào?"*

Khác với ví dụ giả lập có đáp án thật, ở đây dữ liệu là bộ `dt_simulated_weekly` của dự án mã nguồn mở **Robyn (Meta)**. Đó là dữ liệu mô phỏng nhưng **mình không biết đáp án thật của từng kênh**, nên giống ngoài đời hơn: không thể kiểm tra "tìm lại đúng chưa", chỉ kiểm tra được mô hình có đoán đúng các tuần chưa thấy hay không.

Notebook này tự tải dữ liệu, nên chạy được trên Google Colab mà không cần tải file lên.
''')

code(r'''
import os, itertools, warnings, requests, getpass
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as sm

warnings.filterwarnings("ignore")   # fold CV đầu chỉ có ~40 tuần nên statsmodels hay cảnh báo

try:
    import pyreadr
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyreadr"], check=True)
    import pyreadr

os.makedirs("data/raw", exist_ok=True)
''')

# ---------------------------------------------------------------------------
md(r'''
## Bước 1: Hai hàm biến đổi (phần khác với regression thường)

**Adstock = hiệu ứng dư âm.** Quảng cáo TV tuần này vẫn còn ảnh hưởng tuần sau vì người ta còn nhớ.
- `decay = 0.6` nghĩa là mỗi tuần, 60% hiệu ứng của tuần trước còn sót lại.
- Business language: *"TV có dư âm dài (quảng cáo thương hiệu), Search dư âm ngắn (người ta search xong là mua luôn)."*

**Saturation = bão hòa.** Chi tiền càng nhiều thì mỗi đồng thêm vào càng ít hiệu quả.
- Hàm `1 - exp(-x/k)` cho ra số từ 0 đến 1: ban đầu tăng nhanh, sau đó phẳng dần.
- `k` càng lớn thì càng lâu mới bão hòa.
''')

code(r'''
def adstock(x, decay):
    out = np.zeros(len(x))
    for i in range(len(x)):
        out[i] = x[i] + (decay * out[i-1] if i > 0 else 0)  # tuần này + decay * (hiệu ứng tuần trước)
    return out

def saturate(x, k):
    return 1 - np.exp(-x / k)   # k càng lớn thì càng lâu mới bão hòa
''')

md(r'''
Hai hàm phụ để đánh giá mô hình. **RMSE** = sai số gốc trung bình bình phương. **MAPE** = sai số % trung bình (dễ đọc hơn khi doanh thu lớn).
''')

code(r'''
def rmse(actual, pred):
    return np.sqrt(np.mean((np.asarray(actual) - np.asarray(pred)) ** 2))

def mape(actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    return np.mean(np.abs((actual - pred) / actual)) * 100
''')

# ---------------------------------------------------------------------------
md(r'''
## Bước 2: Lấy dữ liệu

Nguồn: kho Robyn trên GitHub (file R `.RData`). Tải một lần rồi lưu lại.
''')

code(r'''
url = "https://raw.githubusercontent.com/facebookexperimental/Robyn/main/R/data/dt_simulated_weekly.RData"
path = "data/raw/dt_simulated_weekly.RData"

if not os.path.exists(path):
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    open(path, "wb").write(r.content)

raw = pyreadr.read_r(path)["dt_simulated_weekly"].copy()
raw["DATE"] = pd.to_datetime(raw["DATE"])
print(raw.shape)
raw.head()
''')

md(r'''
### Kiểm tra dữ liệu

Thiếu giá trị? Trùng ngày? Khoảng cách tuần có đúng 7 ngày? Có số âm?
''')

code(r'''
print("missing values:", int(raw.isna().sum().sum()))
print("duplicate dates:", int(raw.DATE.duplicated().sum()))
print("week gaps (days):", raw.DATE.diff().dropna().dt.days.value_counts().to_dict())
print("negative values:", int((raw.select_dtypes("number") < 0).sum().sum()))
''')

md(r'''
## Bước 3: EDA khám phá trước khi clean

Chưa sửa cột nào. Trước hết **nhìn** dữ liệu để quyết định phải làm gì.
''')

md(r'''
### 3a. Cột `events` là gì?

Cột chữ thường có ít giá trị lặp. Đếm xem có những giá trị nào.
''')

code(r'''
print(raw["events"].value_counts(dropna=False))
print()
print("số giá trị khác nhau:", raw["events"].nunique(dropna=False))
''')

md(r'''
**Quyết định từ EDA:** có 3 mức: `na` (hầu hết tuần), `event1` (1 tuần), `event2` (1 tuần).

Regression không ăn chữ trực tiếp, nên sau này sẽ đổi thành 2 cột 0/1:
- `event1 = 1` nếu tuần đó là event1
- `event2 = 1` nếu tuần đó là event2
''')

md(r'''
### 3b. Cột `newsletter` có vẻ lạ không?

Với biến số, ngoài `describe()` nên xem giá trị nào xuất hiện nhiều bất thường. Giá trị lặp exact nhiều lần thường là **số điền sẵn / impute**, không phải đo đạc thật.
''')

code(r'''
print(raw["newsletter"].describe().round(2))
print()
print("10 giá trị newsletter xuất hiện nhiều nhất:")
print(raw["newsletter"].value_counts().head(10))
''')

md(r'''
**Quyết định từ EDA:** có 1 giá trị lặp đúng 32 lần. Không xóa hàng, nhưng sẽ gắn cờ `newsletter_filled = 1` cho những tuần đó, để mô hình biết đó có thể là số điền sẵn.
''')

md(r'''
### 3c. Doanh thu theo thời gian: có mùa vụ / xu hướng không?

Vẽ trước đã. Nếu đường lên xuống theo năm rõ ràng thì sau này cần biến mùa vụ. Nếu đường đi ngang thì trend yếu.
''')

code(r'''
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax[0].plot(raw["DATE"], raw["revenue"])
ax[0].set_ylabel("Doanh thu")
ax[0].set_title("Doanh thu theo tuần (chưa clean)")

SP = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"]
NAMES = {"tv_S": "TV", "ooh_S": "Out-of-home", "print_S": "Print",
         "facebook_S": "Facebook", "search_S": "Search"}
for c in SP:
    ax[1].plot(raw["DATE"], raw[c], label=NAMES[c], lw=0.8)
ax[1].set_ylabel("Chi tiêu")
ax[1].legend(ncol=5, fontsize=8)
plt.tight_layout()
plt.show()
''')

code(r'''
# Xu hướng thô: so 52 tuần đầu vs 52 tuần cuối
first = raw["revenue"].iloc[:52].mean()
last52 = raw["revenue"].iloc[-52:].mean()
print(f"TB 52 tuần đầu: {first:,.0f}")
print(f"TB 52 tuần cuối: {last52:,.0f}")
print(f"thay đổi: {(last52/first - 1)*100:.1f}%")

# Mùa vụ thô: trung bình doanh thu theo tháng lịch / trung bình chung
month_index = (
    raw.groupby(raw["DATE"].dt.month)["revenue"].mean() / raw["revenue"].mean()
).round(2)
print("\nchỉ số mùa vụ theo tháng (1.00 = trung bình):")
print(month_index.to_dict())

month_index.plot.bar(title="Chỉ số mùa vụ theo tháng", figsize=(7, 3))
plt.axhline(1, color="gray", lw=0.8)
plt.show()
''')

md(r'''
**Quyết định từ EDA:**
- Xu hướng gần như phẳng (~0.8%) → vẫn thêm `trend` cho đủ, nhưng đừng kỳ vọng nó mạnh.
- Mùa vụ rất rõ (tháng 11 cao, tháng 6 thấp) → cần biến mùa vụ trong regression.

Vì chỉ có 208 tuần, nếu dùng 12 dummy tháng (`C(month)`) sẽ tốn nhiều bậc tự do và dễ lỗi khi một tháng không có trong fold CV. Cách gọn hơn: `sin`/`cos` theo chu kỳ ~52 tuần (Fourier). Đó là lý do sau này có `sin1..sin3`, `cos1..cos3`.
''')

md(r'''
### 3d. Chi tiêu và tương quan (nhìn nhanh)

Hỏi: tiền tập trung ở đâu? biến nào đi cùng doanh thu?
''')

code(r'''
print("tỷ trọng tổng chi tiêu:")
print((raw[SP].sum() / raw[SP].sum().sum()).rename(NAMES).round(3))
print("\nsố tuần có chi tiêu > 0 (trên 208):")
print((raw[SP] > 0).sum().rename(NAMES))

cols = SP + ["facebook_I", "search_clicks_P", "competitor_sales_B", "newsletter", "revenue"]
corr = raw[cols].corr()["revenue"].drop("revenue").sort_values().round(2)
print("\ntương quan với doanh thu:")
print(corr)
''')

comment("after_eda")

md(r'''
## Bước 4: Làm sạch theo đúng điều EDA vừa thấy

Bây giờ mới sửa dữ liệu. Mỗi dòng dưới đây map 1 quyết định ở Bước 3.
''')

code(r'''
df = raw.copy()

# Từ 3a: events chữ -> 2 dummy 0/1
df["event1"] = (df["events"] == "event1").astype(int)
df["event2"] = (df["events"] == "event2").astype(int)
df = df.drop(columns="events")

# Từ 3b: đánh dấu giá trị newsletter bị lặp bất thường
fill_value = df["newsletter"].value_counts().index[0]
df["newsletter_filled"] = (df["newsletter"] == fill_value).astype(int)
print("newsletter fill value:", fill_value)
print("số tuần bị đánh dấu:", int(df["newsletter_filled"].sum()))

# Từ 3c: trend + mùa vụ Fourier
df = df.rename(columns={"DATE": "date"}).sort_values("date").reset_index(drop=True)
n = len(df)
df["trend"] = np.arange(1, n + 1)
for k in (1, 2, 3):
    df[f"sin{k}"] = np.sin(2 * np.pi * k * (df["trend"] - 1) / 52.18)
    df[f"cos{k}"] = np.cos(2 * np.pi * k * (df["trend"] - 1) / 52.18)

print(df[["date", "revenue", "event1", "event2", "newsletter_filled", "trend", "sin1", "cos1"]].head())
''')

# ---------------------------------------------------------------------------
md(r'''
## Bước 5: Chia train / test theo thời gian

Giống Week 8: **không chia ngẫu nhiên**. Train = 166 tuần đầu (~80%), test = 42 tuần cuối.

Business language: *"Mô hình học từ quá khứ, rồi ta kiểm tra nó có đoán đúng 42 tuần gần nhất mà nó chưa từng thấy không."*

Lưu ý: `event2` (22/4/2019) chỉ xảy ra trong tập test, nên mô hình không học được nó từ train. Mình bỏ `event2` khỏi công thức.
''')

code(r'''
nTrain = 166
train = df[:nTrain].copy()
valid = df[nTrain:].copy()
print("train:", train.date.min().date(), "->", train.date.max().date())
print("test :", valid.date.min().date(), "->", valid.date.max().date())
''')

md(r'''
Công thức regression sẽ dùng lại nhiều lần. Viết sẵn các mảnh:

- `BASE` = xu hướng + mùa vụ + sự kiện + newsletter
- `COMP` = thêm doanh số đối thủ
- `RAW` = thêm chi tiêu thô (chưa adstock/saturation)
- `TR` = thêm chi tiêu đã biến đổi (`*_t`)
''')

code(r'''
BASE = "revenue ~ trend + sin1 + cos1 + sin2 + cos2 + sin3 + cos3 + event1 + newsletter + newsletter_filled"
COMP = " + competitor_sales_B"
RAW  = " + " + " + ".join(SP)
TR   = " + " + " + ".join(c + "_t" for c in SP)
print("BASE:", BASE)
print("COMP:", COMP)
print("RAW :", RAW)
print("TR  :", TR)
''')

# ---------------------------------------------------------------------------
md(r'''
## Bước 6: Hai mốc so sánh, chưa có chi tiêu media

Trước khi tin vào bất kỳ mô hình media nào, phải hỏi: **chỉ với xu hướng + mùa vụ (+ doanh số đối thủ) thì đoán được tới đâu?** Nếu thêm media mà không tốt hơn mốc này thì media chưa chứng minh được giá trị.
''')

code(r'''
# Mốc 1: chỉ xu hướng + mùa vụ + sự kiện
m1 = sm.ols(BASE, data=train).fit()
print("Mốc 1: xu hướng + mùa vụ + sự kiện")
print("  R2 train     :", round(m1.rsquared, 3))
print("  RMSE test    :", round(rmse(valid.revenue, m1.predict(valid))))
print("  MAPE test (%):", round(mape(valid.revenue, m1.predict(valid)), 2))
''')

code(r'''
# Mốc 2: thêm doanh số đối thủ
m2 = sm.ols(BASE + COMP, data=train).fit()
print("Mốc 2: mốc 1 + doanh số đối thủ")
print("  R2 train     :", round(m2.rsquared, 3))
print("  RMSE test    :", round(rmse(valid.revenue, m2.predict(valid))))
print("  MAPE test (%):", round(mape(valid.revenue, m2.predict(valid)), 2))
''')

# ---------------------------------------------------------------------------
md(r'''
## Bước 7: Mô hình "ngây thơ" = regression thường với chi tiêu thô

Cứ đưa chi tiêu thô vào formula. Chưa có adstock, chưa có saturation.

Cách đọc hệ số: `tv_S = 4` nghĩa là *"thêm 1 đơn vị chi TV → doanh thu tăng 4 đơn vị"* (ROAS, nếu mô hình đúng).
''')

code(r'''
m_naive = sm.ols(BASE + RAW, data=train).fit()
print("Ngây thơ: chi tiêu thô")
print("  R2 train     :", round(m_naive.rsquared, 3))
print("  RMSE test    :", round(rmse(valid.revenue, m_naive.predict(valid))))
print("  MAPE test (%):", round(mape(valid.revenue, m_naive.predict(valid)), 2))
''')

code(r'''
m_naive_comp = sm.ols(BASE + COMP + RAW, data=train).fit()
print("Ngây thơ + doanh số đối thủ")
print("  R2 train     :", round(m_naive_comp.rsquared, 3))
print("  RMSE test    :", round(rmse(valid.revenue, m_naive_comp.predict(valid))))
print("  MAPE test (%):", round(mape(valid.revenue, m_naive_comp.predict(valid)), 2))
print()
print("Hệ số chi tiêu:")
print(m_naive_comp.params[SP].round(2))
''')

# ---------------------------------------------------------------------------
md(r'''
## Bước 8: MMM thật = thêm adstock + saturation vào trước regression

Quy trình: **Chi tiêu thô → Adstock → Saturation → Regression.**

Lưu ý: phải tính adstock trên **toàn bộ chuỗi** rồi mới cắt train/test, vì tuần đầu của test vẫn mang dư âm từ cuối train. Cắt trước rồi mới tính sẽ làm mất dư âm đó.
''')

code(r'''
def add_transforms(d, params):
    """Chi tiêu thô -> adstock -> saturation. Trả về bản copy có thêm cột *_t."""
    d = d.copy()
    for ch in SP:
        decay, c = params[ch]
        a = adstock(df[ch].values, decay)                 # tính trên toàn bộ df
        k = c * a[:nTrain][a[:nTrain] > 0].mean()         # k chỉ dùng thông tin của train
        d[ch + "_t"] = saturate(a, k)[d.index]
    return d
''')

md(r'''
### Ngoài đời ta không biết decay và k. Làm sao tìm?

Cách đơn giản: **thử nhiều giá trị, chọn bộ cho lỗi cross-validation trên tập train thấp nhất.** Đây chính là *hyperparameter tuning*.

Khác file mẫu: mình **không** chọn bằng tập test. Nếu chọn bằng test thì test không còn "chưa từng thấy".

`k` được đặt bằng `c × trung bình adstock của các tuần có chi` (tính trên train), với `c` thử trong 0.5, 1, 2, 4.
''')

code(r'''
def cv_mape(formula, params, n_folds=3):
    """Chia train thành 3 cửa sổ mở rộng. Trả về MAPE trung bình."""
    full_t = add_transforms(df, params)
    fold = nTrain // (n_folds + 1)
    errs = []
    for i in range(1, n_folds + 1):
        a = full_t.iloc[: fold * i]                 # học trên phần đầu
        b = full_t.iloc[fold * i: fold * (i + 1)]   # kiểm trên đoạn kế tiếp
        m = sm.ols(formula, data=a).fit()
        errs.append(mape(b.revenue, m.predict(b)))
    return np.mean(errs)
''')

code(r'''
def tune(formula):
    """Thử decay và c từng kênh. Giữ bộ nào làm CV MAPE nhỏ nhất."""
    params = {ch: (0.0, 1.0) for ch in SP}
    best = cv_mape(formula, params)
    for _ in range(2):                              # quét 2 vòng cho ổn định hơn
        for ch in SP:
            for dec, c in itertools.product([0, .2, .4, .6, .8], [.5, 1, 2, 4]):
                trial = dict(params)
                trial[ch] = (dec, c)
                s = cv_mape(formula, trial)
                if s < best:
                    best, params = s, trial
    return params, best
''')

code(r'''
params_c, cv_c = tune(BASE + COMP + TR)
print("CV MAPE trên train:", round(cv_c, 2))
pd.DataFrame(params_c, index=["decay", "c (k = c × TB adstock)"]).rename(columns=NAMES)
''')

md("Áp decay và saturation đã tìm được, rồi fit MMM trên train và đánh giá trên test.")

code(r'''
train_t = add_transforms(train, params_c)
valid_t = add_transforms(valid, params_c)

m_mmm = sm.ols(BASE + COMP + TR, data=train_t).fit()
print("MMM (adstock + saturation) + doanh số đối thủ")
print("  R2 train     :", round(m_mmm.rsquared, 3))
print("  RMSE test    :", round(rmse(valid_t.revenue, m_mmm.predict(valid_t))))
print("  MAPE test (%):", round(mape(valid_t.revenue, m_mmm.predict(valid_t)), 2))
''')

md("Gom các MAPE test lại một bảng để so sánh.")

code(r'''
bang = pd.DataFrame([
    {"Mô hình": "Mốc 1: xu hướng + mùa vụ + sự kiện",
     "MAPE test (%)": round(mape(valid.revenue, m1.predict(valid)), 2)},
    {"Mô hình": "Mốc 2: mốc 1 + doanh số đối thủ",
     "MAPE test (%)": round(mape(valid.revenue, m2.predict(valid)), 2)},
    {"Mô hình": "Ngây thơ: chi tiêu thô",
     "MAPE test (%)": round(mape(valid.revenue, m_naive.predict(valid)), 2)},
    {"Mô hình": "Ngây thơ + doanh số đối thủ",
     "MAPE test (%)": round(mape(valid.revenue, m_naive_comp.predict(valid)), 2)},
    {"Mô hình": "MMM (adstock + saturation) + đối thủ",
     "MAPE test (%)": round(mape(valid_t.revenue, m_mmm.predict(valid_t)), 2)},
])
bang
''')

comment("after_compare")

# ---------------------------------------------------------------------------
md(r'''
## Bước 9: Thêm biến vĩ mô lấy qua API (FRED)

Một việc thường gặp khi làm MMM: lấy thêm dữ liệu kinh tế từ nguồn ngoài. Ở đây dùng **FRED API** lấy hai chuỗi **hàng tháng**:
- `UMCSENT`: chỉ số niềm tin người tiêu dùng (Mỹ)
- `UNRATE`: tỷ lệ thất nghiệp (Mỹ)

Hai điều phải làm đúng:
1. **Ghép theo thời gian, không nhìn trước tương lai.** Mỗi tuần dùng giá trị của **tháng trước** (vì số tháng hiện tại chưa được công bố).
2. **Chỉ giữ nếu có ích.** Quy tắc đặt trước: biến chỉ được thêm nếu làm **CV MAPE trên train** giảm.

**Khóa API:** đăng ký miễn phí ở fred.stlouisfed.org. Trên Colab, thêm Secret tên `FRED_API_KEY`, hoặc dán khi được hỏi. Không ghi khóa vào notebook.
''')

md("### 9a. Lấy khóa API (không in khóa ra màn hình)")

code(r'''
def get_fred_key():
    try:
        from google.colab import userdata
        return userdata.get("FRED_API_KEY")
    except Exception:
        pass
    return os.getenv("FRED_API_KEY") or getpass.getpass("FRED API key (không lưu): ")
''')

md("### 9b. Gọi API, lưu cache, rồi ghép vào từng tuần")

code(r'''
MACRO = {"UMCSENT": "niềm tin người tiêu dùng (Mỹ)",
         "UNRATE": "tỷ lệ thất nghiệp (Mỹ)"}
cache = "data/raw/fred_macro.csv"

if not os.path.exists(cache):
    key = get_fred_key()
    frames = []
    for s in MACRO:
        r = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params=dict(series_id=s, api_key=key, file_type="json",
                        observation_start="2015-01-01", observation_end="2019-12-31"),
            timeout=30,
        )
        r.raise_for_status()
        obs = pd.DataFrame(r.json()["observations"])
        obs["value"] = pd.to_numeric(obs["value"], errors="coerce")
        frames.append(obs.set_index("date")["value"].rename(s))
    pd.concat(frames, axis=1).rename_axis("date").to_csv(cache)

macro = pd.read_csv(cache, parse_dates=["date"]).set_index("date")
prev_month = (df["date"].dt.to_period("M") - 1).dt.to_timestamp()   # tháng TRƯỚC
macro_weekly = macro.reindex(prev_month.values).reset_index(drop=True)

for c in macro_weekly.columns:
    df[c] = macro_weekly[c].values

print("số tuần thiếu dữ liệu vĩ mô sau khi ghép:", int(macro_weekly.isna().sum().sum()))
df[["date", "UMCSENT", "UNRATE"]].head()
''')

md("### 9c. Thử từng biến: có làm CV MAPE trên train tốt hơn không?")

code(r'''
# tạo lại train/test vì df vừa có thêm 2 cột vĩ mô
train_m = df[:nTrain].copy()
valid_m = df[nTrain:].copy()
train_mt = add_transforms(train_m, params_c)
valid_mt = add_transforms(valid_m, params_c)

ref_formula = BASE + COMP + TR
ref_cv = cv_mape(ref_formula, params_c)
ref_test = mape(valid_mt.revenue, sm.ols(ref_formula, data=train_mt).fit().predict(valid_mt))

out = [{"Mô hình": "MMM + đối thủ (mốc tham chiếu)",
        "CV MAPE (train)": round(ref_cv, 2),
        "MAPE test": round(ref_test, 2)}]

chosen, best_cv = None, ref_cv
for s, label in MACRO.items():
    f = ref_formula + " + " + s
    cv = cv_mape(f, params_c)
    te = mape(valid_mt.revenue, sm.ols(f, data=train_mt).fit().predict(valid_mt))
    out.append({"Mô hình": f"+ {s} ({label})",
                "CV MAPE (train)": round(cv, 2),
                "MAPE test": round(te, 2)})
    if cv < best_cv:
        best_cv, chosen = cv, s

print("Biến được chọn theo CV:", chosen if chosen else "không có, không thêm biến vĩ mô nào")
pd.DataFrame(out)
''')

comment("after_macro")

# ---------------------------------------------------------------------------
md(r'''
## Bước 10: Chuyển kết quả thành câu trả lời cho sếp

Mục đích của MMM không chỉ là dự đoán mà là **chia doanh thu cho từng nguồn** (contribution), tính **ROAS** và **response curve**.

Hãy đọc kết quả ở bước này với cảnh giác: mô hình media chưa chứng minh được là dự đoán tốt hơn mốc không có media.

### 10a. Contribution (decomposition)

Mỗi thành phần đóng góp bao nhiêu % doanh thu? Tính bằng `hệ số × giá trị biến` của từng tuần, rồi cộng lại.
''')

code(r'''
full = add_transforms(df, params_c)
m_full = sm.ols(BASE + COMP + TR, data=full).fit()
p = m_full.params

contrib = pd.DataFrame({NAMES[ch]: p[ch + "_t"] * full[ch + "_t"] for ch in SP})
# Gộp phần không phải media lại (nền + mùa vụ + đối thủ + sự kiện).
# Không tách riêng competitor_sales_B vì hệ số chặn sẽ bù lại và cho % vô nghĩa.
contrib["Không phải media (nền + mùa vụ + đối thủ + sự kiện)"] = (
    full.revenue - m_full.resid - contrib.sum(axis=1)
)

share = (contrib.sum() / contrib.sum().sum() * 100).round(1)
share.sort_values().plot.barh(title="Mỗi thành phần đóng góp bao nhiêu % doanh thu")
plt.xlabel("%")
plt.show()
share
''')

comment("after_contrib")

md(r'''
### 10b. ROAS (Return on Ad Spend)

Đóng góp của kênh ÷ tổng tiền chi cho kênh. *"Mỗi 1 đơn vị chi cho kênh này mang lại bao nhiêu đơn vị doanh thu?"*

(Dữ liệu mô phỏng không ghi đơn vị tiền tệ rõ ràng.)
''')

code(r'''
spend = df[SP].sum()
spend.index = [NAMES[c] for c in SP]
ch_contrib = contrib[[NAMES[c] for c in SP]].sum()

pd.DataFrame({
    "Tổng chi": spend.round(0),
    "Doanh thu mang lại": ch_contrib.round(0),
    "ROAS": (ch_contrib / spend).round(2),
})
''')

comment("after_roas")

md(r'''
### 10c. Response curve

Đường cong cho thấy chi thêm tiền vào mỗi kênh thì doanh thu tăng thế nào (trạng thái ổn định: chi đều `$x` mỗi tuần thì adstock tích lũy về `x / (1 - decay)`).

Chỉ vẽ tới mức chi tuần lớn nhất đã từng thấy. Ngoài khoảng đó mô hình không có dữ liệu.
''')

code(r'''
def k_of(ch):
    decay, c = params_c[ch]
    a = adstock(df[ch].values, decay)
    return c * a[:nTrain][a[:nTrain] > 0].mean()

def response(ch, x):
    decay, _ = params_c[ch]
    return p[ch + "_t"] * saturate(x / (1 - decay), k_of(ch))

fig, ax = plt.subplots(1, 5, figsize=(16, 3.2))
for a_, ch in zip(ax, SP):
    xs = np.linspace(0, df[ch].max(), 100)
    a_.plot(xs, response(ch, xs))
    a_.axvline(df[ch].mean(), color="gray", ls=":", lw=0.8)
    a_.set_title(NAMES[ch])
    a_.set_xlabel("Chi mỗi tuần")
ax[0].set_ylabel("Doanh thu tăng thêm / tuần")
plt.tight_layout()
plt.show()
''')

md(r'''
### 10d. ROAS biên

Nếu tăng chi thêm một chút từ mức trung bình hiện tại, mỗi đơn vị thêm mang về bao nhiêu? Đây là độ dốc của response curve tại điểm đang đứng.
''')

code(r'''
def marginal_roas(ch, avg_spend, step=100):
    return (response(ch, avg_spend + step) - response(ch, avg_spend)) / step

pd.Series({NAMES[ch]: marginal_roas(ch, df[ch].mean()) for ch in SP}).round(2)
''')

comment("after_marginal")

# ---------------------------------------------------------------------------
md(r'''
## Bước 11: What-if ngân sách, có khoảng bất định

**What-if** = *"nếu chia ngân sách khác đi thì sao?"*

Cách làm:
1. Lấy **52 tuần cuối**, giữ nguyên **tổng ngân sách** và **lịch chi theo tuần**. Chỉ đổi tỷ lệ giữa các kênh.
2. Tính lại adstock + saturation, rồi ước tính doanh thu 52 tuần.
3. Fit lại mô hình **500 lần** trên các khối 8 tuần lấy mẫu có hoàn lại (block bootstrap) để có khoảng 5%–95%.
''')

md("### 11a. Chuẩn bị: công thức cuối, 52 tuần, tổng ngân sách")

code(r'''
from patsy import dmatrices, build_design_matrices

N_BOOT, BLOCK, HORIZON = 500, 8, 52
rng = np.random.default_rng(42)

# chosen = biến vĩ mô được chọn ở Bước 9 (ở đây không có)
final_formula = ref_formula + ((" + " + chosen) if chosen else "")

full = add_transforms(df, params_c)
y_vec, X_full = dmatrices(final_formula, full, return_type="dataframe")
yv = y_vec.values.ravel()

last = np.arange(n - HORIZON, n)          # 52 tuần cuối
by_ch = df.loc[last, SP].sum()            # tổng chi từng kênh
budget = by_ch.sum()
cur = (by_ch / budget).to_dict()          # tỷ lệ chia hiện tại

print("tổng ngân sách 52 tuần:", round(float(budget)))
print("tỷ lệ hiện tại:", {NAMES[k]: round(v, 3) for k, v in cur.items()})
''')

md("### 11b. Đặt các kịch bản chia lại ngân sách")

code(r'''
def moved(frm, to, frac):
    """Chuyển frac phần ngân sách của kênh frm sang các kênh trong to."""
    sh = dict(cur)
    amount = sh[frm] * frac
    sh[frm] -= amount
    for t_ in to:
        sh[t_] += amount / len(to)
    return sh

scenarios = {
    "Chia hiện tại": cur,
    "Chuyển 50% out-of-home sang TV": moved("ooh_S", ["tv_S"], 0.5),
    "Chuyển 50% out-of-home sang Search": moved("ooh_S", ["search_S"], 0.5),
    "Chuyển 50% out-of-home sang TV và Search": moved("ooh_S", ["tv_S", "search_S"], 0.5),
    "Chuyển 100% out-of-home sang TV và Search": moved("ooh_S", ["tv_S", "search_S"], 1.0),
}
for name, sh in scenarios.items():
    print(name, "->", {NAMES[k]: round(v, 3) for k, v in sh.items()})
''')

md("### 11c. Với mỗi kịch bản: đổi chi tiêu, tính lại adstock + saturation")

code(r'''
def scenario_frame(shares):
    d = df.copy()
    for ch in SP:
        # đổi tổng chi, giữ nguyên lịch theo tuần
        d.loc[last, ch] = df.loc[last, ch] * (shares[ch] * budget / by_ch[ch])
        decay, _ = params_c[ch]
        d[ch + "_t"] = saturate(adstock(d[ch].values, decay), k_of(ch))
    return d

# ma trận đặc trưng của 52 tuần cuối, cho từng kịch bản
X_scen = {}
for name, shares in scenarios.items():
    d = scenario_frame(shares)
    X_scen[name] = build_design_matrices(
        [X_full.design_info], d, return_type="dataframe"
    )[0].values[last]
''')

md("### 11d. Kiểm tra ngoại suy: có kênh nào bị đẩy quá mức từng thấy không?")

code(r'''
print("chi tuần lớn nhất của kịch bản / chi tuần lớn nhất từng thấy")
for name, shares in scenarios.items():
    d = scenario_frame(shares).loc[last]
    ratios = {NAMES[ch]: round(float(d[ch].max() / df[ch].max()), 2) for ch in SP}
    print(f"  {name}:", ratios)
''')

md("### 11e. Ước tính điểm + khoảng bất định (block bootstrap)")

code(r'''
def predict_all(beta):
    return {name: (X @ beta).sum() for name, X in X_scen.items()}

# ước tính điểm: fit trên toàn bộ dữ liệu
beta_all = np.linalg.lstsq(X_full.values, yv, rcond=None)[0]
point = predict_all(beta_all)

def block_sample():
    """Lấy mẫu có hoàn lại theo khối 8 tuần, để giữ tính liên tục theo thời gian."""
    idx = []
    while len(idx) < n:
        start = rng.integers(0, n - BLOCK + 1)
        idx.extend(range(start, start + BLOCK))
    return np.array(idx[:n])

# 500 lần: mỗi lần fit lại trên mẫu bootstrap, tính chênh lệch so với "Chia hiện tại"
diffs = {name: [] for name in scenarios}
for _ in range(N_BOOT):
    idx = block_sample()
    beta = np.linalg.lstsq(X_full.values[idx], yv[idx], rcond=None)[0]
    pred = predict_all(beta)
    for name in scenarios:
        diffs[name].append(pred[name] - pred["Chia hiện tại"])

base_rev = point["Chia hiện tại"]
whatif = pd.DataFrame([{
    "Kịch bản": name,
    "Doanh thu 52 tuần ước tính": round(point[name]),
    "Thay đổi": round(point[name] - base_rev),
    "Thay đổi %": round((point[name] - base_rev) / base_rev * 100, 2),
    "5%": round(np.percentile(diffs[name], 5)),
    "95%": round(np.percentile(diffs[name], 95)),
    "Tỷ lệ lần bootstrap > 0": round(float((np.array(diffs[name]) > 0).mean()), 2),
} for name in scenarios])
whatif
''')

md("### 11f. Vẽ thay đổi so với cách chia hiện tại")

code(r'''
plot = whatif.iloc[1:]   # bỏ hàng "Chia hiện tại"
fig, ax = plt.subplots(figsize=(9, 3.8))
yy = np.arange(len(plot))
ax.barh(yy, plot["Thay đổi"], color="tab:blue")
ax.errorbar(
    plot["Thay đổi"], yy,
    xerr=[plot["Thay đổi"] - plot["5%"], plot["95%"] - plot["Thay đổi"]],
    fmt="none", ecolor="black", capsize=4,
)
ax.axvline(0, color="gray")
ax.set_yticks(yy)
ax.set_yticklabels(plot["Kịch bản"], fontsize=8)
ax.set_xlabel("Thay đổi doanh thu 52 tuần so với cách chia hiện tại (thanh: khoảng 5% đến 95%)")
plt.tight_layout()
plt.show()
''')

comment("after_whatif")

# ---------------------------------------------------------------------------
md(r'''
## Tóm tắt: map ngược về kiến thức regression

| Thứ bạn đã làm | Là khái niệm gì |
|---|---|
| `trend`, `sin/cos` | Xu hướng + mùa vụ (Fourier thay cho dummy tháng) |
| Chia 166/42 tuần | Train/test theo thời gian, không xáo trộn |
| MAPE, RMSE trên test | Đánh giá mô hình, so với mốc |
| Mốc không có media | **Kiểm tra xem media có thêm được gì không** |
| `adstock`, `saturate` | Biến đổi X trước khi đưa vào regression (giống `log`, `t²`) |
| Thử `decay`, `c` bằng CV trên train | Hyperparameter tuning không rò rỉ tập test |
| `hệ số × biến` | Contribution / decomposition |
| Gọi FRED API, ghép tháng trước, giữ nếu CV tốt hơn | Dữ liệu ngoài, tránh nhìn trước tương lai |
| Fit lại 500 lần trên khối tuần | Block bootstrap: khoảng bất định cho what-if |

## Giới hạn
1. **Dữ liệu mô phỏng**, không có đáp án thật để đối chiếu.
2. Hệ số OLS là **tương quan**, không đảm bảo **nhân quả**.
3. Chỉ 208 tuần, nên `decay` và `c` tìm được không chính xác.
4. ROAS / response curve / ROAS biên chỉ để học cách tính, vì mô hình media chưa thắng mốc không có media.
5. What-if: khoảng bootstrap chỉ phản ánh sai số lấy mẫu (giữ nguyên `decay`, `k` và dạng mô hình). Các kịch bản sang TV/Search còn ngoại suy.
''')

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, "notebooks/MMM_step_by_step.ipynb")
print("built notebooks/MMM_step_by_step.ipynb,", len(cells), "cells")
