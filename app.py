from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
BASELINE_PATH = BASE_DIR / "baseline.json"
BACKUP_DIR = BASE_DIR / "scores_backup"
BACKUP_DIR.mkdir(parents=True, exist_ok=True)
import io, json, zipfile
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(r"C:\stability_project")
BASELINE_PATH = BASE_DIR / "baseline.json"
BACKUP_DIR = BASE_DIR / "scores_backup"

st.set_page_config(page_title="穩定度分析雛形", layout="centered")
st.title("穩定度分析雛形")

anchor = 75.0
if BASELINE_PATH.exists():
    data = json.loads(BASELINE_PATH.read_text(encoding="utf-8-sig"))
    anchor = float(data.get("anchor_score", 75.0))
    st.success(f"已載入基準：{BASELINE_PATH}（錨點 {anchor}）")
else:
    st.warning(f"找不到基準檔：{BASELINE_PATH}")

smooth_win = st.slider("訊號平滑視窗（筆數，防高頻雜訊）", min_value=1, max_value=25, value=7, step=2)

def read_csv_from_zip(zf, target):
    for name in zf.namelist():
        if name.lower().endswith("/" + target.lower()) or name.lower() == target.lower():
            return pd.read_csv(io.BytesIO(zf.read(name)))
    return None

def to_seconds(series, col_name):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 2:
        return np.array([]), "unknown"
    vals = s.to_numpy(dtype=np.float64)
    span = vals[-1] - vals[0]
    name = col_name.lower()
    if "seconds" in name:
        return vals, "s"
    if span > 1e11:
        return vals / 1e9, "ns"
    if span > 1e8:
        return vals / 1e6, "us"
    if span > 1e5:
        return vals / 1e3, "ms"
    return vals, "s"

uploaded = st.file_uploader("上傳測試資料 (.zip)", type=["zip"])
if uploaded:
    with zipfile.ZipFile(io.BytesIO(uploaded.read())) as zf:
        csv_list = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        st.caption(f"偵測到 {len(csv_list)} 份 CSV")

        acc = read_csv_from_zip(zf, "Accelerometer.csv")
        gyro = read_csv_from_zip(zf, "Gyroscope.csv")

        if acc is None or acc.empty:
            st.error("缺少 Accelerometer.csv，無法評分。")
        else:
            cols = {c.lower(): c for c in acc.columns}
            t_col = cols.get("seconds_elapsed") or cols.get("time") or acc.columns[0]
            x_col = cols.get("x") or acc.columns[1]
            y_col = cols.get("y") or acc.columns[2]
            z_col = cols.get("z") or acc.columns[3]

            t, unit = to_seconds(acc[t_col], t_col)
            n = min(len(t), len(acc))
            t = t[:n]
            ax = pd.to_numeric(acc[x_col], errors="coerce").to_numpy()[:n]
            ay = pd.to_numeric(acc[y_col], errors="coerce").to_numpy()[:n]
            az = pd.to_numeric(acc[z_col], errors="coerce").to_numpy()[:n]

            mask = np.isfinite(t) & np.isfinite(ax) & np.isfinite(ay) & np.isfinite(az)
            t, ax, ay, az = t[mask], ax[mask], ay[mask], az[mask]

            if smooth_win > 1 and len(ax) >= smooth_win:
                kernel = np.ones(smooth_win, dtype=np.float64) / smooth_win
                ax_s = np.convolve(ax, kernel, mode="same")
                ay_s = np.convolve(ay, kernel, mode="same")
                az_s = np.convolve(az, kernel, mode="same")
            else:
                ax_s, ay_s, az_s = ax, ay, az

            dt = np.diff(t)
            valid = (dt > 1e-3) & (dt < 5.0)
            dt_v = dt[valid]

            if len(dt_v) == 0:
                p95_jerk = 0.0
                st.warning(f"時間欄 {t_col} 換算後無有效間隔（偵測單位：{unit}）。")
            else:
                jerk_mag = np.sqrt(
                    (np.diff(ax_s)[valid] / dt_v) ** 2
                    + (np.diff(ay_s)[valid] / dt_v) ** 2
                    + (np.diff(az_s)[valid] / dt_v) ** 2
                )
                p95_jerk = float(np.percentile(jerk_mag, 95))

            lat_rms = float(np.sqrt(np.mean(ax_s ** 2)))

            gyro_std = None
            if gyro is not None and not gyro.empty:
                gcols = {c.lower(): c for c in gyro.columns}
                gz_col = gcols.get("z") or gyro.columns[-1]
                gz = pd.to_numeric(gyro[gz_col], errors="coerce").dropna().to_numpy()
                if len(gz) > 0:
                    gyro_std = float(np.std(gz))

            # 以 75 分錨點為中心做溫和相對調整（避免單一高頻突波把分數打穿）
            raw_stress = 0.35 * np.log1p(p95_jerk / 25.0) + 0.40 * np.log1p(lat_rms / 5.0)
            if gyro_std is not None:
                raw_stress += 0.25 * np.log1p(gyro_std / 0.5)
            score = float(np.clip(anchor + (1.0 - raw_stress) * 18.0, 0.0, 100.0))

            c1, c2, c3 = st.columns(3)
            c1.metric("相對穩定度分數", f"{score:.1f}")
            c2.metric("P95 Jerk", f"{p95_jerk:.2f}")
            c3.metric("橫向 RMS", f"{lat_rms:.2f}")
            if gyro_std is not None:
                st.write(f"陀螺儀 Z 軸標準差：{gyro_std:.3f}（時間欄：{t_col} / {unit}，平滑：{smooth_win}）")

            BACKUP_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = BACKUP_DIR / f"run_{stamp}.json"
            out_path.write_text(
                json.dumps(
                    {
                        "source_zip": uploaded.name,
                        "anchor_score": anchor,
                        "relative_score": round(score, 2),
                        "p95_jerk": round(p95_jerk, 4),
                        "lat_acc_rms": round(lat_rms, 4),
                        "gyro_z_std": None if gyro_std is None else round(gyro_std, 4),
                        "smooth_window": smooth_win,
                        "time_col": t_col,
                        "time_unit": unit,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            st.caption(f"已留存本次紀錄：{out_path}")

