import numpy as np
import re 
from pathlib import Path
from scipy.io import loadmat
import h5py

# 数据路径 
mapping = {
    "Normal":    ("../CWRU/Normal Baseline Data",              12000),
    "12k_drive": ("../CWRU/12k Drive End Bearing Fault Data",  12000),
}

WINDOW_SEC = 0.2 
STRIDE_RATIO = 0.5

sets = ["Normal","12k_fan","12k_drive","48k_drive"]
out_dir = Path("CWRU_h5_12kdrive_01sec")
out_dir.mkdir(exist_ok=True)
 # 故障标签
 # 0：正常
 # 1：IR007  5:B007  9:OR007@6  12:OR007@3  14:OR007@12
 # 2：IR014  6:B014  10:OR014@6 
 # 3: IR021  7:B021  11:OR021@6 13:OR021@3  15:OR021@12
 # 4: IR028  8:B028  
RPM_MAP      = {"0": 1797, "1": 1772, "2": 1750, "3": 1730}

def group_by_device(data):
    """
    输入loadmat的结果 输出
    {
        "X098": {"DE": "X098_DE_time", "FE": "X098_FE_time", "BA": None, "RPM": "X098RPM"},
        "X099": {...},
      }
    规则:
      - 变量名形如 X###_DE_time / X###_FE_time / X###_BA_time / X###RPM
      - 以 X 后面的编号作为分组 key
    """
    devices = {}

    for key in data.keys():
        if key.startswith("__") or key == "ans":
            continue
        m = re.match(r'(X\d+)', key)
        if not m:
            continue
        dev = m.group(1)
        devices.setdefault(dev, {"DE": None, "FE": None, "BA": None, "RPM": None})

        if "DE_time" in key:
            devices[dev]["DE"] = key
        elif "FE_time" in key:
            devices[dev]["FE"] = key
        elif "BA_time" in key:
            devices[dev]["BA"] = key
        elif "RPM" in key:
            devices[dev]["RPM"] = key
    return devices

def rpm_from_filename(filename):
    hp = Path(filename).stem.split("_")[-1]
    return RPM_MAP.get(hp, 0)

def make_windows(signal, window, stride):
    """ 一维信号 -> (M, window)"""
    n = len(signal)
    if n < window:
        return None
    starts = np.arange(0, n - window + 1, stride)
    idx = starts[:, None] + np.arange(window)[None, :]
    return signal[idx]

def get_label(set_name, filename):
    if set_name == "Normal":
        return 0

    name = Path(filename).stem
    m = re.match(r'(IR|B|OR)(\d+)', name)
    if not m:
        return -1

    fault_type = m.group(1)
    size = int(m.group(2))   # 7, 14, 21, 28

    if fault_type == "IR":
        return {7: 1, 14: 2, 21: 3, 28: 4}[size]

    if fault_type == "B":
        return {7: 5, 14: 6, 21: 7, 28: 8}[size]

    if fault_type == "OR":
        pos_m = re.search(r'@(\d+)', name)
        if pos_m:
            pos = int(pos_m.group(1))
        else:
            pos = 6   # 默认，但 CWRU 外圈文件通常都带 @

        if size == 7:
            return {3: 12, 6: 9, 12: 14}[pos]
        elif size == 14:
            return 10 if pos == 6 else -1   # 只有 @6
        elif size == 21:
            return {3: 13, 6: 11, 12: 15}[pos]
        elif size == 28:
            return -1   # 外圈 028 不存在
    return -1

def build_set(set_name,folder,sampling_rate):
    folder = Path(folder)
    mat_files = sorted(folder.glob("*.mat"))

    window = int(sampling_rate * WINDOW_SEC)
    stride = max(1, int(window * STRIDE_RATIO))

    out_sub = out_dir / set_name 
    out_sub.mkdir(parents=True,exist_ok=True)

    print(f"\n[{set_name}] {len(mat_files)} 个文件，采样率{sampling_rate} Hz,"
          f"window={window},stride={stride}")

    total_files = 0
    total_windows = 0 

    for mat_path in mat_files:
        data = loadmat(mat_path)
        devices = group_by_device(data)
        if not devices:
            print(f" 跳过{mat_path.name}(没找到设备变量)")
            continue

        rpm = rpm_from_filename(mat_path.name)
        label = get_label(set_name, mat_path.name)
        if label == -1:
            print(f"跳过{mat_path.name}（不属于16类或数据不存在)")
        for dev_name, keys in devices.items():
            if keys["DE"] is None:
                continue

            de = np.asarray(data[keys["DE"]].squeeze().astype(np.float32))
            if keys["FE"] is not None:
                fe = np.asarray(data[keys["FE"]]).squeeze().astype(np.float32)
                n = min(len(de), len(fe))
                de, fe = de[:n], fe[:n]
            else:
                fe = np.zeros_like(de)

            de_win = make_windows(de, window, stride)
            if de_win is None:
                print(f" [{mat_path.name} | {dev_name}]长度{len(de)} < window,跳过")
                continue 
            m = de_win.shape[0]

            fe_win = make_windows(fe, window, stride)

            rpm_arr = np.full(m,rpm, dtype=np.float32)
            label_arr = np.full(m, label, dtype=np.int64)
            h5_path = out_sub / f"{mat_path.stem}_{dev_name}.h5"
            
            with h5py.File(h5_path, "w") as f:
                f.attrs["set_name"]      = set_name
                f.attrs["sampling_rate"] = sampling_rate
                f.attrs["window"]        = window 
                f.attrs["stride"]        = stride
                f.attrs["device"]        = dev_name
                f.attrs["num_windows"]   = de_win.shape[0]
                f.create_dataset("DE", data=de_win,
                                 compression="gzip", compression_opts=4)
                f.create_dataset("FE", data=fe_win,
                                 compression="gzip", compression_opts=4)
                f.create_dataset("rpm",data=rpm_arr)
                f.create_dataset("label",data=label_arr)

            total_files += 1
            total_windows += m 
            print(f"    {mat_path.name:30s} | {dev_name} | "
                  f"len={len(de):>7d} -> {m:>5d} 窗口 | "
                  f"rpm={rpm} | label={label} -> {h5_path.name}")
    print(f"[{set_name}] 共 {total_files} 个 h5，{total_windows} 个窗口")

for set_name, (folder, sr) in mapping.items():
    build_set(set_name, folder, sr)
# for set in sets:
#     process_data(set)
