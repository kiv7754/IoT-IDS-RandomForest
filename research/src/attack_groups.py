"""Ánh xạ 34 lớp CICIoT2023 sang 7 nhóm tấn công + BENIGN theo Neto et al. (2023)."""

from __future__ import annotations

# Danh sách thứ tự hiển thị chuẩn theo đề cương (ưu tiên tầng mạng/giao vận trước)
GROUP_ORDER = [
    "BENIGN",
    "DDoS",
    "DoS",
    "Recon",
    "Spoofing",
    "Mirai",
    "Web-based",
    "Brute Force",
]

PRIORITY_GROUPS = ["DDoS", "DoS", "Recon", "Spoofing"]
AUXILIARY_GROUPS = ["Mirai", "Web-based", "Brute Force"]


def map_label_to_group(label: str) -> str:
    """Ánh xạ tên nhãn gốc CICIoT2023 sang 1 trong 7 nhóm tấn công hoặc BENIGN."""
    key = str(label).strip().upper()

    if key in {"BENIGN", "BENIGNTRAFFIC"}:
        return "BENIGN"
    if key.startswith("DDOS"):
        return "DDoS"
    if key.startswith("DOS"):
        return "DoS"
    if key.startswith("RECON") or key == "VULNERABILITYSCAN":
        return "Recon"
    if key in {"MITM-ARPSPOOFING", "DNS_SPOOFING"}:
        return "Spoofing"
    if key.startswith("MIRAI"):
        return "Mirai"
    if key in {
        "BACKDOOR_MALWARE",
        "BROWSERHIJACKING",
        "COMMANDINJECTION",
        "SQLINJECTION",
        "UPLOADING_ATTACK",
        "XSS",
    }:
        return "Web-based"
    if key == "DICTIONARYBRUTEFORCE":
        return "Brute Force"
    return f"UNKNOWN({label})"


def is_benign_label(label: str) -> bool:
    """Kiểm tra nhãn có phải lưu lượng bình thường (BENIGN) hay không."""
    return map_label_to_group(label) == "BENIGN"
