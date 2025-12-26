API_SEMANTIC_GROUP = {
    # ---- Process / Injection ----
    179: "PROCESS",
    180: "INJECTION",
    181: "PROCESS",
    187: "INJECTION",
    190: "INJECTION",
    192: "MEMORY",
    195: "MEMORY",
    203: "MEMORY",
    207: "MEMORY",

    # ---- Network / C2 ----
    122: "NETWORK",
    151: "NETWORK",
    154: "NETWORK",
    168: "NETWORK",
    162: "NETWORK",
    175: "NETWORK",

    # ---- Registry / Persistence ----
    221: "REGISTRY",
    222: "REGISTRY",
    232: "REGISTRY",
    239: "REGISTRY",

    # ---- Services ----
    265: "SERVICE",
    266: "SERVICE",
    275: "SERVICE",

    # ---- Anti-analysis ----
    287: "EVASION",
    323: "EVASION",
    28:  "EVASION",

    # ---- Loader / DLL ----
    291: "LOADER",
    292: "LOADER",
    293: "LOADER",
}

SEMANTIC_TO_ID = {
    "OTHER": 0,
    "PROCESS": 1,
    "INJECTION": 2,
    "MEMORY": 3,
    "NETWORK": 4,
    "REGISTRY": 5,
    "SERVICE": 6,
    "EVASION": 7,
    "LOADER": 8,
}
API_NAME_MAP = {
    180: "CreateRemoteThread",
    190: "WriteProcessMemory",
    192: "NtAllocateVirtualMemory",
    207: "NtProtectVirtualMemory",
    122: "URLDownloadToFileW",
    151: "WSAConnect",
    154: "WSASend",
    168: "Recv",
    232: "RegOpenKeyExW",
    239: "RegSetValueExW",
    287: "IsDebuggerPresent",
    291: "LdrGetProcedureAddress",
    292: "LdrLoadDll",
    293: "LdrUnloadDll",
}
